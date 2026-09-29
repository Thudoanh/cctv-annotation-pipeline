"""P4: run the configured local YOLO model and persist non-ground-truth predictions."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from cctv_annotation.manifest import AnnotationRecord, RecordStatus
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import (
    ANNOTATION_FIELDS,
    PREDICTION_FIELDS,
    annotation_from_row,
    frame_from_row,
    model_row,
)
from cctv_annotation.utils.files import atomic_write_csv, atomic_write_text, read_csv_rows, stable_signature

LOGGER = logging.getLogger(__name__)


class YoloPreannotationStage(PipelineStage):
    name = "YOLO pre-annotation"
    phase_id = "P4"

    def validate_inputs(self, context: PipelineContext) -> None:
        if not context.paths.sampled_frames_csv.is_file():
            raise RuntimeError("P4 requires manifests/sampled_frames.csv")
        weights = _absolute(context, context.config.yolo.weights_path)
        if not weights.is_file():
            raise FileNotFoundError(f"Configured YOLO weights do not exist: {weights}")

    def run(self, context: PipelineContext) -> StageResult:
        model = _load_model(context)
        frames = [frame_from_row(row) for row in read_csv_rows(context.paths.sampled_frames_csv)]
        existing = {row["frame_id"]: row for row in read_csv_rows(context.paths.annotations_csv)}
        annotation_rows: dict[str, dict[str, object]] = dict(existing)
        prediction_rows = [row for row in read_csv_rows(_predictions_csv(context)) if row.get("frame_id") in existing]
        processed = 0
        failures = 0
        for frame in frames:
            image_path = _absolute(context, frame.local_path)
            if frame.status == RecordStatus.FAILED or not image_path.is_file():
                continue
            prior = annotation_rows.get(frame.frame_id)
            if prior and _preannotated(prior) and _label_path(context, frame.frame_id).is_file():
                continue
            try:
                detections = _predict(model, context, image_path)
                prediction_rows = [row for row in prediction_rows if row.get("frame_id") != frame.frame_id] + detections
                _write_yolo_labels(context, frame.frame_id, detections)
                annotation = AnnotationRecord(
                    frame_id=frame.frame_id, clip_id=frame.clip_id, model_name=context.config.yolo.model_name,
                    model_version=context.config.yolo.model_version, preannotation_status=RecordStatus.PREANNOTATED,
                    num_predictions=len(detections), annotation_status=RecordStatus.PENDING,
                    review_status=RecordStatus.PENDING,
                )
                annotation_rows[frame.frame_id] = model_row(annotation)
                processed += 1
            except Exception as error:
                failures += 1
                LOGGER.exception("P4 failed for %s: %s", frame.frame_id, error)
                annotation_rows[frame.frame_id] = model_row(AnnotationRecord(
                    frame_id=frame.frame_id, clip_id=frame.clip_id, model_name=context.config.yolo.model_name,
                    model_version=context.config.yolo.model_version, preannotation_status=RecordStatus.FAILED,
                    num_predictions=0, annotation_status=RecordStatus.FAILED, review_status=RecordStatus.PENDING,
                ))
                if context.config.pipeline.fail_fast:
                    raise
        ordered_annotations = [annotation_rows[key] for key in sorted(annotation_rows)]
        prediction_rows.sort(key=lambda row: (str(row["frame_id"]), int(row["class_id"]), float(row["confidence"])))
        atomic_write_csv(context.paths.annotations_csv, ANNOTATION_FIELDS, ordered_annotations)
        atomic_write_csv(_predictions_csv(context), PREDICTION_FIELDS, prediction_rows)
        return StageResult(processed, failures, stable_signature(ordered_annotations))

    def validate_outputs(self, context: PipelineContext) -> None:
        rows = read_csv_rows(context.paths.annotations_csv)
        if not rows:
            raise RuntimeError("P4 produced no annotation records")
        for row in rows:
            annotation_from_row(row)

    def is_complete(self, context: PipelineContext) -> bool:
        frames = [frame_from_row(row) for row in read_csv_rows(context.paths.sampled_frames_csv)]
        annotations = {row["frame_id"]: row for row in read_csv_rows(context.paths.annotations_csv)}
        return bool(frames) and all(
            frame.status == RecordStatus.FAILED
            or (frame.frame_id in annotations and (
                _preannotated(annotations[frame.frame_id]) and _label_path(context, frame.frame_id).is_file()
                or annotations[frame.frame_id].get("preannotation_status") == RecordStatus.FAILED.value
            ))
            for frame in frames
        )


def _load_model(context: PipelineContext):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Install the 'runtime' extra to run YOLO pre-annotation") from error
    return YOLO(str(_absolute(context, context.config.yolo.weights_path)), task="detect")


def _predict(model, context: PipelineContext, image_path: Path) -> list[dict[str, object]]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install the 'runtime' extra to read inference images") from error
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unreadable extracted image: {image_path}")
    height, width = image.shape[:2]
    result = model.predict(
        source=image, conf=context.config.yolo.confidence_threshold, iou=context.config.yolo.iou_threshold,
        device=context.config.yolo.device, imgsz=context.config.yolo.image_size, verbose=False,
    )
    if len(result) != 1:
        raise RuntimeError("Expected one YOLO result per extracted frame")
    names = result[0].names
    boxes = result[0].boxes
    if boxes is None:
        return []
    configured_classes = context.config.classes
    detections: list[dict[str, object]] = []
    for xyxy, confidence, native_class in zip(
        boxes.xyxy.detach().cpu().tolist(), boxes.conf.detach().cpu().tolist(), boxes.cls.detach().cpu().tolist()
    ):
        native_id = int(native_class)
        class_name = names[native_id] if isinstance(names, dict) else names[native_id]
        if class_name not in configured_classes:
            continue
        x1, y1, x2, y2 = (max(0.0, min(float(value), bound)) for value, bound in zip(xyxy, (width, height, width, height)))
        if x2 <= x1 or y2 <= y1:
            continue
        normalized_width = (x2 - x1) / width
        normalized_height = (y2 - y1) / height
        detections.append({
            "frame_id": image_path.stem, "class_id": configured_classes.index(class_name), "class_name": class_name,
            "confidence": float(confidence), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "x_center": ((x1 + x2) / 2) / width, "y_center": ((y1 + y2) / 2) / height,
            "width": normalized_width, "height": normalized_height, "touches_left_edge": x1 == 0,
            "touches_right_edge": x2 == width, "touches_top_edge": y1 == 0, "touches_bottom_edge": y2 == height,
            "bbox_area_ratio": normalized_width * normalized_height,
            "low_confidence": float(confidence) < context.config.yolo.confidence_threshold + 0.1,
            "small_object": normalized_width * normalized_height < 0.01,
        })
    return detections


def _write_yolo_labels(context: PipelineContext, frame_id: str, rows: list[dict[str, object]]) -> None:
    content = "".join(
        f"{row['class_id']} {float(row['x_center']):.8f} {float(row['y_center']):.8f} {float(row['width']):.8f} {float(row['height']):.8f}\n"
        for row in rows
    )
    atomic_write_text(_label_path(context, frame_id), content)


def _predictions_csv(context: PipelineContext) -> Path:
    return context.paths.predictions_dir / "predictions.csv"


def _label_path(context: PipelineContext, frame_id: str) -> Path:
    return context.paths.predictions_dir / "labels" / f"{frame_id}.txt"


def _absolute(context: PipelineContext, path: Path) -> Path:
    return path if path.is_absolute() else context.project_root / path


def _preannotated(row: dict[str, object]) -> bool:
    return row.get("preannotation_status") == RecordStatus.PREANNOTATED.value
