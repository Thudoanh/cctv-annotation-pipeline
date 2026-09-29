"""P5: upload images with explicitly non-ground-truth YOLO suggestions."""

from __future__ import annotations

import logging
from pathlib import Path

from cctv_annotation.integrations import RoboflowSdkClient
from cctv_annotation.manifest import RecordStatus
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import ANNOTATION_FIELDS, annotation_from_row, frame_from_row
from cctv_annotation.utils.files import atomic_write_csv, read_csv_rows, stable_signature

LOGGER = logging.getLogger(__name__)


class RoboflowUploadStage(PipelineStage):
    name = "Roboflow upload"
    phase_id = "P5"

    def validate_inputs(self, context: PipelineContext) -> None:
        if not context.paths.annotations_csv.is_file() or not context.paths.sampled_frames_csv.is_file():
            raise RuntimeError("P5 requires annotations and sampled-frame manifests")

    def run(self, context: PipelineContext) -> StageResult:
        config = context.config.roboflow
        client = context.roboflow_client or RoboflowSdkClient(
            workspace=config.workspace, project=config.project, api_key_env=config.api_key_env
        )
        context.roboflow_client = client
        frames = {row["frame_id"]: frame_from_row(row) for row in read_csv_rows(context.paths.sampled_frames_csv)}
        rows = read_csv_rows(context.paths.annotations_csv)
        processed = 0
        failures = 0
        for row in rows:
            annotation = annotation_from_row(row)
            if annotation.preannotation_status == RecordStatus.FAILED:
                continue
            if annotation.roboflow_image_id:
                continue
            frame = frames.get(annotation.frame_id)
            if frame is None:
                raise RuntimeError(f"Annotation references unknown frame: {annotation.frame_id}")
            try:
                image_id = client.upload_prediction(
                    image_path=_absolute(context, frame.local_path), annotation_path=_label_path(context, frame.frame_id),
                    frame_id=frame.frame_id, split=config.upload_split, batch_name=config.batch_name,
                )
                row["roboflow_image_id"] = image_id
                row["annotation_status"] = RecordStatus.PREANNOTATED.value
                processed += 1
            except Exception as error:
                failures += 1
                row["annotation_status"] = RecordStatus.FAILED.value
                LOGGER.exception("P5 failed for %s: %s", annotation.frame_id, error)
                if context.config.pipeline.fail_fast:
                    raise
        atomic_write_csv(context.paths.annotations_csv, ANNOTATION_FIELDS, rows)
        return StageResult(processed, failures, stable_signature(rows))

    def validate_outputs(self, context: PipelineContext) -> None:
        if not read_csv_rows(context.paths.annotations_csv):
            raise RuntimeError("P5 has no annotation records")

    def is_complete(self, context: PipelineContext) -> bool:
        rows = read_csv_rows(context.paths.annotations_csv)
        return bool(rows) and all(
            row.get("preannotation_status") == RecordStatus.FAILED.value
            or bool(row.get("roboflow_image_id"))
            or row.get("annotation_status") == RecordStatus.FAILED.value
            for row in rows
        )


def _label_path(context: PipelineContext, frame_id: str) -> Path:
    return context.paths.predictions_dir / "labels" / f"{frame_id}.txt"


def _absolute(context: PipelineContext, path: Path) -> Path:
    return path if path.is_absolute() else context.project_root / path
