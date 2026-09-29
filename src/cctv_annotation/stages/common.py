"""Manifest conversion helpers shared by CSV-backed stages."""

from __future__ import annotations

from pathlib import Path

from cctv_annotation.manifest import AnnotationRecord, ClipManifestRecord, RecordStatus, SampledFrameRecord


CLIP_FIELDS = [
    "clip_id", "source_id", "hf_repo_id", "hf_path", "duration_sec", "fps", "width", "height", "status",
]
FRAME_FIELDS = [
    "frame_id", "clip_id", "source_id", "timestamp_sec", "frame_idx", "sampling_strategy",
    "sampling_reason", "local_path", "status",
]
ANNOTATION_FIELDS = [
    "frame_id", "clip_id", "model_name", "model_version", "preannotation_status", "num_predictions",
    "roboflow_image_id", "annotation_status", "review_status", "touches_left_edge", "touches_right_edge",
    "touches_top_edge", "touches_bottom_edge", "bbox_area_ratio", "low_confidence", "small_object",
    "hard_case_reason",
]
PREDICTION_FIELDS = [
    "frame_id", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "x_center",
    "y_center", "width", "height", "touches_left_edge", "touches_right_edge", "touches_top_edge",
    "touches_bottom_edge", "bbox_area_ratio", "low_confidence", "small_object",
]


def clip_from_row(row: dict[str, str]) -> ClipManifestRecord:
    return ClipManifestRecord(
        clip_id=row["clip_id"], source_id=row["source_id"], hf_repo_id=row["hf_repo_id"], hf_path=row["hf_path"],
        duration_sec=float(row["duration_sec"]), fps=float(row["fps"]), width=int(row["width"]),
        height=int(row["height"]), status=RecordStatus(row.get("status", "PENDING")),
    )


def frame_from_row(row: dict[str, str]) -> SampledFrameRecord:
    return SampledFrameRecord(
        frame_id=row["frame_id"], clip_id=row["clip_id"], source_id=row["source_id"],
        timestamp_sec=float(row["timestamp_sec"]), frame_idx=int(row["frame_idx"]),
        sampling_strategy=row["sampling_strategy"], sampling_reason=row["sampling_reason"],
        local_path=Path(row["local_path"]), status=RecordStatus(row.get("status", "PENDING")),
    )


def annotation_from_row(row: dict[str, str]) -> AnnotationRecord:
    optional_bool = lambda key: None if row.get(key, "") == "" else row[key].lower() == "true"
    return AnnotationRecord(
        frame_id=row["frame_id"], clip_id=row["clip_id"], model_name=row["model_name"],
        model_version=row["model_version"], preannotation_status=RecordStatus(row["preannotation_status"]),
        num_predictions=int(row["num_predictions"]), roboflow_image_id=row.get("roboflow_image_id") or None,
        annotation_status=RecordStatus(row["annotation_status"]), review_status=RecordStatus(row["review_status"]),
        touches_left_edge=optional_bool("touches_left_edge"), touches_right_edge=optional_bool("touches_right_edge"),
        touches_top_edge=optional_bool("touches_top_edge"), touches_bottom_edge=optional_bool("touches_bottom_edge"),
        bbox_area_ratio=float(row["bbox_area_ratio"]) if row.get("bbox_area_ratio") else None,
        low_confidence=optional_bool("low_confidence"), small_object=optional_bool("small_object"),
        hard_case_reason=row.get("hard_case_reason") or None,
    )


def model_row(model: ClipManifestRecord | SampledFrameRecord | AnnotationRecord) -> dict[str, object]:
    return model.model_dump(mode="json")
