"""Pydantic schemas for resumable manifest records."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class RecordStatus(StrEnum):
    """Canonical lifecycle states; model output is never ground truth by itself."""

    PENDING = "PENDING"
    PREANNOTATED = "PREANNOTATED"
    HUMAN_CORRECTED = "HUMAN_CORRECTED"
    REVIEWED = "REVIEWED"
    APPROVED = "APPROVED"
    FAILED = "FAILED"


class ManifestRecord(BaseModel):
    """Base for stable, JSON-serializable manifest entries."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ClipManifestRecord(ManifestRecord):
    clip_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    hf_repo_id: str = Field(min_length=1)
    hf_path: str = Field(min_length=1)
    duration_sec: float = Field(gt=0)
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    status: RecordStatus = RecordStatus.PENDING


class SampledFrameRecord(ManifestRecord):
    frame_id: str = Field(min_length=1)
    clip_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0)
    frame_idx: int = Field(ge=0)
    sampling_strategy: str = Field(min_length=1)
    sampling_reason: str = Field(min_length=1)
    local_path: Path
    status: RecordStatus = RecordStatus.PENDING


class AnnotationRecord(ManifestRecord):
    frame_id: str = Field(min_length=1)
    clip_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    preannotation_status: RecordStatus = RecordStatus.PENDING
    num_predictions: int = Field(ge=0)
    roboflow_image_id: str | None = None
    annotation_status: RecordStatus = RecordStatus.PENDING
    review_status: RecordStatus = RecordStatus.PENDING

    # P0 reserves these fields for later hard-case analysis. They remain optional
    # because no hard-case logic belongs in the bootstrap phase.
    touches_left_edge: bool | None = None
    touches_right_edge: bool | None = None
    touches_top_edge: bool | None = None
    touches_bottom_edge: bool | None = None
    bbox_area_ratio: float | None = Field(default=None, ge=0, le=1)
    low_confidence: bool | None = None
    small_object: bool | None = None
    hard_case_reason: str | None = None
