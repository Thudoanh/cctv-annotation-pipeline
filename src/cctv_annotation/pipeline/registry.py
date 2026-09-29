"""Single registry that defines stage ordering and command-specific sequences."""

from __future__ import annotations

from cctv_annotation.stages import (
    ClipManifestStage,
    DatasetValidationStage,
    FrameExtractionStage,
    HuggingFacePushStage,
    RoboflowExportStage,
    RoboflowUploadStage,
    UniformSamplingStage,
    YoloPreannotationStage,
)
from cctv_annotation.stages.base import PipelineStage


PRE_REVIEW_PHASES = ("P1", "P2", "P3", "P4", "P5")
FINALIZE_PHASES = ("P7", "P8", "P9")

STAGES: dict[str, PipelineStage] = {
    stage.phase_id: stage
    for stage in (
        ClipManifestStage(), UniformSamplingStage(), FrameExtractionStage(), YoloPreannotationStage(),
        RoboflowUploadStage(), RoboflowExportStage(), DatasetValidationStage(), HuggingFacePushStage(),
    )
}


def stage_range(start: str | None, end: str | None, single: str | None) -> list[PipelineStage]:
    if single:
        if single not in PRE_REVIEW_PHASES:
            raise ValueError("run --stage supports only P1 through P5; use finalize for P7 through P9")
        return [STAGES[single]]
    start = start or PRE_REVIEW_PHASES[0]
    end = end or PRE_REVIEW_PHASES[-1]
    if start not in PRE_REVIEW_PHASES or end not in PRE_REVIEW_PHASES:
        raise ValueError("run --from/--to must be within P1 through P5")
    first, last = PRE_REVIEW_PHASES.index(start), PRE_REVIEW_PHASES.index(end)
    if first > last:
        raise ValueError("--from cannot occur after --to")
    return [STAGES[phase] for phase in PRE_REVIEW_PHASES[first : last + 1]]
