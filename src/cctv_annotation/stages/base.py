"""Common contract for independently executable pipeline stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.utils.files import stable_signature


@dataclass(frozen=True)
class StageResult:
    records_processed: int = 0
    records_failed: int = 0
    output_signature: str = ""


class PipelineStage(ABC):
    name: str
    phase_id: str

    def input_signature(self, context: PipelineContext) -> str:
        return stable_signature(
            {"phase": self.phase_id, "config": context.config.model_dump(mode="json"), "limit": context.limit}
        )

    @abstractmethod
    def validate_inputs(self, context: PipelineContext) -> None:
        """Raise a clear error when required upstream artifacts are unavailable."""

    @abstractmethod
    def run(self, context: PipelineContext) -> StageResult:
        """Execute the stage; per-record errors are counted rather than silently lost."""

    @abstractmethod
    def validate_outputs(self, context: PipelineContext) -> None:
        """Raise when expected output artifacts are absent or unusable."""

    @abstractmethod
    def is_complete(self, context: PipelineContext) -> bool:
        """Inspect actual artifacts; never trust state-file status by itself."""

    @staticmethod
    def signature_for_paths(paths: list[Path]) -> str:
        return stable_signature(
            [{"path": str(path), "size": path.stat().st_size} for path in paths if path.exists()]
        )
