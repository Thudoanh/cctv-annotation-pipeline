"""Persistent, atomically-written state for orchestration progress."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cctv_annotation.utils.files import atomic_write_json


class PipelineStageStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"


class StageState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase_id: str
    status: PipelineStageStatus = PipelineStageStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    records_processed: int = Field(default=0, ge=0)
    records_failed: int = Field(default=0, ge=0)
    input_signature: str | None = None
    output_signature: str | None = None
    error: str | None = None


class PipelineState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    stages: dict[str, StageState] = Field(default_factory=dict)

    def stage(self, phase_id: str) -> StageState:
        return self.stages.setdefault(phase_id, StageState(phase_id=phase_id))


class StateStore:
    """Owns state read/write and never relies on state as the sole completion proof."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> PipelineState:
        if not self.path.is_file():
            return PipelineState()
        return PipelineState.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, state: PipelineState) -> None:
        atomic_write_json(self.path, state.model_dump(mode="json"))

    def update(self, phase_id: str, **changes: object) -> StageState:
        state = self.load()
        entry = state.stage(phase_id)
        for key, value in changes.items():
            setattr(entry, key, value)
        self.save(state)
        return entry

    def mark_running(self, phase_id: str, input_signature: str) -> StageState:
        return self.update(
            phase_id,
            status=PipelineStageStatus.RUNNING,
            started_at=datetime.now(UTC),
            completed_at=None,
            input_signature=input_signature,
            output_signature=None,
            error=None,
        )

    def mark_done(
        self, phase_id: str, *, records_processed: int, records_failed: int, output_signature: str
    ) -> StageState:
        return self.update(
            phase_id,
            status=PipelineStageStatus.DONE,
            completed_at=datetime.now(UTC),
            records_processed=records_processed,
            records_failed=records_failed,
            output_signature=output_signature,
            error=None,
        )

    def mark_failed(self, phase_id: str, error: str) -> StageState:
        return self.update(
            phase_id,
            status=PipelineStageStatus.FAILED,
            completed_at=datetime.now(UTC),
            error=error,
        )
