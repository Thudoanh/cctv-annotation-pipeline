"""Stage runner: ordering, resume, durable state transitions, and review gate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.pipeline.registry import FINALIZE_PHASES, PRE_REVIEW_PHASES, STAGES, stage_range
from cctv_annotation.pipeline.state import PipelineStageStatus, StateStore
from cctv_annotation.stages.base import PipelineStage


@dataclass(frozen=True)
class PlannedStage:
    phase_id: str
    action: str
    reason: str
    inputs: str
    outputs: str


class PipelineRunner:
    def __init__(self, context: PipelineContext) -> None:
        self.context = context

    def plan_run(
        self, *, start: str | None = None, end: str | None = None, stage: str | None = None, force: bool = False
    ) -> list[PlannedStage]:
        return self._plan(stage_range(start, end, stage), force=force)

    def run(
        self, *, start: str | None = None, end: str | None = None, stage: str | None = None, force: bool = False,
        dry_run: bool = False,
    ) -> list[PlannedStage]:
        stages = stage_range(start, end, stage)
        plan = self._plan(stages, force=force)
        if dry_run:
            return plan
        self._execute(stages, plan)
        if stages[-1].phase_id == "P5":
            self.context.state_store.update("P6", status=PipelineStageStatus.WAITING_FOR_HUMAN)
        return plan

    def resume(self, *, force: bool = False, dry_run: bool = False) -> list[PlannedStage]:
        return self.run(force=force, dry_run=dry_run)

    def finalize(
        self, *, stage: str | None = None, force: bool = False, dry_run: bool = False
    ) -> list[PlannedStage]:
        review = self.context.state_store.load().stage("P6")
        if review.status != PipelineStageStatus.DONE:
            raise RuntimeError("P6 human review is incomplete; run mark-review-complete --confirmed only after approval")
        if stage is not None and stage not in FINALIZE_PHASES:
            raise ValueError("finalize --stage must be P7, P8, or P9")
        stages = [STAGES[stage]] if stage else [STAGES[phase] for phase in FINALIZE_PHASES]
        plan = self._plan(stages, force=force)
        if not dry_run:
            self._execute(stages, plan)
        return plan

    def mark_review_complete(self, *, confirmed: bool) -> None:
        if not confirmed:
            raise ValueError("Explicit --confirmed is required; this command does not alter annotations")
        state = self.context.state_store.load()
        if state.stage("P5").status != PipelineStageStatus.DONE and not STAGES["P5"].is_complete(self.context):
            raise RuntimeError("P5 must finish before human review can be marked complete")
        self.context.state_store.update(
            "P6", status=PipelineStageStatus.DONE, started_at=datetime.now(UTC), completed_at=datetime.now(UTC),
            error=None,
        )

    def status_lines(self) -> list[tuple[str, PipelineStageStatus]]:
        state = self.context.state_store.load()
        result: list[tuple[str, PipelineStageStatus]] = [("P0", PipelineStageStatus.DONE)]
        for phase in PRE_REVIEW_PHASES:
            entry = state.stage(phase)
            status = entry.status
            if status == PipelineStageStatus.PENDING and STAGES[phase].is_complete(self.context):
                status = PipelineStageStatus.DONE
            result.append((phase, status))
        review = state.stage("P6").status
        if review == PipelineStageStatus.PENDING and state.stage("P5").status == PipelineStageStatus.DONE:
            review = PipelineStageStatus.WAITING_FOR_HUMAN
        result.append(("P6", review))
        for phase in FINALIZE_PHASES:
            status = state.stage(phase).status
            if review != PipelineStageStatus.DONE and status == PipelineStageStatus.PENDING:
                status = PipelineStageStatus.BLOCKED
            result.append((phase, status))
        return result

    def _plan(self, stages: list[PipelineStage], *, force: bool) -> list[PlannedStage]:
        state = self.context.state_store.load()
        plan: list[PlannedStage] = []
        for stage in stages:
            entry = state.stage(stage.phase_id)
            if force:
                plan.append(_planned(stage, "RUN", "forced for this selected stage scope"))
            elif entry.status == PipelineStageStatus.DONE and stage.is_complete(self.context):
                plan.append(_planned(stage, "SKIP", "state and artifacts are complete"))
            elif stage.is_complete(self.context):
                plan.append(_planned(stage, "SKIP", "artifacts are complete; state will be repaired"))
            else:
                plan.append(_planned(stage, "RUN", "incomplete or failed"))
        return plan

    def _execute(self, stages: list[PipelineStage], plan: list[PlannedStage]) -> None:
        store: StateStore = self.context.state_store
        for stage, item in zip(stages, plan, strict=True):
            if item.action == "SKIP":
                if store.load().stage(stage.phase_id).status != PipelineStageStatus.DONE:
                    store.mark_done(stage.phase_id, records_processed=0, records_failed=0, output_signature="repaired")
                continue
            try:
                stage.validate_inputs(self.context)
                store.mark_running(stage.phase_id, stage.input_signature(self.context))
                result = stage.run(self.context)
                stage.validate_outputs(self.context)
                store.mark_done(
                    stage.phase_id, records_processed=result.records_processed,
                    records_failed=result.records_failed, output_signature=result.output_signature,
                )
            except Exception as error:
                store.mark_failed(stage.phase_id, f"{type(error).__name__}: {error}")
                raise


def _planned(stage: PipelineStage, action: str, reason: str) -> PlannedStage:
    io = {
        "P1": ("Hugging Face dataset file tree", "manifests/clips.csv"),
        "P2": ("manifests/clips.csv", "manifests/sampled_frames.csv"),
        "P3": ("sampled frames + lazy clip download", "outputs/frames/"),
        "P4": ("outputs/frames/", "annotations manifest + outputs/predictions/"),
        "P5": ("frames + editable pre-annotations", "Roboflow mapping in annotations manifest"),
        "P7": ("approved Roboflow version", "outputs/exports/"),
        "P8": ("Roboflow export", "validation_report.json"),
        "P9": ("validated export", "versioned Hugging Face dataset"),
    }[stage.phase_id]
    return PlannedStage(stage.phase_id, action, reason, *io)
