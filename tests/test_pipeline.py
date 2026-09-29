from __future__ import annotations

from pathlib import Path

import pytest

import cctv_annotation.pipeline.runner as runner_module
from cctv_annotation.config import load_runtime_config
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.pipeline.registry import stage_range
from cctv_annotation.pipeline.runner import PipelineRunner
from cctv_annotation.pipeline.state import PipelineStageStatus, StateStore
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import CLIP_FIELDS, model_row
from cctv_annotation.stages.p2_sampling import UniformSamplingStage
from cctv_annotation.manifest import ClipManifestRecord
from cctv_annotation.utils.files import atomic_write_csv, read_csv_rows


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FileStage(PipelineStage):
    phase_id = "P1"
    name = "test"

    def __init__(self, marker: Path, *, fail: bool = False) -> None:
        self.marker = marker
        self.fail = fail
        self.calls = 0

    def validate_inputs(self, context: PipelineContext) -> None:
        return None

    def run(self, context: PipelineContext) -> StageResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("expected failure")
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        self.marker.write_text("done", encoding="utf-8")
        return StageResult(records_processed=1, output_signature="test")

    def validate_outputs(self, context: PipelineContext) -> None:
        assert self.marker.is_file()

    def is_complete(self, context: PipelineContext) -> bool:
        return self.marker.is_file()


def _context(tmp_path: Path) -> PipelineContext:
    config = load_runtime_config(PROJECT_ROOT / "configs/pipeline.yaml")
    return PipelineContext.build(tmp_path, config)


def test_stage_ordering_range_and_single_stage() -> None:
    assert [stage.phase_id for stage in stage_range("P2", "P4", None)] == ["P2", "P3", "P4"]
    assert [stage.phase_id for stage in stage_range(None, None, "P3")] == ["P3"]
    with pytest.raises(ValueError, match="--from"):
        stage_range("P4", "P2", None)


def test_runner_skips_done_artifact_and_persists_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = _context(tmp_path)
    stage = FileStage(tmp_path / "marker")
    monkeypatch.setattr(runner_module, "stage_range", lambda *_args, **_kwargs: [stage])
    runner = PipelineRunner(context)

    runner.run(stage="P1")
    second_plan = runner.run(stage="P1")

    assert stage.calls == 1
    assert second_plan[0].action == "SKIP"
    assert context.state_store.load().stage("P1").status is PipelineStageStatus.DONE


def test_failed_stage_is_persisted_and_dry_run_has_no_side_effect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = _context(tmp_path)
    stage = FileStage(tmp_path / "marker", fail=True)
    monkeypatch.setattr(runner_module, "stage_range", lambda *_args, **_kwargs: [stage])
    runner = PipelineRunner(context)

    dry_plan = runner.run(stage="P1", dry_run=True)
    assert dry_plan[0].action == "RUN"
    assert stage.calls == 0
    assert not context.paths.state_path.exists()

    with pytest.raises(RuntimeError, match="expected failure"):
        runner.run(stage="P1")
    assert context.state_store.load().stage("P1").status is PipelineStageStatus.FAILED


def test_human_review_gate_blocks_finalize(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="human review is incomplete"):
        PipelineRunner(_context(tmp_path)).finalize()


def test_state_store_round_trip(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "pipeline_state.json")
    store.mark_running("P2", "input")
    store.mark_done("P2", records_processed=3, records_failed=1, output_signature="output")

    restored = store.load().stage("P2")
    assert restored.status is PipelineStageStatus.DONE
    assert restored.records_processed == 3
    assert restored.records_failed == 1


def test_uniform_sampling_is_idempotent(tmp_path: Path) -> None:
    context = _context(tmp_path)
    clip = ClipManifestRecord(
        clip_id="clip-001", source_id="source-a", hf_repo_id="org/clips", hf_path="source-a/clip.mp4",
        duration_sec=12, fps=25, width=1920, height=1080,
    )
    atomic_write_csv(context.paths.clips_csv, CLIP_FIELDS, [model_row(clip)])
    stage = UniformSamplingStage()

    stage.run(context)
    first = read_csv_rows(context.paths.sampled_frames_csv)
    stage.run(context)
    second = read_csv_rows(context.paths.sampled_frames_csv)

    assert len(first) == 3
    assert second == first
