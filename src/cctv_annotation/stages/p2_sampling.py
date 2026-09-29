"""P2: deterministically select frames without decoding them."""

from __future__ import annotations

import math

from cctv_annotation.manifest import RecordStatus, SampledFrameRecord
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import FRAME_FIELDS, clip_from_row, frame_from_row, model_row
from cctv_annotation.utils.files import atomic_write_csv, read_csv_rows, stable_signature


class UniformSamplingStage(PipelineStage):
    name = "Frame sampling"
    phase_id = "P2"

    def validate_inputs(self, context: PipelineContext) -> None:
        if not context.paths.clips_csv.is_file():
            raise RuntimeError("P2 requires manifests/clips.csv")
        if context.config.sampling.strategy != "uniform":
            raise ValueError("P2 currently supports only the uniform sampling strategy")

    def run(self, context: PipelineContext) -> StageResult:
        clips = [clip_from_row(row) for row in read_csv_rows(context.paths.clips_csv)]
        existing = {row["frame_id"]: row for row in read_csv_rows(context.paths.sampled_frames_csv)}
        frames: dict[str, dict[str, object]] = dict(existing)
        for clip in clips:
            for record in _uniform_records(context, clip):
                frames.setdefault(record.frame_id, model_row(record))
        rows = [frames[frame_id] for frame_id in sorted(frames)]
        atomic_write_csv(context.paths.sampled_frames_csv, FRAME_FIELDS, rows)
        return StageResult(len(rows), 0, stable_signature(rows))

    def validate_outputs(self, context: PipelineContext) -> None:
        rows = read_csv_rows(context.paths.sampled_frames_csv)
        if not rows:
            raise RuntimeError("P2 produced no sampled frames")
        for row in rows:
            frame_from_row(row)

    def is_complete(self, context: PipelineContext) -> bool:
        rows = read_csv_rows(context.paths.sampled_frames_csv)
        return bool(rows) and all(_is_frame(row) for row in rows)


def _uniform_records(context: PipelineContext, clip) -> list[SampledFrameRecord]:
    sampling = context.config.sampling
    count = max(sampling.min_frames_per_clip, math.ceil(clip.duration_sec / sampling.interval_seconds))
    if sampling.max_frames_per_clip is not None:
        count = min(count, sampling.max_frames_per_clip)
    records = []
    for ordinal in range(count):
        timestamp = min(ordinal * sampling.interval_seconds, max(0.0, clip.duration_sec - 1 / clip.fps))
        frame_idx = min(round(timestamp * clip.fps), max(0, math.floor(clip.duration_sec * clip.fps) - 1))
        frame_id = f"{clip.clip_id}-f{frame_idx:09d}"
        absolute_path = context.paths.frames_dir / clip.clip_id / f"{frame_id}.jpg"
        relative_path = absolute_path.relative_to(context.project_root)
        records.append(SampledFrameRecord(
            frame_id=frame_id, clip_id=clip.clip_id, source_id=clip.source_id, timestamp_sec=timestamp,
            frame_idx=frame_idx, sampling_strategy=sampling.strategy,
            sampling_reason=f"uniform interval {sampling.interval_seconds:g}s", local_path=relative_path,
            status=RecordStatus.PENDING,
        ))
    return records


def _is_frame(row: dict[str, str]) -> bool:
    try:
        frame_from_row(row)
        return True
    except (KeyError, TypeError, ValueError):
        return False
