"""P3: lazily download each needed clip and materialize selected frames."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from pathlib import Path

from cctv_annotation.integrations import HuggingFaceHubClient
from cctv_annotation.manifest import RecordStatus
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import FRAME_FIELDS, clip_from_row, frame_from_row, model_row
from cctv_annotation.utils.files import atomic_write_csv, read_csv_rows, stable_signature

LOGGER = logging.getLogger(__name__)


class FrameExtractionStage(PipelineStage):
    name = "Frame extraction"
    phase_id = "P3"

    def validate_inputs(self, context: PipelineContext) -> None:
        if not context.paths.clips_csv.is_file() or not context.paths.sampled_frames_csv.is_file():
            raise RuntimeError("P3 requires clip and sampled-frame manifests")

    def run(self, context: PipelineContext) -> StageResult:
        clips = {record.clip_id: record for record in (clip_from_row(row) for row in read_csv_rows(context.paths.clips_csv))}
        rows = read_csv_rows(context.paths.sampled_frames_csv)
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row["clip_id"]].append(row)
        client = context.hf_client or HuggingFaceHubClient(context.config.huggingface.token_env)
        context.hf_client = client
        failures = 0
        processed = 0
        for clip_id, frame_rows in grouped.items():
            clip = clips.get(clip_id)
            if clip is None:
                raise RuntimeError(f"Sampled frame references unknown clip: {clip_id}")
            pending = [row for row in frame_rows if not _frame_exists(context, row)]
            if not pending:
                continue
            cached: Path | None = None
            try:
                cached = client.download_file(
                    repo_id=clip.hf_repo_id, path=clip.hf_path, revision=context.config.huggingface.revision,
                    repo_type=context.config.huggingface.repo_type, destination=context.paths.cache_dir / "clips",
                )
                _extract_frames(cached, pending, context)
                processed += len(pending)
            except Exception as error:
                failures += len(pending)
                LOGGER.exception("P3 failed for clip %s: %s", clip_id, error)
                for row in pending:
                    row["status"] = RecordStatus.FAILED.value
                if context.config.pipeline.fail_fast:
                    raise
            finally:
                if cached is not None and context.config.storage.cleanup_cached_clips:
                    cached.unlink(missing_ok=True)
        atomic_write_csv(context.paths.sampled_frames_csv, FRAME_FIELDS, rows)
        return StageResult(processed, failures, stable_signature(rows))

    def validate_outputs(self, context: PipelineContext) -> None:
        rows = read_csv_rows(context.paths.sampled_frames_csv)
        if not rows:
            raise RuntimeError("P3 has no sampled frames to inspect")
        if not any(_frame_exists(context, row) for row in rows):
            raise RuntimeError("P3 did not extract any frames")

    def is_complete(self, context: PipelineContext) -> bool:
        rows = read_csv_rows(context.paths.sampled_frames_csv)
        return bool(rows) and all(_frame_exists(context, row) or row.get("status") == RecordStatus.FAILED.value for row in rows)


def _extract_frames(video_path: Path, rows: list[dict[str, str]], context: PipelineContext) -> None:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install the 'runtime' extra to extract video frames") from error
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        for row in rows:
            frame = frame_from_row(row)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame.frame_idx)
            ok, image = capture.read()
            if not ok or image is None:
                raise RuntimeError(f"Cannot decode frame {frame.frame_idx} from {video_path.name}")
            destination = _absolute(context, frame.local_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp.jpg")
            if not cv2.imwrite(str(temporary), image):
                raise RuntimeError(f"Cannot write extracted frame: {destination}")
            os.replace(temporary, destination)
            row["status"] = RecordStatus.PENDING.value
    finally:
        capture.release()


def _absolute(context: PipelineContext, local_path: Path) -> Path:
    return local_path if local_path.is_absolute() else context.project_root / local_path


def _frame_exists(context: PipelineContext, row: dict[str, str]) -> bool:
    try:
        return _absolute(context, frame_from_row(row).local_path).is_file()
    except (KeyError, TypeError, ValueError):
        return False
