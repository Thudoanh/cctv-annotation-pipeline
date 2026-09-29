"""P1: discover clips and lazily probe their media metadata."""

from __future__ import annotations

import logging
from pathlib import Path

from cctv_annotation.integrations import HuggingFaceHubClient
from cctv_annotation.manifest import ClipManifestRecord, RecordStatus
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.stages.common import CLIP_FIELDS, model_row
from cctv_annotation.utils.files import atomic_write_csv, read_csv_rows, stable_signature

LOGGER = logging.getLogger(__name__)


class ClipManifestStage(PipelineStage):
    name = "Clip manifest"
    phase_id = "P1"

    def validate_inputs(self, context: PipelineContext) -> None:
        if context.limit is not None and context.limit < 1:
            raise ValueError("--limit must be at least 1")

    def run(self, context: PipelineContext) -> StageResult:
        config = context.config.huggingface
        client = context.hf_client or HuggingFaceHubClient(config.token_env)
        context.hf_client = client
        files = sorted(
            (file for file in client.list_files(repo_id=config.repo_id, revision=config.revision, repo_type=config.repo_type)
             if Path(file.path).suffix.lower() in config.video_extensions),
            key=lambda file: file.path,
        )
        if context.limit is not None:
            files = files[: context.limit]
        existing = {row["hf_path"]: row for row in read_csv_rows(context.paths.clips_csv)}
        rows: list[dict[str, object]] = []
        failures = 0
        for remote in files:
            prior = existing.get(remote.path)
            if prior and _valid_row(prior):
                rows.append(prior)
                continue
            try:
                local = client.download_file(
                    repo_id=config.repo_id, path=remote.path, revision=config.revision,
                    repo_type=config.repo_type, destination=context.paths.cache_dir / "clips",
                )
                duration, fps, width, height = _probe_video(local)
                clip_id = _clip_id(remote.path)
                source_id = Path(remote.path).parent.name or "root"
                record = ClipManifestRecord(
                    clip_id=clip_id, source_id=source_id, hf_repo_id=config.repo_id, hf_path=remote.path,
                    duration_sec=duration, fps=fps, width=width, height=height, status=RecordStatus.PENDING,
                )
                rows.append(model_row(record))
            except Exception as error:
                failures += 1
                LOGGER.exception("P1 failed for %s: %s", remote.path, error)
                if context.config.pipeline.fail_fast:
                    raise
            finally:
                if context.config.storage.cleanup_cached_clips:
                    cached = context.paths.cache_dir / "clips" / Path(remote.path).name
                    cached.unlink(missing_ok=True)
        rows.sort(key=lambda row: str(row["clip_id"]))
        atomic_write_csv(context.paths.clips_csv, CLIP_FIELDS, rows)
        return StageResult(len(rows), failures, stable_signature(rows))

    def validate_outputs(self, context: PipelineContext) -> None:
        if not context.paths.clips_csv.is_file():
            raise RuntimeError("P1 did not create manifests/clips.csv")
        for row in read_csv_rows(context.paths.clips_csv):
            if not _valid_row(row):
                raise RuntimeError("P1 wrote an invalid clip manifest row")

    def is_complete(self, context: PipelineContext) -> bool:
        rows = read_csv_rows(context.paths.clips_csv)
        return bool(rows) and all(_valid_row(row) for row in rows)


def _probe_video(path: Path) -> tuple[float, float, int, int]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install the 'runtime' extra to probe video metadata") from error
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = count / fps if fps > 0 else 0
        if duration <= 0 or fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video metadata for {path}")
        return duration, fps, width, height
    finally:
        capture.release()


def _clip_id(hf_path: str) -> str:
    import hashlib

    return f"clip-{hashlib.sha256(hf_path.encode()).hexdigest()[:16]}"


def _valid_row(row: dict[str, str]) -> bool:
    try:
        from cctv_annotation.stages.common import clip_from_row

        clip_from_row(row)
        return True
    except (KeyError, TypeError, ValueError):
        return False
