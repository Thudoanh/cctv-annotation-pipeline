"""Runtime context and isolated artifact layout for a pipeline invocation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cctv_annotation.config import RuntimeConfig
from cctv_annotation.pipeline.state import StateStore

if TYPE_CHECKING:
    from cctv_annotation.integrations.huggingface_client import HuggingFaceHubClient
    from cctv_annotation.integrations.roboflow_client import RoboflowSdkClient


@dataclass(frozen=True)
class ArtifactPaths:
    manifest_dir: Path
    frames_dir: Path
    predictions_dir: Path
    exports_dir: Path
    cache_dir: Path
    state_path: Path

    @property
    def clips_csv(self) -> Path:
        return self.manifest_dir / "clips.csv"

    @property
    def sampled_frames_csv(self) -> Path:
        return self.manifest_dir / "sampled_frames.csv"

    @property
    def annotations_csv(self) -> Path:
        return self.manifest_dir / "annotations.csv"


@dataclass
class PipelineContext:
    project_root: Path
    config: RuntimeConfig
    paths: ArtifactPaths
    limit: int | None = None
    hf_client: "HuggingFaceHubClient | None" = None
    roboflow_client: "RoboflowSdkClient | None" = None

    @property
    def state_store(self) -> StateStore:
        return StateStore(self.paths.state_path)

    @classmethod
    def build(cls, project_root: Path, config: RuntimeConfig, limit: int | None = None) -> "PipelineContext":
        storage = config.storage
        if limit is None:
            paths = ArtifactPaths(
                manifest_dir=project_root / storage.manifest_dir,
                frames_dir=project_root / storage.frames_dir,
                predictions_dir=project_root / storage.predictions_dir,
                exports_dir=project_root / storage.exports_dir,
                cache_dir=project_root / storage.cache_dir,
                state_path=project_root / config.pipeline.state_path,
            )
        else:
            root = project_root / storage.limited_runs_dir / f"limit-{limit}"
            paths = ArtifactPaths(
                manifest_dir=root / "manifests",
                frames_dir=root / "frames",
                predictions_dir=root / "predictions",
                exports_dir=root / "exports",
                cache_dir=root / "cache",
                state_path=root / "manifests" / "pipeline_state.json",
            )
        return cls(project_root=project_root, config=config, paths=paths, limit=limit)
