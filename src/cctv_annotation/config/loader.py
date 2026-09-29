"""Typed, file-based configuration loading for the annotation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or validated."""


class StrictConfigModel(BaseModel):
    """Reject unknown values so configuration mistakes are visible early."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PipelinePaths(StrictConfigModel):
    manifest_dir: Path
    outputs_dir: Path
    frames_dir: Path
    predictions_dir: Path
    exports_dir: Path
    clip_manifest_path: Path
    sampled_frames_manifest_path: Path
    annotations_manifest_path: Path


class YoloConfig(StrictConfigModel):
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    weights_path: Path


class PipelineConfig(StrictConfigModel):
    pipeline: PipelinePaths
    yolo: YoloConfig


class SamplingConfig(StrictConfigModel):
    strategy: Literal["uniform"]
    interval_seconds: float = Field(gt=0)
    min_frames_per_clip: int = Field(ge=1)
    max_frames_per_clip: int | None = Field(default=None, ge=1)

    @field_validator("max_frames_per_clip")
    @classmethod
    def max_is_not_less_than_min(cls, value: int | None, info: Any) -> int | None:
        minimum = info.data.get("min_frames_per_clip")
        if value is not None and minimum is not None and value < minimum:
            raise ValueError("max_frames_per_clip must be at least min_frames_per_clip")
        return value


class ClassesConfig(StrictConfigModel):
    classes: list[str] = Field(min_length=1)

    @field_validator("classes")
    @classmethod
    def classes_are_unique_and_not_empty(cls, values: list[str]) -> list[str]:
        if any(not value for value in values):
            raise ValueError("classes cannot contain empty names")
        if len(set(values)) != len(values):
            raise ValueError("classes must be unique")
        return values


class HuggingFaceSettings(StrictConfigModel):
    repo_id: str = Field(min_length=1)
    repo_type: Literal["dataset"]
    token_env: Literal["HF_TOKEN"]
    final_dataset_repo_id: str = Field(min_length=1)


class HuggingFaceConfig(StrictConfigModel):
    huggingface: HuggingFaceSettings


class RoboflowSettings(StrictConfigModel):
    workspace: str = Field(min_length=1)
    project: str = Field(min_length=1)
    api_key_env: Literal["ROBOFLOW_API_KEY"]


class RoboflowConfig(StrictConfigModel):
    roboflow: RoboflowSettings


class RuntimePipelineSettings(StrictConfigModel):
    state_path: Path
    fail_fast: bool = False


class StorageSettings(StrictConfigModel):
    manifest_dir: Path
    outputs_dir: Path
    frames_dir: Path
    predictions_dir: Path
    exports_dir: Path
    cache_dir: Path
    limited_runs_dir: Path
    cleanup_cached_clips: bool = True


class RuntimeHuggingFaceSettings(HuggingFaceSettings):
    revision: str = Field(min_length=1)
    final_dataset_private: bool = True
    source_id_strategy: Literal["parent_directory"] = "parent_directory"
    video_extensions: list[str] = Field(min_length=1)
    dataset_version: str | None = None

    @field_validator("video_extensions")
    @classmethod
    def video_extensions_are_normalized(cls, values: list[str]) -> list[str]:
        if any(not value.startswith(".") for value in values):
            raise ValueError("video_extensions must start with a dot")
        return [value.lower() for value in values]


class RuntimeYoloSettings(YoloConfig):
    confidence_threshold: float = Field(gt=0, le=1)
    iou_threshold: float = Field(gt=0, le=1)
    device: str = Field(min_length=1)
    image_size: int = Field(gt=0)


class RuntimeRoboflowSettings(RoboflowSettings):
    upload_split: Literal["train", "valid", "test"] = "train"
    batch_name: str = Field(min_length=1)
    approved_version: int | None = Field(default=None, ge=1)
    export_format: str = Field(min_length=1)


class RuntimeConfig(StrictConfigModel):
    pipeline: RuntimePipelineSettings
    storage: StorageSettings
    huggingface: RuntimeHuggingFaceSettings
    sampling: SamplingConfig
    classes: list[str] = Field(min_length=1)
    yolo: RuntimeYoloSettings
    roboflow: RuntimeRoboflowSettings

    @field_validator("classes")
    @classmethod
    def runtime_classes_are_unique(cls, values: list[str]) -> list[str]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("classes must be nonempty and unique")
        return values


def _load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"Unable to read configuration: {config_path}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in configuration: {config_path}") from error

    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration must be a YAML mapping: {config_path}")
    return raw


def _validate(path: str | Path, model: type[StrictConfigModel]) -> StrictConfigModel:
    try:
        return model.model_validate(_load_yaml(path))
    except ValidationError as error:
        raise ConfigError(f"Invalid configuration in {path}: {error}") from error


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    return _validate(path, PipelineConfig)  # type: ignore[return-value]


def load_sampling_config(path: str | Path) -> SamplingConfig:
    return _validate(path, SamplingConfig)  # type: ignore[return-value]


def load_classes_config(path: str | Path) -> ClassesConfig:
    return _validate(path, ClassesConfig)  # type: ignore[return-value]


def load_huggingface_config(path: str | Path) -> HuggingFaceConfig:
    return _validate(path, HuggingFaceConfig)  # type: ignore[return-value]


def load_roboflow_config(path: str | Path) -> RoboflowConfig:
    return _validate(path, RoboflowConfig)  # type: ignore[return-value]


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    """Load the single configuration file used by the orchestration CLI."""
    return _validate(path, RuntimeConfig)  # type: ignore[return-value]
