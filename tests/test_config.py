from pathlib import Path

import pytest

from cctv_annotation.config import (
    ConfigError,
    load_classes_config,
    load_huggingface_config,
    load_roboflow_config,
    load_runtime_config,
    load_sampling_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_baseline_configs() -> None:
    sampling = load_sampling_config(PROJECT_ROOT / "configs/sampling.yaml")
    classes = load_classes_config(PROJECT_ROOT / "configs/classes.yaml")
    pipeline = load_runtime_config(PROJECT_ROOT / "configs/pipeline.yaml")
    huggingface = load_huggingface_config(PROJECT_ROOT / "configs/huggingface.yaml")
    roboflow = load_roboflow_config(PROJECT_ROOT / "configs/roboflow.yaml")

    assert sampling.strategy == "uniform"
    assert sampling.interval_seconds == 5
    assert sampling.min_frames_per_clip == 1
    assert sampling.max_frames_per_clip is None
    assert classes.classes == ["car", "motorcycle", "bus", "truck"]
    assert pipeline.yolo.model_name == "yolo11n-roboflow-v2"
    assert pipeline.classes == ["car", "motorcycle", "bus", "truck"]
    assert huggingface.huggingface.token_env == "HF_TOKEN"
    assert roboflow.roboflow.api_key_env == "ROBOFLOW_API_KEY"


def test_required_config_validation(tmp_path: Path) -> None:
    config = tmp_path / "sampling.yaml"
    config.write_text("strategy: uniform\ninterval_seconds: 5\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="min_frames_per_clip"):
        load_sampling_config(config)
