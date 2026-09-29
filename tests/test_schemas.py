import pytest
from pydantic import ValidationError

from cctv_annotation.manifest import AnnotationRecord, ClipManifestRecord, RecordStatus, SampledFrameRecord


def test_clip_manifest_record_validation() -> None:
    record = ClipManifestRecord(
        clip_id="clip-001",
        source_id="source-a",
        hf_repo_id="org/cctv-clips",
        hf_path="site-a/clip-001.mp4",
        duration_sec=30.0,
        fps=25.0,
        width=1920,
        height=1080,
    )

    assert record.status is RecordStatus.PENDING
    assert record.width == 1920


def test_sampled_frame_record_validation() -> None:
    record = SampledFrameRecord(
        frame_id="clip-001-f000125",
        clip_id="clip-001",
        source_id="source-a",
        timestamp_sec=5.0,
        frame_idx=125,
        sampling_strategy="uniform",
        sampling_reason="5-second interval",
        local_path="frames/clip-001-f000125.jpg",
    )

    assert record.local_path.name == "clip-001-f000125.jpg"


def test_annotation_record_validation_and_extension_fields() -> None:
    record = AnnotationRecord(
        frame_id="clip-001-f000125",
        clip_id="clip-001",
        model_name="yolo",
        model_version="v1",
        preannotation_status=RecordStatus.PREANNOTATED,
        num_predictions=2,
        roboflow_image_id="rf-image-1",
        annotation_status=RecordStatus.HUMAN_CORRECTED,
        review_status=RecordStatus.REVIEWED,
        touches_left_edge=True,
        bbox_area_ratio=0.05,
        small_object=True,
    )

    assert record.touches_left_edge is True
    assert record.bbox_area_ratio == 0.05


def test_invalid_status_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ClipManifestRecord(
            clip_id="clip-001",
            source_id="source-a",
            hf_repo_id="org/cctv-clips",
            hf_path="site-a/clip-001.mp4",
            duration_sec=30.0,
            fps=25.0,
            width=1920,
            height=1080,
            status="DONE",
        )
