"""P9: publish a validated final annotation dataset without replacing source clips."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from cctv_annotation.integrations import HuggingFaceHubClient
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.utils.files import atomic_write_json, read_csv_rows, stable_signature


class HuggingFacePushStage(PipelineStage):
    name = "Hugging Face push"
    phase_id = "P9"

    def validate_inputs(self, context: PipelineContext) -> None:
        report = context.paths.exports_dir / "validation_report.json"
        if not report.is_file() or json.loads(report.read_text(encoding="utf-8")).get("status") != "PASS":
            raise RuntimeError("P9 requires a passing P8 validation report")
        if not context.config.huggingface.dataset_version:
            raise ValueError("huggingface.dataset_version is required to publish a final dataset")

    def run(self, context: PipelineContext) -> StageResult:
        settings = context.config.huggingface
        version = settings.dataset_version
        assert version is not None
        client = context.hf_client or HuggingFaceHubClient(settings.token_env)
        context.hf_client = client
        marker = f"versions/{version}/dataset_metadata.json"
        export_metadata = json.loads((context.paths.exports_dir / "roboflow_export.json").read_text(encoding="utf-8"))
        validation = json.loads((context.paths.exports_dir / "validation_report.json").read_text(encoding="utf-8"))
        metadata = {
            "dataset_version": version, "generated_at": datetime.now(UTC).isoformat(),
            "source_clip_count": len(read_csv_rows(context.paths.clips_csv)),
            "sampled_frame_count": len(read_csv_rows(context.paths.sampled_frames_csv)),
            "annotation_count": validation.get("annotations_checked", 0), "class_mapping": context.config.classes,
            "sampling_configuration": context.config.sampling.model_dump(),
            "yolo": context.config.yolo.model_dump(mode="json"), "roboflow": export_metadata,
            "validation": validation,
        }
        atomic_write_json(context.paths.exports_dir / "dataset_metadata.json", metadata)
        if client.path_exists(repo_id=settings.final_dataset_repo_id, path=marker):
            return StageResult(0, 0, stable_signature({"already_published": version}))
        commit = client.upload_folder(
            repo_id=settings.final_dataset_repo_id, folder=context.paths.exports_dir,
            path_in_repo=f"versions/{version}", private=settings.final_dataset_private,
            commit_message=f"Publish validated CCTV annotation dataset {version}",
        )
        return StageResult(1, 0, stable_signature({"version": version, "commit": commit}))

    def validate_outputs(self, context: PipelineContext) -> None:
        if not (context.paths.exports_dir / "dataset_metadata.json").is_file():
            raise RuntimeError("P9 did not write dataset metadata")

    def is_complete(self, context: PipelineContext) -> bool:
        return (context.paths.exports_dir / "dataset_metadata.json").is_file()
