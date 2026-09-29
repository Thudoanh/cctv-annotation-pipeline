"""P7: download an explicitly selected, human-reviewed Roboflow version."""

from __future__ import annotations

from cctv_annotation.integrations import RoboflowSdkClient
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.utils.files import atomic_write_json, stable_signature


class RoboflowExportStage(PipelineStage):
    name = "Roboflow export"
    phase_id = "P7"

    def validate_inputs(self, context: PipelineContext) -> None:
        if context.config.roboflow.approved_version is None:
            raise ValueError("roboflow.approved_version must name a reviewed dataset version before finalize")

    def run(self, context: PipelineContext) -> StageResult:
        config = context.config.roboflow
        client = context.roboflow_client or RoboflowSdkClient(
            workspace=config.workspace, project=config.project, api_key_env=config.api_key_env
        )
        context.roboflow_client = client
        destination = context.paths.exports_dir / f"roboflow-v{config.approved_version}"
        location = client.download_version(
            version=config.approved_version, export_format=config.export_format, destination=destination
        )
        metadata = {
            "roboflow_workspace": config.workspace,
            "roboflow_project": config.project,
            "roboflow_version": config.approved_version,
            "export_format": config.export_format,
            "location": str(location),
        }
        atomic_write_json(context.paths.exports_dir / "roboflow_export.json", metadata)
        return StageResult(1, 0, stable_signature(metadata))

    def validate_outputs(self, context: PipelineContext) -> None:
        if not (context.paths.exports_dir / "roboflow_export.json").is_file():
            raise RuntimeError("P7 did not persist Roboflow export metadata")

    def is_complete(self, context: PipelineContext) -> bool:
        return (context.paths.exports_dir / "roboflow_export.json").is_file()
