"""Production adapter for verified Roboflow Python SDK dataset operations."""

from __future__ import annotations

import os
from pathlib import Path


class RoboflowSdkClient:
    """Uses SDK upload ``is_prediction`` and version download APIs, never guessed REST calls."""

    def __init__(self, *, workspace: str, project: str, api_key_env: str = "ROBOFLOW_API_KEY") -> None:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {api_key_env}")
        try:
            from roboflow import Roboflow
        except ImportError as error:
            raise RuntimeError("Install the 'runtime' extra to use Roboflow stages") from error
        self._project = Roboflow(api_key=api_key).workspace(workspace).project(project)

    def upload_prediction(
        self,
        *,
        image_path: Path,
        annotation_path: Path,
        frame_id: str,
        split: str,
        batch_name: str,
    ) -> str:
        """Upload one image plus editable prediction labels under a deterministic image ID."""
        results = self._project.upload(
            image_path=str(image_path),
            annotation_path=str(annotation_path),
            image_id=frame_id,
            split=split,
            batch_name=batch_name,
            is_prediction=True,
            metadata={"frame_id": frame_id},
        )
        if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
            raise RuntimeError("Roboflow SDK returned an unexpected upload response")
        image = results[0].get("image")
        if isinstance(image, str) and image:
            return image
        if isinstance(image, dict):
            image_id = image.get("id") or image.get("image_id")
            if isinstance(image_id, str) and image_id:
                return image_id
        # The SDK documents image_id as the image's ID. Persist the caller-provided,
        # deterministic ID only after a successful upload response.
        return frame_id

    def download_version(self, *, version: int, export_format: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        dataset = self._project.version(version).download(export_format, location=str(destination))
        location = getattr(dataset, "location", destination)
        return Path(location)
