"""Roboflow client contract. P0 intentionally performs no network calls."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Protocol

from cctv_annotation.manifest import RecordStatus


class RoboflowImage(Protocol):
    """Result needed to associate a pipeline frame with a remote image."""

    image_id: str


class RoboflowExport(Protocol):
    """Result needed to track a dataset export without assuming its API shape."""

    export_id: str
    local_path: Path | None


class RoboflowClient(Protocol):
    """Future adapter for image upload, correction status sync, and export."""

    def upload_image(self, *, image_path: Path, frame_id: str) -> RoboflowImage:
        """Upload one image idempotently and return its remote identity."""

    def associate_preannotation(
        self, *, image_id: str, prediction_payload: Mapping[str, object]
    ) -> None:
        """Attach model predictions as editable suggestions, never as ground truth."""

    def get_annotation_status(self, *, image_id: str) -> RecordStatus:
        """Read the remotely observed human/review lifecycle state."""

    def export_dataset(self, *, export_format: str) -> RoboflowExport:
        """Request or retrieve an approved annotation dataset export."""
