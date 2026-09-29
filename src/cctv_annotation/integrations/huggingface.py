"""Hugging Face client contract. P0 intentionally performs no network calls."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence


class HuggingFaceFile(Protocol):
    """Minimal metadata required to build a clip manifest."""

    path: str
    size_bytes: int | None
    revision: str | None


class HuggingFaceClient(Protocol):
    """Future adapter for private datasets, on-demand transfer, and versioned upload."""

    def list_files(self, *, repo_id: str, revision: str | None = None) -> Sequence[HuggingFaceFile]:
        """List dataset files without prescribing an SDK."""

    def download_file(self, *, repo_id: str, path: str, destination: Path) -> Path:
        """Download one file on demand and return its local path."""

    def upload_dataset_artifact(
        self, *, repo_id: str, artifact_path: Path, revision: str | None = None
    ) -> str:
        """Upload a final dataset artefact and return its immutable revision identifier."""
