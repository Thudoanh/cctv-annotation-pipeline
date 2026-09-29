"""Production Hugging Face Hub adapter with lazy, single-file downloads."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HubFile:
    path: str
    size_bytes: int | None
    revision: str | None


class HuggingFaceHubClient:
    """Thin adapter around documented ``huggingface_hub`` file-level APIs."""

    def __init__(self, token_env: str = "HF_TOKEN") -> None:
        token = os.environ.get(token_env)
        if not token:
            raise RuntimeError(f"Missing required environment variable: {token_env}")
        try:
            from huggingface_hub import HfApi
        except ImportError as error:
            raise RuntimeError("Install the 'runtime' extra to use Hugging Face stages") from error
        self._token = token
        self._api = HfApi(token=token)

    def list_files(self, *, repo_id: str, revision: str, repo_type: str) -> list[HubFile]:
        files: list[HubFile] = []
        for entry in self._api.list_repo_tree(
            repo_id=repo_id, repo_type=repo_type, revision=revision, recursive=True
        ):
            path = getattr(entry, "path", None)
            if isinstance(path, str) and hasattr(entry, "size"):
                files.append(HubFile(path=path, size_bytes=getattr(entry, "size", None), revision=revision))
        return files

    def download_file(
        self, *, repo_id: str, path: str, revision: str, repo_type: str, destination: Path
    ) -> Path:
        """Materialize one requested file in the configured local cache directory."""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError("Install the 'runtime' extra to use Hugging Face stages") from error
        destination.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=path,
                repo_type=repo_type,
                revision=revision,
                token=self._token,
            )
        )
        local_path = destination / Path(path).name
        if cached.resolve() != local_path.resolve():
            shutil.copy2(cached, local_path)
        return local_path

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder: Path,
        path_in_repo: str,
        private: bool,
        commit_message: str,
    ) -> str:
        self._api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        info = self._api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(folder),
            path_in_repo=path_in_repo,
            commit_message=commit_message,
        )
        return str(getattr(info, "oid", ""))

    def path_exists(self, *, repo_id: str, path: str, revision: str = "main") -> bool:
        return any(
            getattr(entry, "path", None) == path
            for entry in self._api.list_repo_tree(
                repo_id=repo_id, repo_type="dataset", revision=revision, recursive=True
            )
        )
