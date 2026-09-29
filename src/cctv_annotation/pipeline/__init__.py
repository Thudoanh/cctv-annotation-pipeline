"""Composable orchestration for the CCTV annotation stages."""

from .context import PipelineContext
from .runner import PipelineRunner

__all__ = ["PipelineContext", "PipelineRunner"]
