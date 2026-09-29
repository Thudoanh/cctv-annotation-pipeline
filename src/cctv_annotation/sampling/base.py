"""Contracts for P2 sampling implementations."""

from __future__ import annotations

from typing import Protocol, Sequence

from cctv_annotation.manifest import ClipManifestRecord, SampledFrameRecord


class SamplingRequest(Protocol):
    """Configuration values a sampler needs, without binding it to YAML."""

    strategy: str
    interval_seconds: float
    min_frames_per_clip: int
    max_frames_per_clip: int | None


class FrameSampler(Protocol):
    """Select unique, deterministic frame records for a single clip in P2."""

    def sample(
        self, clip: ClipManifestRecord, request: SamplingRequest
    ) -> Sequence[SampledFrameRecord]:
        """Return proposed frame records; the caller owns durable persistence."""
