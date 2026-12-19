"""Estimate PCM byte rate for given format."""

from __future__ import annotations


def bytes_per_second(*, sr: int = 48000, channels: int = 2, sample_width: int = 2) -> int:
    return int(sr) * int(channels) * int(sample_width)
