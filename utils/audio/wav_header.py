"""Minimal WAV header size helpers (PCM16) without writing files."""

from __future__ import annotations


def pcm16_byte_size(*, samples: int, channels: int = 1) -> int:
    if samples < 0 or channels < 1:
        raise ValueError("invalid samples/channels")
    return 44 + samples * channels * 2


def pcm16_duration_sec(*, samples: int, sr: int) -> float:
    if sr <= 0:
        raise ValueError("sr must be positive")
    return float(samples) / float(sr)
