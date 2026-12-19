"""Clamp fps to a sane positive range."""

from __future__ import annotations


def validate_fps(fps: float, *, lo: float = 1.0, hi: float = 240.0) -> float:
    return max(float(lo), min(float(hi), float(fps)))
