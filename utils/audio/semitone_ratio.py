"""Semitone to frequency ratio helpers."""

from __future__ import annotations

import math


def semitone_to_ratio(semitones: float) -> float:
    return math.pow(2.0, float(semitones) / 12.0)


def ratio_to_semitone(ratio: float) -> float:
    return 12.0 * math.log2(max(1e-12, float(ratio)))
