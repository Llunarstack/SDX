"""Convert MIDI note number to frequency in Hz."""

from __future__ import annotations

import math


def midi_to_hz(note: float, *, a4: float = 440.0) -> float:
    return float(a4) * math.pow(2.0, (float(note) - 69.0) / 12.0)
