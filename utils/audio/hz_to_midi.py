"""Convert frequency in Hz to MIDI note number."""

from __future__ import annotations

import math


def hz_to_midi(hz: float, *, a4: float = 440.0) -> float:
    f = max(1e-12, float(hz))
    return 69.0 + 12.0 * math.log2(f / float(a4))
