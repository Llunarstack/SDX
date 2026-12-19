"""Convert cents to frequency ratio (and back)."""

from __future__ import annotations

import math


def cents_to_ratio(cents: float) -> float:
    return math.pow(2.0, float(cents) / 1200.0)


def ratio_to_cents(ratio: float) -> float:
    return 1200.0 * math.log2(max(1e-12, float(ratio)))
