"""Product of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_product(scores: Sequence[float]) -> float:
    prod = 1.0
    for s in scores:
        prod *= float(s)
    return prod
