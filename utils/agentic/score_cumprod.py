"""Cumulative product of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_cumprod(scores: Sequence[float]) -> list[float]:
    out: list[float] = []
    prod = 1.0
    for s in scores:
        prod *= float(s)
        out.append(prod)
    return out
