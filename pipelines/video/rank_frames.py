"""Dense ranks of numeric frames (0-based, ties share min rank)."""

from __future__ import annotations

from collections.abc import Sequence


def rank_frames(frames: Sequence[float]) -> list[int]:
    vals = [float(x) for x in frames]
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0] * len(vals)
    rank = 0
    for k, i in enumerate(order):
        if k > 0 and vals[i] != vals[order[k - 1]]:
            rank = k
        ranks[i] = rank
    return ranks
