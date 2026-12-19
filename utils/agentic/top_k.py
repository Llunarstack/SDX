"""Select top-k indices by score."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.rank_candidates import rank_candidates


def top_k(scores: Sequence[float], k: int) -> list[int]:
    ranked = rank_candidates(scores)
    return ranked[: max(0, int(k))]
