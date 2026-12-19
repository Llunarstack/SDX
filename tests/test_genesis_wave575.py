"""Genesis wave 575: rank_candidates."""

from __future__ import annotations

from utils.agentic.rank_candidates import rank_candidates


def test_rank_candidates():
    assert rank_candidates([0.2, 0.9, 0.5]) == [1, 2, 0]
