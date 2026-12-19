"""Genesis wave 116: pairwise."""

from __future__ import annotations

from utils.world.pairwise import pairwise


def test_pairwise():
    assert list(pairwise([1, 2, 3, 4])) == [(1, 2), (2, 3), (3, 4)]
    assert list(pairwise([])) == []
