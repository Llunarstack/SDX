"""Genesis wave 118: chunks."""

from __future__ import annotations

from utils.world.chunks import chunked_list, chunks


def test_chunks():
    assert list(chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert chunked_list(range(3), 2) == [[0, 1], [2]]
