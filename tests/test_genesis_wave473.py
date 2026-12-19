"""Genesis wave 473: split_chunks."""

from __future__ import annotations

from pipelines.video.split_chunks import split_chunks


def test_split_chunks():
    assert split_chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
