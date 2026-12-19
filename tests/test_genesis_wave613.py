"""Genesis wave 613: cut_on_index."""

from __future__ import annotations

from pipelines.video.cut_on_index import cut_on_index


def test_cut_on_index():
    assert cut_on_index([1, 2, 3, 4], 2) == ([1, 2], [3, 4])
