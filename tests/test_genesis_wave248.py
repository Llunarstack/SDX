"""Genesis wave 248: chunked."""

from __future__ import annotations

from utils.world.chunked import chunked


def test_chunked():
    assert list(chunked([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
