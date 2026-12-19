"""Genesis wave 645: insert_at."""

from __future__ import annotations

from pipelines.video.insert_at import insert_at


def test_insert_at():
    assert insert_at([1, 2, 4], 2, 3) == [1, 2, 3, 4]
    assert insert_at([1, 4], 1, [2, 3]) == [1, 2, 3, 4]
