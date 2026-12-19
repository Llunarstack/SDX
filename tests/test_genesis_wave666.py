"""Genesis wave 666: remove_at."""

from __future__ import annotations

from pipelines.video.remove_at import remove_at


def test_remove_at():
    assert remove_at([1, 2, 3, 4], 1) == [1, 3, 4]
