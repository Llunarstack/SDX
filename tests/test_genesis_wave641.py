"""Genesis wave 641: overwrite_at."""

from __future__ import annotations

from pipelines.video.overwrite_at import overwrite_at


def test_overwrite_at():
    assert overwrite_at([1, 2, 3], 1, 9) == [1, 9, 3]
