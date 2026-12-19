"""Genesis wave 274: drop_first frames."""

from __future__ import annotations

from pipelines.video.drop_first import drop_first


def test_drop_first():
    assert drop_first([1, 2, 3, 4], 2) == [3, 4]
