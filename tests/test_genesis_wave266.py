"""Genesis wave 266: drop_last frames."""

from __future__ import annotations

from pipelines.video.drop_last import drop_last


def test_drop_last():
    assert drop_last([1, 2, 3, 4], 2) == [1, 2]
    assert drop_last([1, 2], 5) == []
