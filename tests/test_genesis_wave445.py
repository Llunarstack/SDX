"""Genesis wave 445: hold_last."""

from __future__ import annotations

from pipelines.video.hold_last import hold_last


def test_hold_last():
    assert hold_last([1, 2], 3) == [1, 2, 2, 2, 2]
