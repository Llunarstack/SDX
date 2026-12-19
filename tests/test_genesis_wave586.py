"""Genesis wave 586: hold_first."""

from __future__ import annotations

from pipelines.video.hold_first import hold_first


def test_hold_first():
    assert hold_first([1, 2], 2) == [1, 1, 1, 2]
