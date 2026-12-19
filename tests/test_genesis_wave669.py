"""Genesis wave 669: cycle_left."""

from __future__ import annotations

from pipelines.video.cycle_left import cycle_left


def test_cycle_left():
    assert cycle_left([1, 2, 3], 1) == [2, 3, 1]
