"""Genesis wave 674: cycle_right."""

from __future__ import annotations

from pipelines.video.cycle_right import cycle_right


def test_cycle_right():
    assert cycle_right([1, 2, 3], 1) == [3, 1, 2]
