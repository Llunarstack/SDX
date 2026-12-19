"""Genesis wave 603: bounce_loop."""

from __future__ import annotations

from pipelines.video.bounce_loop import bounce_loop


def test_bounce_loop():
    assert bounce_loop([1, 2, 3, 4]) == [1, 2, 3, 4, 3, 2]
