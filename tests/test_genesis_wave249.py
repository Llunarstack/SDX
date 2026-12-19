"""Genesis wave 249: loop count."""

from __future__ import annotations

from pipelines.video.loop_count import loop_count


def test_loop_count():
    assert loop_count([1, 2], loops=3) == [1, 2, 1, 2, 1, 2]
