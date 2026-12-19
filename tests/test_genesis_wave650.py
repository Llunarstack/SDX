"""Genesis wave 650: swap_frames."""

from __future__ import annotations

from pipelines.video.swap_frames import swap_frames


def test_swap_frames():
    assert swap_frames([1, 2, 3], 0, 2) == [3, 2, 1]
