"""Genesis wave 590: shuffle_frames."""

from __future__ import annotations

from pipelines.video.shuffle_frames import shuffle_frames


def test_shuffle_frames():
    out = shuffle_frames([1, 2, 3, 4, 5], seed=7)
    assert sorted(out) == [1, 2, 3, 4, 5]
    assert out == shuffle_frames([1, 2, 3, 4, 5], seed=7)
