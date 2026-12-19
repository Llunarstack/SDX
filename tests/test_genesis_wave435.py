"""Genesis wave 435: pad_frames."""

from __future__ import annotations

from pipelines.video.pad_frames import pad_frames


def test_pad_frames():
    assert pad_frames(["a", "b"], left=1, right=2) == ["a", "a", "b", "b", "b"]
