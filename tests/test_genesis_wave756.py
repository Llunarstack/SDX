"""Genesis wave 756: enumerate_frames."""

from __future__ import annotations

from pipelines.video.enumerate_frames import enumerate_frames


def test_enumerate_frames():
    assert enumerate_frames(["a", "b"], start=1) == [(1, "a"), (2, "b")]
