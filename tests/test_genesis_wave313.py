"""Genesis wave 313: zip frames."""

from __future__ import annotations

from pipelines.video.zip_frames import zip_frames


def test_zip_frames():
    assert zip_frames([1, 2, 3], ["a", "b"]) == [(1, "a"), (2, "b")]
