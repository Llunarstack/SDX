"""Genesis wave 661: duplicate_frame."""

from __future__ import annotations

from pipelines.video.duplicate_frame import duplicate_frame


def test_duplicate_frame():
    assert duplicate_frame([1, 2, 3], 1) == [1, 2, 2, 3]
