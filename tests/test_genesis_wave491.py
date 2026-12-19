"""Genesis wave 491: rotate_right."""

from __future__ import annotations

from pipelines.video.rotate_right import rotate_right


def test_rotate_right():
    assert rotate_right([1, 2, 3, 4], 1) == [4, 1, 2, 3]
