"""Genesis wave 487: rotate_left."""

from __future__ import annotations

from pipelines.video.rotate_left import rotate_left


def test_rotate_left():
    assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]
