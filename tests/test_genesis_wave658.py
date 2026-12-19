"""Genesis wave 658: move_frame."""

from __future__ import annotations

from pipelines.video.move_frame import move_frame


def test_move_frame():
    assert move_frame([1, 2, 3, 4], 3, 0) == [4, 1, 2, 3]
