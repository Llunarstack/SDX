"""Genesis wave 610: freeze_frame."""

from __future__ import annotations

from pipelines.video.freeze_frame import freeze_frame


def test_freeze_frame():
    assert freeze_frame([1, 2, 3], 1, 2) == [1, 2, 2, 2, 3]
