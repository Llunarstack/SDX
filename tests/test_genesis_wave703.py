"""Genesis wave 703: nth_frame."""

from __future__ import annotations

from pipelines.video.nth_frame import nth_frame


def test_nth_frame():
    assert nth_frame([10, 20, 30], 1) == 20
    assert nth_frame([10], 5) is None
