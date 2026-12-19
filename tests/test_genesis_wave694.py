"""Genesis wave 694: first/last frame."""

from __future__ import annotations

from pipelines.video.first_frame import first_frame
from pipelines.video.last_frame import last_frame


def test_first_last_frame():
    assert first_frame([1, 2, 3]) == 1
    assert last_frame([1, 2, 3]) == 3
    assert first_frame([]) is None
