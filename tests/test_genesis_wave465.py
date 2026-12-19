"""Genesis wave 465: repeat_sequence."""

from __future__ import annotations

from pipelines.video.repeat_sequence import repeat_sequence


def test_repeat_sequence():
    assert repeat_sequence([1, 2], 3) == [1, 2, 1, 2, 1, 2]
