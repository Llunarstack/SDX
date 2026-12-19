"""Genesis wave 624: replace_range."""

from __future__ import annotations

from pipelines.video.replace_range import replace_range


def test_replace_range():
    assert replace_range([1, 2, 3, 4, 5], 1, 4, [9, 9]) == [1, 9, 9, 5]
