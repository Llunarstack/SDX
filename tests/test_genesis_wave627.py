"""Genesis wave 627: extract_range."""

from __future__ import annotations

from pipelines.video.extract_range import extract_range


def test_extract_range():
    assert extract_range([0, 1, 2, 3, 4], 1, 4) == [1, 2, 3]
