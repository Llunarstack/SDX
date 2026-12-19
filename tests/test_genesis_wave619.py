"""Genesis wave 619: splice."""

from __future__ import annotations

from pipelines.video.splice import splice


def test_splice():
    assert splice([1, 2, 5], 2, [3, 4]) == [1, 2, 3, 4, 5]
