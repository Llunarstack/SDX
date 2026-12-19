"""Genesis wave 748: all_same."""

from __future__ import annotations

from pipelines.video.all_same import all_same


def test_all_same():
    assert all_same([1, 1, 1]) is True
    assert all_same([1, 2]) is False
