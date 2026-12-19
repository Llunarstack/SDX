"""Genesis wave 763: count_where / any_where."""

from __future__ import annotations

from pipelines.video.any_where import any_where
from pipelines.video.count_where import count_where


def test_count_any_where():
    assert count_where([1, 2, 3, 4], lambda x: x > 2) == 2
    assert any_where([1, 2, 3], lambda x: x == 2) is True
