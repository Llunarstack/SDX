"""Genesis wave 459: dedupe_adjacent."""

from __future__ import annotations

from pipelines.video.dedupe_adjacent import dedupe_adjacent


def test_dedupe_adjacent():
    assert dedupe_adjacent([1, 1, 2, 2, 2, 3]) == [1, 2, 3]
