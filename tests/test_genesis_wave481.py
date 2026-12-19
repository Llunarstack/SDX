"""Genesis wave 481: mirror_sequence."""

from __future__ import annotations

from pipelines.video.mirror_sequence import mirror_sequence


def test_mirror_sequence():
    assert mirror_sequence([1, 2, 3, 4]) == [1, 2, 3, 4, 3, 2]
