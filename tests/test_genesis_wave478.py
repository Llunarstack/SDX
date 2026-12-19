"""Genesis wave 478: concat_sequences."""

from __future__ import annotations

from pipelines.video.concat_sequences import concat_sequences


def test_concat_sequences():
    assert concat_sequences([1, 2], [3], [4, 5]) == [1, 2, 3, 4, 5]
