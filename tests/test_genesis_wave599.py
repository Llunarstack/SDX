"""Genesis wave 599: reverse_pairs."""

from __future__ import annotations

from pipelines.video.reverse_pairs import reverse_pairs


def test_reverse_pairs():
    assert reverse_pairs([1, 2, 3, 4, 5]) == [2, 1, 4, 3, 5]
