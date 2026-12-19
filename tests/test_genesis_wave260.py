"""Genesis wave 260: even sample frames."""

from __future__ import annotations

from pipelines.video.even_sample import even_sample


def test_even_sample():
    assert even_sample(list(range(10)), 3) == [0, 4, 9]
    assert even_sample([7], 1) == [7]
