"""Genesis wave 470: take_every."""

from __future__ import annotations

from pipelines.video.take_every import take_every


def test_take_every():
    assert take_every([0, 1, 2, 3, 4, 5], 2) == [0, 2, 4]
