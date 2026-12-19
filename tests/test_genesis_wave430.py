"""Genesis wave 430: take_slice."""

from __future__ import annotations

from pipelines.video.take_slice import take_slice


def test_take_slice():
    assert take_slice([0, 1, 2, 3, 4], 1, 4) == [1, 2, 3]
