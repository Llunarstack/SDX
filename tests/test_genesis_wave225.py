"""Genesis wave 225: stride take."""

from __future__ import annotations

from pipelines.video.stride_take import stride_take


def test_stride_take():
    assert stride_take(list(range(10)), stride=3) == [0, 3, 6, 9]
    assert stride_take(list(range(10)), stride=3, offset=1) == [1, 4, 7]
