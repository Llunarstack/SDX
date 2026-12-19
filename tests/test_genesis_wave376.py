"""Genesis wave 376: IQR."""

from __future__ import annotations

from utils.world.iqr import iqr


def test_iqr():
    assert abs(iqr([1, 2, 3, 4, 5, 6, 7, 8]) - 3.5) < 1e-9
