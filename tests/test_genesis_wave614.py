"""Genesis wave 614: nth_root."""

from __future__ import annotations

from utils.world.nth_root import nth_root


def test_nth_root():
    assert abs(nth_root(27, 3) - 3.0) < 1e-9
