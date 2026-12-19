"""Genesis wave 397: copysign."""

from __future__ import annotations

from utils.world.copysign import copysign


def test_copysign():
    assert copysign(2.0, -1.0) == -2.0
    assert copysign(-3.0, 1.0) == 3.0
