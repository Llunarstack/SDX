"""Genesis wave 110: clamp."""

from __future__ import annotations

from utils.world.clamp import clamp
from utils.world.clamp_int import clamp_int


def test_clamp():
    assert clamp(1.5, 0.0, 1.0) == 1.0
    assert clamp(-1.0, 0.0, 1.0) == 0.0
    assert clamp_int(50, 0, 10) == 10
