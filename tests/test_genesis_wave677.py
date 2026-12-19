"""Genesis wave 677: signum."""

from __future__ import annotations

from utils.world.signum import signum


def test_signum():
    assert signum(-3) == -1.0
    assert signum(0) == 0.0
