"""Genesis wave 606: pow_int."""

from __future__ import annotations

from utils.world.pow_int import pow_int


def test_pow_int():
    assert abs(pow_int(2, 10) - 1024.0) < 1e-9
