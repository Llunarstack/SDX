"""Genesis wave 328: pow2 helpers."""

from __future__ import annotations

from utils.world.pow2 import next_pow2, prev_pow2


def test_pow2():
    assert next_pow2(1000) == 1024
    assert prev_pow2(1000) == 512
    assert next_pow2(1) == 1
