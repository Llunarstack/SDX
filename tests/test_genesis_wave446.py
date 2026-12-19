"""Genesis wave 446: tanh."""

from __future__ import annotations

from utils.world.tanh import tanh


def test_tanh():
    assert abs(tanh(0.0)) < 1e-12
