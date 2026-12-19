"""Genesis wave 303: saturate."""

from __future__ import annotations

from utils.world.saturate import saturate


def test_saturate():
    assert saturate(-1) == 0.0
    assert saturate(0.5) == 0.5
    assert saturate(2) == 1.0
