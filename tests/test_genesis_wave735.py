"""Genesis wave 735: saturate01."""

from __future__ import annotations

from utils.world.saturate01 import saturate01


def test_saturate01():
    assert saturate01(1.5) == 1.0
    assert saturate01(-1) == 0.0
