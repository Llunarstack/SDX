"""Genesis wave 476: erf."""

from __future__ import annotations

from utils.world.erf import erf


def test_erf():
    assert abs(erf(0.0)) < 1e-12
