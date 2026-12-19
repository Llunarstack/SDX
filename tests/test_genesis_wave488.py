"""Genesis wave 488: gamma_fn."""

from __future__ import annotations

from utils.world.gamma_fn import gamma_fn


def test_gamma_fn():
    assert abs(gamma_fn(5.0) - 24.0) < 1e-9
