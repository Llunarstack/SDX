"""Genesis wave 562: deg_mod."""

from __future__ import annotations

from utils.world.deg_mod import deg_mod


def test_deg_mod():
    assert abs(deg_mod(370) - 10.0) < 1e-9
