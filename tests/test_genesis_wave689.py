"""Genesis wave 689: div_mod."""

from __future__ import annotations

from utils.world.div_mod import div_mod


def test_div_mod():
    assert div_mod(17, 5) == (3, 2)
