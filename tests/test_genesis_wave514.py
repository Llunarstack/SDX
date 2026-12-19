"""Genesis wave 514: safe_div."""

from __future__ import annotations

from utils.world.safe_div import safe_div


def test_safe_div():
    assert safe_div(10, 2) == 5.0
    assert safe_div(10, 0, default=-1.0) == -1.0
