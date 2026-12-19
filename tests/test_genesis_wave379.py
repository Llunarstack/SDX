"""Genesis wave 379: mode."""

from __future__ import annotations

from utils.world.mode import mode


def test_mode():
    assert mode([1, 2, 2, 3, 2]) == 2
