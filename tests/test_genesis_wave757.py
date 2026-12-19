"""Genesis wave 757: select."""

from __future__ import annotations

from utils.world.select import select


def test_select():
    assert select(True, 1, 2) == 1
    assert select(False, 1, 2) == 2
