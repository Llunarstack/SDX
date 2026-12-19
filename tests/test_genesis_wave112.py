"""Genesis wave 112: truthy."""

from __future__ import annotations

from utils.world.truthy import truthy


def test_truthy():
    assert truthy("yes") and truthy(1) and truthy(True)
    assert not truthy("no") and not truthy(0) and not truthy(None)
