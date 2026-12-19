"""Genesis wave 764: nonzero."""

from __future__ import annotations

from utils.world.nonzero import nonzero


def test_nonzero():
    assert nonzero(1e-3) is True
    assert nonzero(0.0) is False
