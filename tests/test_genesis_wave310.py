"""Genesis wave 310: sign."""

from __future__ import annotations

from utils.world.sign import sign


def test_sign():
    assert sign(3) == 1 and sign(-2) == -1 and sign(0) == 0
