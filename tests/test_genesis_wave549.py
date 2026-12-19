"""Genesis wave 549: sign_zero."""

from __future__ import annotations

from utils.world.sign_zero import sign_zero


def test_sign_zero():
    assert sign_zero(5) == 1
    assert sign_zero(-2) == -1
    assert sign_zero(0) == 0
