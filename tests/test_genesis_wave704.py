"""Genesis wave 704: smoothstep01."""

from __future__ import annotations

from utils.world.smoothstep01 import smoothstep01


def test_smoothstep01():
    assert abs(smoothstep01(0) - 0.0) < 1e-12
    assert abs(smoothstep01(1) - 1.0) < 1e-12
    assert 0.4 < smoothstep01(0.5) < 0.6
