"""Genesis wave 294: smoothstep."""

from __future__ import annotations

from utils.world.smootherstep import smootherstep
from utils.world.smoothstep import smoothstep


def test_smoothstep():
    assert abs(smoothstep(0, 1, 0.5) - 0.5) < 1e-9
    assert smoothstep(0, 1, 0) == 0
    assert smoothstep(0, 1, 1) == 1
    assert 0 < smootherstep(0, 1, 0.5) < 1
