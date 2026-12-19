"""Genesis wave 385: clip01."""

from __future__ import annotations

from utils.world.clip01 import clip01


def test_clip01():
    assert clip01(-1) == 0.0 and clip01(2) == 1.0
