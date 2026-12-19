"""Genesis wave 540: quantize."""

from __future__ import annotations

from utils.world.quantize import quantize


def test_quantize():
    assert quantize(13, 5) == 15.0
