"""Remap value from [in0,in1] to [out0,out1] with clamped input."""

from __future__ import annotations

from utils.world.inverse_lerp_clamped import inverse_lerp_clamped
from utils.world.lerp_clamped import lerp_clamped


def remap_clamped(value: float, in0: float, in1: float, out0: float, out1: float) -> float:
    t = inverse_lerp_clamped(in0, in1, value)
    return lerp_clamped(out0, out1, t)
