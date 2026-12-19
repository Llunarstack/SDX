"""Remap value from [in0,in1] into [out0,out1]."""

from __future__ import annotations

from utils.world.inv_lerp import inv_lerp
from utils.world.lerp import lerp


def remap(value: float, in0: float, in1: float, out0: float, out1: float) -> float:
    return lerp(out0, out1, inv_lerp(in0, in1, value))
