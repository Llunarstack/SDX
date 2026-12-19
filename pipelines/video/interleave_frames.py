"""Interleave two equal-or-unequal frame sequences A0,B0,A1,B1,..."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def interleave_frames(a: Sequence[T], b: Sequence[T]) -> list[T]:
    out: list[T] = []
    n = max(len(a), len(b))
    for i in range(n):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
    return out
