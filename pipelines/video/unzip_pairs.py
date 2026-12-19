"""Unzip a sequence of pairs into two lists."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

A = TypeVar("A")
B = TypeVar("B")


def unzip_pairs(pairs: Sequence[tuple[A, B]]) -> tuple[list[A], list[B]]:
    left: list[A] = []
    right: list[B] = []
    for a, b in pairs:
        left.append(a)
        right.append(b)
    return left, right
