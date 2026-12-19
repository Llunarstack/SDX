"""Zip two sequences and map a binary function."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

A = TypeVar("A")
B = TypeVar("B")
R = TypeVar("R")


def zip_map(a: Sequence[A], b: Sequence[B], fn: Callable[[A, B], R]) -> list[R]:
    return [fn(x, y) for x, y in zip(a, b, strict=False)]
