"""Compose two single-arg functions (g ∘ f)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")


def compose(g: Callable[[B], C], f: Callable[[A], B]) -> Callable[[A], C]:
    def _fn(x: A) -> C:
        return g(f(x))

    return _fn
