"""Call fn(value) — tiny alias for readability."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

A = TypeVar("A")
B = TypeVar("B")


def apply(fn: Callable[[A], B], value: A) -> B:
    return fn(value)
