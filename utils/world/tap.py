"""Call side-effect fn with value, return value unchanged."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def tap(value: T, fn: Callable[[T], object]) -> T:
    fn(value)
    return value
