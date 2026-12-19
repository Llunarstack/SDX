"""Tiny nullary memoizing wrapper."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def memo0(fn: Callable[[], T]) -> Callable[[], T]:
    cache: dict[str, T] = {}

    def _fn() -> T:
        if "v" not in cache:
            cache["v"] = fn()
        return cache["v"]

    return _fn
