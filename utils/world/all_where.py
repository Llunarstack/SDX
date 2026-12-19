"""True if all values in an iterable satisfy pred — tiny helper."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

T = TypeVar("T")


def all_where(items: Iterable[T], pred: Callable[[T], bool]) -> bool:
    return all(pred(x) for x in items)
