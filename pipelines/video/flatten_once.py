"""Flatten one level of nested frame lists."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

T = TypeVar("T")


def flatten_once(items: Iterable[T | list[T]]) -> list[T]:
    out: list[T] = []
    for item in items:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)  # type: ignore[arg-type]
    return out
