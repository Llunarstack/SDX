"""Transpose a list of equal-length lists (zip*)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def transpose_lists(rows: Sequence[Sequence[T]]) -> list[list[T]]:
    if not rows:
        return []
    return [list(col) for col in zip(*rows, strict=True)]
