"""Zip adjacent frames into (prev, next) pairs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def zip_pairs(frames: Sequence[T]) -> list[tuple[T, T]]:
    return [(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
