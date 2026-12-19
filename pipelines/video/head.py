"""First n frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def head(frames: Sequence[T], n: int) -> list[T]:
    return list(frames[: max(0, int(n))])
