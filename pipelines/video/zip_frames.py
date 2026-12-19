"""Zip two frame lists into pairs (truncated to shorter)."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")
U = TypeVar("U")


def zip_frames(a: list[T], b: list[U]) -> list[tuple[T, U]]:
    return list(zip(a, b, strict=False))
