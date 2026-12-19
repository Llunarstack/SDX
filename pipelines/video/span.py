"""Longest prefix where all elements satisfy pred (like take_while length)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from pipelines.video.drop_while import drop_while
from pipelines.video.take_while import take_while

T = TypeVar("T")


def span(frames: Sequence[T], pred: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    return take_while(frames, pred), drop_while(frames, pred)
