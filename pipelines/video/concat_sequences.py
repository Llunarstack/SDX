"""Concatenate multiple frame sequences."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def concat_sequences(*seqs: Sequence[T]) -> list[T]:
    out: list[T] = []
    for seq in seqs:
        out.extend(seq)
    return out
