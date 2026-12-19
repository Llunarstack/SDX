"""Lengths of nested frame lists."""

from __future__ import annotations

from collections.abc import Sequence


def lengths(groups: Sequence[Sequence]) -> list[int]:
    return [len(g) for g in groups]
