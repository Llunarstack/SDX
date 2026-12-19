"""Coerce a value to a list (wrap scalars; copy sequences)."""

from __future__ import annotations

from typing import Any


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return [value]
