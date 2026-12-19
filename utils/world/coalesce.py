"""Return first non-None / non-empty value."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def coalesce(*values: T | None, default: T | None = None) -> T | None:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return default
