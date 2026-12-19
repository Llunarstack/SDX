"""Join tokens with spaces."""

from __future__ import annotations

from collections.abc import Sequence


def space_join(parts: Sequence[str]) -> str:
    return " ".join(str(p).strip() for p in parts if str(p).strip())
