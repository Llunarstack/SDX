"""Return a dict without selected keys."""

from __future__ import annotations

from typing import Any


def omit(data: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    skip = set(keys)
    return {k: v for k, v in data.items() if k not in skip}
