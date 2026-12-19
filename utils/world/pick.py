"""Pick a subset of dict keys (ignore missing)."""

from __future__ import annotations

from typing import Any


def pick(data: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {k: data[k] for k in keys if k in data}
