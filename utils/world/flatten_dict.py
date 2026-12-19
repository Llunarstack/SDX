"""Flatten nested dicts with dotted keys for manifest diffs."""

from __future__ import annotations

from typing import Any


def flatten_dict(data: dict[str, Any], *, sep: str = ".") -> dict[str, Any]:
    out: dict[str, Any] = {}

    def walk(obj: Any, prefix: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}{sep}{k}" if prefix else str(k)
                walk(v, key)
        else:
            out[prefix] = obj

    walk(data, "")
    return out
