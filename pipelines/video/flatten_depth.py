"""Recursively flatten nested lists of frames (non-list leaves)."""

from __future__ import annotations

from typing import Any


def flatten_depth(tree: Any) -> list[Any]:
    if not isinstance(tree, list):
        return [tree]
    out: list[Any] = []
    for item in tree:
        out.extend(flatten_depth(item))
    return out
