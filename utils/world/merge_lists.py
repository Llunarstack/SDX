"""Merge lists with optional dedupe for CLI multi-flags."""

from __future__ import annotations

from utils.world.dedupe import dedupe


def merge_lists(*lists: list[str], unique: bool = True) -> list[str]:
    out: list[str] = []
    for lst in lists:
        out.extend(lst or [])
    return dedupe(out) if unique else out
