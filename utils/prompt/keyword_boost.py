"""Repeat a keyword for soft emphasis (use sparingly)."""

from __future__ import annotations


def keyword_boost(keyword: str, *, times: int = 1) -> str:
    k = str(keyword).strip()
    n = max(1, min(3, int(times)))
    return ", ".join([k] * n)
