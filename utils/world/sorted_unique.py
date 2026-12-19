"""Sort + unique for stable manifests."""

from __future__ import annotations


def sorted_unique(items: list[str]) -> list[str]:
    return sorted(set(items))
