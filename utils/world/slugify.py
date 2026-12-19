"""Filesystem-safe slugs for project / look / DNA names."""

from __future__ import annotations

import re

_NON = re.compile(r"[^a-z0-9]+")


def slugify(text: str, *, max_len: int = 64) -> str:
    s = _NON.sub("-", (text or "").strip().lower()).strip("-")
    if not s:
        s = "untitled"
    return s[:max_len].rstrip("-")
