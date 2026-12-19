"""Lens focal-length style tokens."""

from __future__ import annotations


def lens_tokens(*, mm: int = 50) -> str:
    f = int(mm)
    if f <= 24:
        return f"{f}mm ultra-wide lens, exaggerated perspective"
    if f <= 35:
        return f"{f}mm wide lens, environmental context"
    if f <= 70:
        return f"{f}mm standard lens, natural look"
    if f <= 135:
        return f"{f}mm short telephoto, subject isolation"
    return f"{f}mm telephoto compression, distant subject"
