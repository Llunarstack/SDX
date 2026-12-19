"""Contrast look tokens."""

from __future__ import annotations


def contrast_tokens(*, level: str = "medium") -> str:
    lv = str(level).strip().lower()
    if lv in {"high", "punchy"}:
        return "high contrast, deep blacks, bright highlights"
    if lv in {"low", "flat"}:
        return "low contrast, soft tonal range, flat lighting"
    return "balanced contrast, natural tonal range"
