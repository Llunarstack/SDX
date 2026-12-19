"""Positive quality prompt tokens."""

from __future__ import annotations


def quality_tokens(*, level: str = "high") -> str:
    lv = str(level).strip().lower()
    if lv in {"ultra", "max"}:
        return "masterpiece, ultra detailed, sharp focus, 8k"
    if lv in {"low", "draft"}:
        return "sketch quality, rough draft"
    return "high quality, detailed, sharp focus"
