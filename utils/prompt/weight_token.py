"""Format a weighted prompt token like (word:1.2)."""

from __future__ import annotations


def weight_token(word: str, weight: float = 1.1) -> str:
    w = str(word).strip()
    return f"({w}:{float(weight):.2f})"
