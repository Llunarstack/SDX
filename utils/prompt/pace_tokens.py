"""Pacing / energy prompt tokens."""

from __future__ import annotations


def pace_tokens(*, pace: str = "steady") -> str:
    p = str(pace).strip().lower()
    if p in {"fast", "frantic"}:
        return "fast pacing, urgent energy, quick cuts implied"
    if p in {"slow", "meditative"}:
        return "slow pacing, meditative stillness, lingering holds"
    return "steady pacing, measured rhythm"
