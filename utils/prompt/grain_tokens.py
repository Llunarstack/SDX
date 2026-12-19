"""Film grain prompt tokens."""

from __future__ import annotations


def grain_tokens(*, amount: str = "fine") -> str:
    a = str(amount).strip().lower()
    if a in {"heavy", "coarse"}:
        return "heavy film grain, pronounced texture"
    if a in {"none", "clean"}:
        return "clean digital, no grain"
    return "fine film grain, subtle emulsion texture"
