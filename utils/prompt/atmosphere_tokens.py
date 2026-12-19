"""Atmospheric depth prompt tokens."""

from __future__ import annotations


def atmosphere_tokens(*, density: str = "medium") -> str:
    d = str(density).strip().lower()
    if d in {"heavy", "thick"}:
        return "heavy atmospheric haze, strong aerial perspective"
    if d in {"none", "clear"}:
        return "crystal clear air, no haze"
    return "soft atmospheric perspective, gentle haze"
