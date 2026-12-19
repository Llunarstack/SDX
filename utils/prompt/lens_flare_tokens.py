"""Lens flare / optical artifact prompt tokens."""

from __future__ import annotations


def lens_flare_tokens(*, intensity: str = "subtle") -> str:
    level = str(intensity).strip().lower()
    if level in {"strong", "heavy"}:
        return "prominent anamorphic lens flares, streaking highlights"
    if level in {"none", "off"}:
        return "clean optics, no flare"
    return "subtle lens flare, soft optical bloom"
