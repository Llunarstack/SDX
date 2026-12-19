"""Map common aspect ratios to prompt tokens."""

from __future__ import annotations

_ASPECTS = {
    "1:1": "square composition",
    "16:9": "widescreen cinematic frame",
    "9:16": "vertical portrait frame",
    "4:3": "classic four-three frame",
    "3:2": "photo three-two frame",
    "21:9": "ultra-wide cinematic frame",
}


def aspect_tokens(ratio: str) -> str:
    key = str(ratio).strip().lower().replace(" ", "")
    return _ASPECTS.get(key, f"aspect ratio {ratio}")
