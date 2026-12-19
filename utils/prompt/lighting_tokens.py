"""Lighting prompt token presets."""

from __future__ import annotations

_LIGHTS = {
    "golden": "golden hour warm sidelight, long soft shadows",
    "overcast": "soft overcast diffuse light, low contrast",
    "neon": "neon rim light, saturated practicals, night ambience",
    "studio": "clean studio softbox key, controlled fill",
    "noir": "hard noir key, deep shadows, high contrast",
}


def lighting_tokens(style: str = "studio") -> str:
    key = str(style).strip().lower()
    return _LIGHTS.get(key, str(style))
