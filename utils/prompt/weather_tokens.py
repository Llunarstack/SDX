"""Weather / atmosphere prompt tokens."""

from __future__ import annotations

_WEATHER = {
    "fog": "dense fog, soft diffusion, muted distance",
    "rain": "rain-slick surfaces, falling droplets, wet reflections",
    "snow": "falling snow, cold blue ambient, soft flakes",
    "clear": "clear air, sharp distant detail, crisp contrast",
    "storm": "stormy sky, dramatic clouds, wind-swept motion",
}


def weather_tokens(kind: str = "clear") -> str:
    return _WEATHER.get(str(kind).strip().lower(), str(kind))
