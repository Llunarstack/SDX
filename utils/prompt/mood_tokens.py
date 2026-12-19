"""Mood / emotion prompt token presets."""

from __future__ import annotations

_MOODS = {
    "hopeful": "hopeful atmosphere, soft optimism, gentle light",
    "tense": "tense atmosphere, unease, tight framing",
    "melancholy": "melancholy mood, muted palette, quiet solitude",
    "euphoric": "euphoric energy, vivid color, expansive motion",
    "ominous": "ominous mood, deep shadows, foreboding stillness",
}


def mood_tokens(mood: str = "hopeful") -> str:
    return _MOODS.get(str(mood).strip().lower(), str(mood))
