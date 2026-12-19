"""Era / decade aesthetic prompt tokens."""

from __future__ import annotations

_ERAS = {
    "1920s": "1920s aesthetic, silent-era grain, art deco",
    "1950s": "1950s Americana, technicolor vibe, chrome and pastels",
    "1980s": "1980s neon, VHS softness, synthwave palette",
    "1990s": "1990s snapshot, consumer film, casual framing",
    "2000s": "early-2000s digicam look, flash harshness",
}


def era_tokens(era: str = "1980s") -> str:
    return _ERAS.get(str(era).strip().lower(), str(era))
