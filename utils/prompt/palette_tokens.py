"""Color palette direction tokens."""

from __future__ import annotations

_PALETTES = {
    "warm": "warm palette, amber and terracotta accents",
    "cool": "cool palette, steel blues and teals",
    "muted": "muted desaturated palette, soft neutrals",
    "neon": "neon palette, electric accents on dark grounds",
    "earth": "earthy palette, ochre, umber, olive",
}


def palette_tokens(kind: str = "muted") -> str:
    return _PALETTES.get(str(kind).strip().lower(), str(kind))
