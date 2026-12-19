"""Output format / medium tokens."""

from __future__ import annotations

_FORMATS = {
    "still": "still photograph, single frame",
    "cinematic": "cinematic still, filmic framing",
    "illustration": "illustration, deliberate graphic design",
    "3d": "3d render, clean materials",
    "mixed": "mixed media collage aesthetic",
}


def format_tokens(kind: str = "still") -> str:
    return _FORMATS.get(str(kind).strip().lower(), str(kind))
