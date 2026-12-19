"""Physical medium tokens."""

from __future__ import annotations

_MEDIA = {
    "oil": "oil painting, visible brush texture, layered pigment",
    "watercolor": "watercolor wash, paper tooth, translucent layers",
    "charcoal": "charcoal drawing, smudged blacks, paper grain",
    "digital": "digital painting, clean strokes, tablet medium",
    "photo": "photographic capture, lens optics, sensor noise",
}


def medium_tokens(kind: str = "digital") -> str:
    return _MEDIA.get(str(kind).strip().lower(), str(kind))
