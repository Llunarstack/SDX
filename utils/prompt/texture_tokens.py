"""Surface texture prompt tokens."""

from __future__ import annotations

_TEXTURES = {
    "matte": "matte surface, soft diffuse response",
    "glossy": "glossy specular highlights, reflective sheen",
    "rough": "rough tactile texture, micro-detail",
    "metallic": "metallic anisotropy, sharp speculars",
    "fabric": "woven fabric texture, soft folds",
}


def texture_tokens(kind: str = "matte") -> str:
    return _TEXTURES.get(str(kind).strip().lower(), str(kind))
