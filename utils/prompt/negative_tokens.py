"""Common negative prompt token packs."""

from __future__ import annotations

_PACKS = {
    "quality": "blurry, low quality, jpeg artifacts, noise, watermark",
    "anatomy": "bad anatomy, extra limbs, deformed hands, mutated",
    "text": "text, logo, caption, subtitle, signature",
}


def negative_tokens(pack: str = "quality") -> str:
    return _PACKS.get(str(pack).strip().lower(), str(pack))
