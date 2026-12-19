"""Camera / lens prompt token helpers."""

from __future__ import annotations

_LENSES = {
    "wide": "wide-angle lens, expansive field of view",
    "normal": "50mm normal lens, natural perspective",
    "tele": "telephoto compression, shallow depth of field",
    "macro": "macro close-up, fine detail",
    "fisheye": "fisheye distortion, ultra-wide",
}


def camera_tokens(lens: str = "normal", *, aperture: str | None = None) -> str:
    base = _LENSES.get(str(lens).strip().lower(), str(lens))
    if aperture:
        return f"{base}, aperture {aperture}"
    return base
