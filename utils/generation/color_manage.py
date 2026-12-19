"""Color management helpers v0: working-space convert + soft proof tags.

Uses Pillow's built-in transforms when ICC profiles are available; otherwise
applies a documented sRGB↔linear approximation. Not a full CMS product.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageCms


@dataclass
class ColorState:
    working_space: str  # srgb | linear-srgb
    profile_name: str | None = None
    soft_proof: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "working_space": self.working_space,
            "profile_name": self.profile_name,
            "soft_proof": self.soft_proof,
        }


def srgb_to_linear(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    return Image.fromarray((np.clip(linear, 0, 1) * 255).astype(np.uint8), mode="RGB")


def linear_to_srgb(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    srgb = np.where(arr <= 0.0031308, arr * 12.92, 1.055 * np.power(arr, 1 / 2.4) - 0.055)
    return Image.fromarray((np.clip(srgb, 0, 1) * 255).astype(np.uint8), mode="RGB")


def ensure_srgb(image: Image.Image) -> tuple[Image.Image, ColorState]:
    """Convert to sRGB when an embedded profile exists; else tag as srgb."""
    icc = image.info.get("icc_profile")
    if not icc:
        return image.convert("RGB"), ColorState(working_space="srgb")
    try:
        src = ImageCms.ImageCmsProfile(BytesIO(icc))
        dst = ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(image.convert("RGB"), src, dst, outputMode="RGB")
        name = ImageCms.getProfileName(src).strip() if hasattr(ImageCms, "getProfileName") else "embedded"
        return converted, ColorState(working_space="srgb", profile_name=name)
    except Exception:  # noqa: BLE001 — ICC can be malformed
        return image.convert("RGB"), ColorState(working_space="srgb", profile_name="unreadable")


def exposure_ev(image: Image.Image, ev: float) -> Image.Image:
    """Simple EV multiply in approximate linear space."""
    lin = np.asarray(srgb_to_linear(image), dtype=np.float32) / 255.0
    lin = np.clip(lin * (2.0**ev), 0.0, 1.0)
    return linear_to_srgb(Image.fromarray((lin * 255).astype(np.uint8), mode="RGB"))
