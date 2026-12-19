"""Overlay film grain from a seeded noise field."""

from __future__ import annotations

from PIL import Image

from utils.generation.gaussian_noise import add_gaussian_noise
from utils.generation.overlay_blend import overlay_blend


def grain_overlay(img: Image.Image, *, sigma: float = 12.0, seed: int = 0, mix: float = 0.35) -> Image.Image:
    noise = add_gaussian_noise(Image.new("RGB", img.size, (128, 128, 128)), sigma=sigma, seed=seed)
    blended = overlay_blend(img.convert("RGB"), noise)
    return Image.blend(img.convert("RGB"), blended, float(min(1.0, max(0.0, mix))))
