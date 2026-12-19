"""Named look presets composing existing CPU filters."""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image

from utils.generation.bloom import bloom
from utils.generation.cross_process import cross_process
from utils.generation.crt_scanlines import crt_scanlines
from utils.generation.desaturate import desaturate
from utils.generation.duotone import duotone
from utils.generation.grain import add_grain
from utils.generation.grain_overlay import grain_overlay
from utils.generation.halation import halation
from utils.generation.light_leak import light_leak
from utils.generation.neon_glow import neon_glow
from utils.generation.night_vision import night_vision
from utils.generation.sepia import sepia
from utils.generation.thermal import thermal
from utils.generation.vignette import apply_vignette
from utils.generation.watercolor import watercolor

LookFn = Callable[[Image.Image], Image.Image]

LOOKS: dict[str, LookFn] = {
    "cinema": lambda im: apply_vignette(add_grain(halation(im, amount=0.25), amount=0.05), strength=0.35),
    "cross": lambda im: cross_process(im, amount=0.4),
    "duo": lambda im: duotone(im),
    "neon": lambda im: neon_glow(im),
    "leak": lambda im: light_leak(im),
    "crt": lambda im: crt_scanlines(apply_vignette(im, strength=0.2), strength=0.3),
    "sepia": lambda im: sepia(im),
    "thermal": lambda im: thermal(im),
    "nvg": lambda im: night_vision(im),
    "bloom": lambda im: bloom(im),
    "watercolor": lambda im: watercolor(im),
    "grainy": lambda im: grain_overlay(im, sigma=14, seed=0, mix=0.4),
    "mono": lambda im: desaturate(im, amount=1.0),
}


def apply_look(image: Image.Image, name: str) -> Image.Image:
    key = name.strip().lower()
    if key not in LOOKS:
        raise KeyError(f"unknown look {name!r}; choose from {sorted(LOOKS)}")
    return LOOKS[key](image)


def list_looks() -> list[str]:
    return sorted(LOOKS)
