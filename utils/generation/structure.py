"""Structure: stronger local contrast (clarity sibling with higher radius weight)."""

from __future__ import annotations

from PIL import Image

from utils.generation.clarity import clarity


def structure(image: Image.Image, *, amount: float = 0.75) -> Image.Image:
    return clarity(image, amount=amount, radius=12.0)
