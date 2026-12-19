"""Genesis wave 54: polar warp, wave distort."""

from __future__ import annotations

from PIL import Image
from utils.generation.polar_coords import to_polar
from utils.generation.wave_distort import wave_distort


def test_polar_wave():
    img = Image.new("RGB", (48, 48), (40, 40, 50))
    img.paste((220, 100, 80), (8, 8, 24, 24))
    assert to_polar(img).size == img.size
    assert wave_distort(img).size == img.size
