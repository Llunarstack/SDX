"""Genesis wave 62: mosaic, solarize, prompt variants."""

from __future__ import annotations

from PIL import Image
from utils.generation.mosaic import mosaic
from utils.generation.solarize import solarize
from utils.world.prompt_variants import expand_prompt


def test_mosaic_solarize_variants():
    img = Image.new("RGB", (32, 32), (100, 100, 100))
    img.paste((200, 50, 50), (8, 8, 24, 24))
    assert mosaic(img, block=4).size == img.size
    assert solarize(img).size == img.size
    variants = expand_prompt("a cinematic portrait with soft light, detailed")
    assert variants[0].startswith("a")
    assert len(variants) >= 1
