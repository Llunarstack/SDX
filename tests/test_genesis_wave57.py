"""Genesis wave 57: infrared, neon glow."""

from __future__ import annotations

from PIL import Image
from utils.generation.infrared import infrared_look
from utils.generation.neon_glow import neon_glow


def test_infrared_neon():
    img = Image.new("RGB", (32, 32), (40, 120, 40))
    img.paste((200, 200, 200), (8, 8, 16, 16))
    assert infrared_look(img).size == img.size
    assert neon_glow(img).size == img.size
