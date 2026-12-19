"""Genesis wave 77: sprite sheet."""

from __future__ import annotations

from PIL import Image
from utils.generation.sprite_sheet import pack_sprites


def test_sprites():
    frames = [Image.new("RGB", (10, 10), (i * 50, 0, 0)) for i in range(4)]
    sheet = pack_sprites(frames, cols=2, pad=1)
    assert sheet.size[0] >= 21
