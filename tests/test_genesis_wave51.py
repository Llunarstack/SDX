"""Genesis wave 51: emboss, oil paint."""

from __future__ import annotations

from PIL import Image
from utils.generation.emboss import emboss
from utils.generation.oil_paint import oil_paint


def test_emboss_oil():
    img = Image.new("RGB", (24, 24), (80, 80, 90))
    img.paste((200, 180, 160), (6, 6, 18, 18))
    assert emboss(img).size == img.size
    assert oil_paint(img, radius=1, levels=4).size == img.size
