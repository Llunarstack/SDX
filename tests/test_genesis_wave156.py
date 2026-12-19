"""Genesis wave 156: contact sheet captions."""

from __future__ import annotations

from PIL import Image
from utils.generation.contact_sheet_meta import annotate_tiles


def test_annotate_tiles():
    # 2x1 fake sheet: two 10x10 tiles with gap 0
    sheet = Image.new("RGB", (20, 10), (30, 30, 30))
    sheet.paste((255, 0, 0), (0, 0, 10, 10))
    sheet.paste((0, 255, 0), (10, 0, 20, 10))
    out = annotate_tiles(sheet, ["a", "b"], cols=2, tile_w=10, tile_h=10, caption_h=12)
    assert out.size[0] == 20
    assert out.size[1] >= 22
