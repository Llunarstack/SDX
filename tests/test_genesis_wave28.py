"""Genesis wave 28: watermark scan, safe area."""

from __future__ import annotations

from PIL import Image
from utils.generation.safe_area import broadcast_safe, draw_safe_area, point_in_title_safe
from utils.generation.watermark_detect import scan_corners


def test_watermark_and_safe():
    img = Image.new("RGB", (64, 64), (30, 30, 30))
    img.paste((240, 240, 240), (50, 2, 62, 14))
    hints = scan_corners(img)
    assert any(h.corner == "tr" for h in hints)
    area = broadcast_safe()
    assert point_in_title_safe(0.5, 0.5, area)
    assert not point_in_title_safe(0.01, 0.01, area)
    framed = draw_safe_area(img, area)
    assert framed.size == img.size
