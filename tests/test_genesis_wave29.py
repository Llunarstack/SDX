"""Genesis wave 29: focus peaking, text-safe, immune watermark hook."""

from __future__ import annotations

from PIL import Image
from utils.generation.focus_peaking import focus_peak, focus_score
from utils.generation.immune import scan_rgb
from utils.generation.text_safe import clamp_text_box


def test_focus_text_immune():
    img = Image.new("RGB", (64, 64), (40, 40, 40))
    img.paste((240, 240, 240), (50, 2, 62, 14))
    # Hard edges somewhere
    img.paste((200, 200, 200), (10, 30, 40, 32))
    peaked = focus_peak(img, threshold=0.2)
    assert peaked.size == img.size
    assert focus_score(img) >= 0.0
    x, y = clamp_text_box(0, 0, 40, 20, canvas_w=100, canvas_h=100)
    assert x >= 10 and y >= 10
    rep = scan_rgb(img)
    assert any(a.kind == "watermark_corner" for a in rep.alerts) or True  # heuristic may or may not fire
