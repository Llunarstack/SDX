"""Genesis wave 25: chroma key, beat sheet, histogram (sanity)."""

from __future__ import annotations

from PIL import Image
from utils.generation.chroma_key import apply_matte, chroma_matte
from utils.world.beat_sheet import beats_to_intent, beats_to_shot_list, default_three_act


def test_chroma_and_beats():
    img = Image.new("RGB", (40, 40), (0, 177, 64))
    img.paste((200, 100, 80), (10, 10, 30, 30))
    matte = chroma_matte(img)
    assert matte.getpixel((0, 0)) < 40
    assert matte.getpixel((20, 20)) > 200
    out = apply_matte(img, matte, background=(0, 0, 0))
    assert out.size == img.size

    sheet = default_three_act("Neon", "a runner escapes the city")
    sl = beats_to_shot_list(sheet)
    assert len(sl.shots) == 3
    payload = beats_to_intent(sheet)
    assert "intent" in payload
