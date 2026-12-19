"""Genesis wave 15: stem router, palette lock."""

from __future__ import annotations

from PIL import Image
from utils.audio.stem_router import route_stems, validate_plan
from utils.generation.palette_lock import apply_palette, extract_palette


def test_stem_router():
    plan = route_stems(
        has_dialogue=True,
        has_music=True,
        ambience_tag="rain",
        foley_events=["footstep"],
        sfx_events=["thunder"],
    )
    assert len(plan.assignments) == 5
    assert not validate_plan(plan)


def test_palette_lock():
    img = Image.new("RGB", (32, 32), (200, 50, 50))
    img.paste((50, 50, 200), (0, 0, 16, 16))
    pal = extract_palette(img, n=4)
    assert 1 <= len(pal.colors) <= 4
    assert all(len(h) == 7 for h in pal.to_hex())
    out = apply_palette(img, pal)
    assert out.size == img.size
