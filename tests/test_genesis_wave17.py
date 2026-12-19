"""Genesis wave 17: lighting DNA, mask ops."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.mask_ops import mask_expand, mask_feather, mask_intersect, mask_invert, mask_union
from utils.prompt.lighting_dna import extract_lighting_dna, save_lighting_dna


def test_lighting_and_masks(tmp_path: Path):
    img = Image.new("RGB", (64, 64), (40, 40, 50))
    img.paste((220, 200, 160), (0, 0, 32, 32))
    dna = extract_lighting_dna(img)
    assert 0 <= dna.key_azimuth_deg < 360
    save_lighting_dna(dna, tmp_path / "l.sdxlight")

    a = Image.new("L", (32, 32), 0)
    a.paste(255, (0, 0, 20, 20))
    b = Image.new("L", (32, 32), 0)
    b.paste(255, (12, 12, 32, 32))
    u = mask_union(a, b)
    i = mask_intersect(a, b)
    assert u.getpixel((5, 5)) == 255
    assert i.getpixel((15, 15)) == 255
    assert mask_invert(a).getpixel((30, 30)) == 255
    assert mask_expand(a, 1).size == a.size
    assert mask_feather(a, 1.5).mode == "L"
