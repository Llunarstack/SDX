"""Genesis wave 27: vignette, bleed, camera rig."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.bleed import ink_bleed
from utils.generation.vignette import apply_vignette
from utils.prompt.camera_rig import rig_from_shot_size, save_rig


def test_vignette_bleed_rig(tmp_path: Path):
    img = Image.new("RGB", (48, 48), (180, 180, 180))
    v = apply_vignette(img, strength=0.6)
    assert v.getpixel((2, 2))[0] < v.getpixel((24, 24))[0]
    b = ink_bleed(img, radius=1.0, mix=0.4)
    assert b.size == img.size
    rig = rig_from_shot_size("CU")
    assert rig.focal_mm > 50
    assert rig.fov_deg() > 0
    save_rig(rig, tmp_path / "rig.json")
