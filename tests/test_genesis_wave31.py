"""Genesis wave 31: LUT, letterbox, world diff."""

from __future__ import annotations

from PIL import Image
from utils.generation.border_pad import border_pad
from utils.generation.letterbox import letterbox
from utils.generation.lut_apply import apply_lut_rgb, make_contrast_lut, make_warm_lut
from utils.world.scene_graph import from_labels
from utils.world.world_diff import diff_graphs


def test_lut_border_diff():
    img = Image.new("RGB", (40, 30), (100, 100, 100))
    contrast = apply_lut_rgb(img, make_contrast_lut(0.3))
    warm = apply_lut_rgb(img, make_warm_lut(0.2))
    assert contrast.size == img.size and warm.size == img.size
    boxed = letterbox(img, width=80, height=80)
    assert boxed.size == (80, 80)
    matte = border_pad(img, pad=(0, 10, 0, 10))
    assert matte.size == (40, 50)
    a = from_labels(["cat"])
    b = from_labels(["cat", "mat"], relations=[("n0", "on", "n1")])
    d = diff_graphs(a, b)
    assert "n1" in d.added_nodes
    assert d.added_edges
