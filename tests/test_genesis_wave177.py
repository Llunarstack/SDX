"""Genesis wave 177: scene cut detect."""

from __future__ import annotations

from PIL import Image
from pipelines.video.scene_cut import detect_cuts


def test_detect_cuts():
    a = Image.new("RGB", (16, 16), (0, 0, 0))
    b = Image.new("RGB", (16, 16), (1, 1, 1))
    c = Image.new("RGB", (16, 16), (255, 255, 255))
    cuts = detect_cuts([a, b, c], thresh=20.0)
    assert cuts and cuts[0].index == 2
