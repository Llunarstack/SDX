"""Genesis wave 851: blend_diff, am_mod, product, intersect_bbox, slash, score_l1."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.product_frames import product_frames
from utils.agentic.score_l1 import score_l1
from utils.audio.am_modulate import am_modulate
from utils.generation.blend_rgb_diff import blend_rgb_diff
from utils.prompt.slash_join import slash_join
from utils.world.intersect_bbox2 import intersect_bbox2


def test_wave851():
    a = Image.new("RGB", (1, 1), (100, 50, 0))
    b = Image.new("RGB", (1, 1), (40, 50, 10))
    assert blend_rgb_diff(a, b).getpixel((0, 0)) == (60, 0, 10)
    am = am_modulate(np.ones(3, dtype=np.float32), np.array([0.0, 0.5, 1.0], dtype=np.float32), depth=1.0)
    assert abs(float(am[0])) < 1e-6 and abs(float(am[2]) - 1.0) < 1e-6
    assert abs(product_frames([2.0, 3.0, 4.0]) - 24.0) < 1e-12
    assert intersect_bbox2((0, 0, 2, 2), (1, 1, 3, 3)) == (1.0, 1.0, 2.0, 2.0)
    assert intersect_bbox2((0, 0, 1, 1), (2, 2, 3, 3)) is None
    assert slash_join(["a", "b"]) == "a/b"
    assert abs(score_l1([1.0, 2.0], [1.0, 5.0]) - 3.0) < 1e-12
