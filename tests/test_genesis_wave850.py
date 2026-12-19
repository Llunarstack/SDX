"""Genesis wave 850: blend_min, ring_mod, sum, union_bbox, dot_join, product."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.sum_frames import sum_frames
from utils.agentic.score_product import score_product
from utils.audio.ring_modulate import ring_modulate
from utils.generation.blend_rgb_min import blend_rgb_min
from utils.prompt.dot_join import dot_join
from utils.world.union_bbox2 import union_bbox2


def test_wave850():
    a = Image.new("RGB", (1, 1), (10, 200, 10))
    b = Image.new("RGB", (1, 1), (100, 50, 100))
    assert blend_rgb_min(a, b).getpixel((0, 0)) == (10, 50, 10)
    rm = ring_modulate(np.array([2.0, 3.0], dtype=np.float32), np.array([4.0, 5.0], dtype=np.float32))
    assert rm.tolist() == [8.0, 15.0]
    assert abs(sum_frames([1.0, 2.0, 3.0]) - 6.0) < 1e-12
    assert union_bbox2((0, 0, 1, 1), (2, 2, 3, 4)) == (0.0, 0.0, 3.0, 4.0)
    assert dot_join(["a", "b", "c"]) == "a.b.c"
    assert abs(score_product([2.0, 3.0, 4.0]) - 24.0) < 1e-12
