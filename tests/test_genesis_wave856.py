"""Genesis wave 856: subtract, delay, clip_count, aspect, ampersand, manhattan."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.clip_count_frames import clip_count_frames
from utils.agentic.score_manhattan import score_manhattan
from utils.audio.delay_simple import delay_simple
from utils.generation.blend_rgb_subtract import blend_rgb_subtract
from utils.prompt.ampersand_join import ampersand_join
from utils.world.aspect_bbox2 import aspect_bbox2


def test_wave856():
    a = Image.new("RGB", (1, 1), (200, 0, 0))
    b = Image.new("RGB", (1, 1), (50, 0, 0))
    assert blend_rgb_subtract(a, b).getpixel((0, 0)) == (150, 0, 0)
    d = delay_simple(np.ones(8, dtype=np.float32), delay_samples=2, mix=1.0)
    assert d.shape == (8,) and float(d[0]) == 0.0
    assert clip_count_frames([-1.0, 0.5, 2.0], 0.0, 1.0) == 2
    assert abs(aspect_bbox2(0, 0, 8, 4) - 2.0) < 1e-12
    assert ampersand_join(["a", "b"]) == "a&b"
    assert abs(score_manhattan([0.0, 0.0], [3.0, 4.0]) - 7.0) < 1e-12
