"""Genesis wave 859: average, limiter, finite_count, width, question, hamming."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.finite_count_frames import finite_count_frames
from utils.agentic.score_hamming import score_hamming
from utils.audio.limiter_simple import limiter_simple
from utils.generation.blend_rgb_average import blend_rgb_average
from utils.prompt.question_join import question_join
from utils.world.width_bbox2 import width_bbox2


def test_wave859():
    a = Image.new("RGB", (1, 1), (0, 0, 0))
    b = Image.new("RGB", (1, 1), (100, 100, 100))
    assert blend_rgb_average(a, b).getpixel((0, 0)) == (50, 50, 50)
    lim = limiter_simple(np.array([2.0, -3.0], dtype=np.float32), ceiling=1.0)
    assert lim.tolist() == [1.0, -1.0]
    assert finite_count_frames([1.0, math.nan, 2.0]) == 2
    assert abs(width_bbox2(0, 0, 10, 4) - 10.0) < 1e-12
    assert question_join(["who", "what"]) == "who?what"
    assert score_hamming([0.1, 0.9], [0.8, 0.9], thresh=0.5) == 1
