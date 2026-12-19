"""Genesis wave 867: vivid_light, hard_ws, safe_median, contains_bbox, arrow, braycurtis."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_median_frames import safe_median_frames
from utils.agentic.score_braycurtis import score_braycurtis
from utils.audio.waveshape_hard import waveshape_hard
from utils.generation.blend_rgb_vivid_light import blend_rgb_vivid_light
from utils.prompt.arrow_join import arrow_join
from utils.world.contains_bbox2 import contains_bbox2


def test_wave867():
    a = Image.new("RGB", (1, 1), (128, 128, 128))
    b = Image.new("RGB", (1, 1), (200, 200, 200))
    assert blend_rgb_vivid_light(a, b).mode == "RGB"
    h = waveshape_hard(np.array([2.0, -2.0], dtype=np.float32), ceiling=1.0)
    assert h.tolist() == [1.0, -1.0]
    assert abs(safe_median_frames([1.0, math.nan, 3.0]) - 2.0) < 1e-12
    assert contains_bbox2((0, 0, 10, 10), (1, 1, 2, 2))
    assert not contains_bbox2((0, 0, 1, 1), (0, 0, 2, 2))
    assert arrow_join(["a", "b"]) == "a -> b"
    assert abs(score_braycurtis([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-12
