"""Genesis wave 870: difference, atan, safe_min, normalize_bbox, comma_space, minkowski."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_min_frames import safe_min_frames
from utils.agentic.score_minkowski import score_minkowski
from utils.audio.waveshape_atan import waveshape_atan
from utils.generation.blend_rgb_difference import blend_rgb_difference
from utils.prompt.comma_space_join import comma_space_join
from utils.world.normalize_bbox2 import normalize_bbox2


def test_wave870():
    a = Image.new("RGB", (1, 1), (100, 50, 0))
    b = Image.new("RGB", (1, 1), (40, 50, 10))
    assert blend_rgb_difference(a, b).getpixel((0, 0)) == (60, 0, 10)
    w = waveshape_atan(np.array([0.0], dtype=np.float32))
    assert abs(float(w[0])) < 1e-6
    assert abs(safe_min_frames([3.0, math.nan, 1.0]) - 1.0) < 1e-12
    assert normalize_bbox2(5, 4, 1, 0) == (1.0, 0.0, 5.0, 4.0)
    assert comma_space_join(["a", "b"]) == "a, b"
    assert abs(score_minkowski([0.0, 0.0], [3.0, 4.0], p=2) - 5.0) < 1e-12
