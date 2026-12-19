"""Genesis wave 860: exclusion, expander, safe_mean, height, bang, jaccard."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.height_safe_mean import height_safe_mean
from utils.agentic.score_jaccard import score_jaccard
from utils.audio.expander_simple import expander_simple
from utils.generation.blend_rgb_exclusion import blend_rgb_exclusion
from utils.prompt.bang_join import bang_join
from utils.world.height_bbox2 import height_bbox2


def test_wave860():
    a = Image.new("RGB", (1, 1), (255, 0, 0))
    b = Image.new("RGB", (1, 1), (0, 0, 0))
    assert blend_rgb_exclusion(a, b).getpixel((0, 0))[0] == 255
    ex = expander_simple(np.array([0.1, 0.8], dtype=np.float32), threshold=0.2, ratio=2.0)
    assert float(ex[0]) < 0.1 and abs(float(ex[1]) - 0.8) < 1e-6
    assert abs(height_safe_mean([1.0, math.nan, 3.0]) - 2.0) < 1e-12
    assert abs(height_bbox2(0, 0, 10, 4) - 4.0) < 1e-12
    assert bang_join(["wow", "yes"]) == "wow!yes"
    assert abs(score_jaccard([0.9, 0.1], [0.8, 0.0], thresh=0.5) - 1.0) < 1e-12
