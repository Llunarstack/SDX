"""Genesis wave 864: color_burn, fold, safe_product, giou, star, spearman."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_product_frames import safe_product_frames
from utils.agentic.score_spearman import score_spearman
from utils.audio.waveshape_fold import waveshape_fold
from utils.generation.blend_rgb_color_burn import blend_rgb_color_burn
from utils.prompt.star_join import star_join
from utils.world.giou_bbox2 import giou_bbox2


def test_wave864():
    a = Image.new("RGB", (1, 1), (200, 0, 0))
    b = Image.new("RGB", (1, 1), (200, 0, 0))
    assert blend_rgb_color_burn(a, b).mode == "RGB"
    folded = waveshape_fold(np.array([1.5, -1.5], dtype=np.float32))
    assert abs(float(folded[0]) - 0.5) < 1e-6 and abs(float(folded[1]) + 0.5) < 1e-6
    assert abs(safe_product_frames([2.0, math.nan, 3.0]) - 6.0) < 1e-12
    assert giou_bbox2((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert star_join(["a", "b"]) == "a*b"
    assert abs(score_spearman([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
