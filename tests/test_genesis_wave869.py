"""Genesis wave 869: hard_mix, asinh, safe_iqr, area_union, ellipsis, corr_dist."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_iqr_frames import safe_iqr_frames
from utils.agentic.score_correlation_distance import score_correlation_distance
from utils.audio.waveshape_asinh import waveshape_asinh
from utils.generation.blend_rgb_hard_mix import blend_rgb_hard_mix
from utils.prompt.ellipsis_join import ellipsis_join
from utils.world.area_union_bbox2 import area_union_bbox2


def test_wave869():
    a = Image.new("RGB", (1, 1), (200, 200, 200))
    b = Image.new("RGB", (1, 1), (200, 200, 200))
    assert blend_rgb_hard_mix(a, b).mode == "RGB"
    w = waveshape_asinh(np.array([0.0], dtype=np.float32))
    assert abs(float(w[0])) < 1e-6
    assert safe_iqr_frames([1.0, math.nan, 2.0, 3.0, 4.0, 5.0]) > 0.0
    assert abs(area_union_bbox2((0, 0, 2, 2), (1, 1, 3, 3)) - 7.0) < 1e-12
    assert ellipsis_join(["a", "b"]) == "a...b"
    assert abs(score_correlation_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])) < 1e-12
