"""Genesis wave 871: negation, cubic_soft, safe_max, empty_bbox, semicolon_space, cheby_norm."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_max_frames import safe_max_frames
from utils.agentic.score_chebyshev_norm import score_chebyshev_norm
from utils.audio.waveshape_cubic_soft import waveshape_cubic_soft
from utils.generation.blend_rgb_negation import blend_rgb_negation
from utils.prompt.semicolon_space_join import semicolon_space_join
from utils.world.empty_bbox2 import empty_bbox2


def test_wave871():
    a = Image.new("RGB", (1, 1), (255, 0, 0))
    b = Image.new("RGB", (1, 1), (0, 0, 0))
    assert blend_rgb_negation(a, b).mode == "RGB"
    w = waveshape_cubic_soft(np.array([0.0], dtype=np.float32))
    assert abs(float(w[0])) < 1e-6
    assert abs(safe_max_frames([1.0, math.nan, 3.0]) - 3.0) < 1e-12
    assert empty_bbox2(0, 0, 0, 1)
    assert not empty_bbox2(0, 0, 1, 1)
    assert semicolon_space_join(["a", "b"]) == "a; b"
    assert abs(score_chebyshev_norm([1.0, -5.0, 2.0]) - 5.0) < 1e-12
