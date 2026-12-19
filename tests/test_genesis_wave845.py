"""Genesis wave 845: solarize, rectify, mad, bbox2, alpha tokens, score_ema."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.mad_frames import mad_frames
from utils.agentic.score_ema import score_ema
from utils.audio.rectify_full import rectify_full
from utils.generation.solarize_rgb import solarize_rgb
from utils.prompt.only_alpha_tokens import only_alpha_tokens
from utils.world.bbox2 import bbox2


def test_wave845():
    img = Image.new("RGB", (1, 1), (200, 50, 50))
    assert solarize_rgb(img, threshold=128).getpixel((0, 0))[0] == 55
    r = rectify_full(np.array([1.0, -2.0], dtype=np.float32))
    assert r.tolist() == [1.0, 2.0]
    assert abs(mad_frames([1.0, 2.0, 3.0]) - 1.0) < 1e-12
    assert bbox2(1, 5, 4, 2) == (1.0, 2.0, 4.0, 5.0)
    assert only_alpha_tokens(["hero", "v2", "shot!"]) == ["hero"]
    assert score_ema([0.0, 1.0], alpha=1.0) == [0.0, 1.0]
