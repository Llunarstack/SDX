"""Genesis wave 846: threshold, half rectify, iqr, area_bbox, alnum, clip_sum."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.iqr_frames import iqr_frames
from utils.agentic.score_clip_sum import score_clip_sum
from utils.audio.rectify_half import rectify_half
from utils.generation.threshold_rgb import threshold_rgb
from utils.prompt.only_alnum_tokens import only_alnum_tokens
from utils.world.area_bbox2 import area_bbox2


def test_wave846():
    img = Image.new("RGB", (1, 1), (200, 50, 50))
    assert threshold_rgb(img, 128).getpixel((0, 0)) == (255, 0, 0)
    h = rectify_half(np.array([1.0, -2.0], dtype=np.float32))
    assert h.tolist() == [1.0, 0.0]
    assert iqr_frames([1.0, 2.0, 3.0, 4.0, 5.0]) > 0.0
    assert abs(area_bbox2(0, 0, 3, 4) - 12.0) < 1e-12
    assert only_alnum_tokens(["v2", "shot!", "ok"]) == ["v2", "ok"]
    assert abs(score_clip_sum([-1.0, 0.5, 2.0], 0.0, 1.0) - 1.5) < 1e-12
