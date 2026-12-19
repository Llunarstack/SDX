"""Genesis wave 844: posterize, dc_block, median, midpoint, filter_max_len, score_ratio."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.median_frames import median_frames
from utils.agentic.score_ratio import score_ratio
from utils.audio.dc_block_onepole import dc_block_onepole
from utils.generation.posterize_bits import posterize_bits
from utils.prompt.filter_max_len import filter_max_len
from utils.world.midpoint2 import midpoint2


def test_wave844():
    img = Image.new("RGB", (1, 1), (255, 128, 64))
    post = posterize_bits(img, bits=4)
    assert post.getpixel((0, 0))[0] == 240
    blocked = dc_block_onepole(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), r=0.9)
    assert blocked.shape == (4,)
    assert abs(median_frames([1.0, 3.0, 2.0]) - 2.0) < 1e-12
    assert midpoint2(0, 0, 10, 4) == (5.0, 2.0)
    assert filter_max_len(["a", "bbbb", "cc"], 2) == ["a", "cc"]
    assert score_ratio([2.0, 4.0, 8.0]) == [2.0, 2.0]
