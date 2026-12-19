"""Genesis wave 848: blend_mean, downsample_hold, std, expand_bbox, kebab, zscore."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.std_frames import std_frames
from utils.agentic.score_zscore import score_zscore
from utils.audio.downsample_hold import downsample_hold
from utils.generation.blend_rgb_mean import blend_rgb_mean
from utils.prompt.kebab_join import kebab_join
from utils.world.expand_bbox2 import expand_bbox2


def test_wave848():
    a = Image.new("RGB", (1, 1), (0, 0, 0))
    b = Image.new("RGB", (1, 1), (100, 100, 100))
    assert blend_rgb_mean(a, b).getpixel((0, 0)) == (50, 50, 50)
    held = downsample_hold(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), factor=2)
    assert held.tolist() == [1.0, 1.0, 3.0, 3.0]
    assert abs(std_frames([1.0, 1.0, 1.0])) < 1e-12
    assert expand_bbox2(0, 0, 10, 10, 1) == (-1.0, -1.0, 11.0, 11.0)
    assert kebab_join(["soft", "light"]) == "soft-light"
    z = score_zscore([1.0, 2.0, 3.0])
    assert abs(sum(z)) < 1e-9
