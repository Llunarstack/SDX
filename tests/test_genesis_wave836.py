"""Genesis wave 836: mean_image, fade_out, neg, cross2, longest/shortest, bottomk, diff_rg, constant, minmax, length2."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.min_max_frames import min_max_frames
from pipelines.video.neg_frames import neg_frames
from utils.agentic.score_bottomk import score_bottomk
from utils.audio.constant_signal import constant_signal
from utils.audio.fade_out_mono import fade_out_mono
from utils.generation.channel_diff_rg import channel_diff_rg
from utils.generation.channel_mean_image import channel_mean_image
from utils.prompt.longest_token import longest_token
from utils.prompt.shortest_token import shortest_token
from utils.world.cross2 import cross2
from utils.world.length2 import length2


def test_wave836():
    img = Image.new("RGB", (1, 1), (0, 100, 200))
    assert channel_mean_image(img).getpixel((0, 0)) == 100
    faded = fade_out_mono(np.ones(4, dtype=np.float32), fade=2)
    assert abs(float(faded[0]) - 1.0) < 1e-6 and float(faded[-1]) == 0.0
    assert neg_frames([1.0, -2.0]) == [-1.0, 2.0]
    assert abs(cross2(1, 0, 0, 1) - 1.0) < 1e-12
    assert longest_token(["a", "bbbb", "cc"]) == "bbbb"
    assert shortest_token(["a", "bbbb", "cc"]) == "a"
    assert score_bottomk([5.0, 1.0, 3.0], 2) == [1.0, 3.0]
    assert channel_diff_rg(Image.new("RGB", (1, 1), (10, 40, 0))).getpixel((0, 0)) == 30
    c = constant_signal(3, value=0.5)
    assert c.tolist() == [0.5, 0.5, 0.5]
    assert min_max_frames([3.0, -1.0, 2.0]) == (-1.0, 3.0)
    assert abs(length2(3, 4) - 5.0) < 1e-12
