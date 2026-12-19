"""Genesis wave 840: set_channel, noise, sort_asc, reflect2, token_chars, sort_asc scores."""

from __future__ import annotations

from PIL import Image
from pipelines.video.sort_asc_frames import sort_asc_frames
from utils.agentic.score_sort_asc import score_sort_asc
from utils.audio.noise_white import noise_white
from utils.generation.set_channel import set_channel
from utils.prompt.score_token_chars import score_token_chars
from utils.world.reflect2 import reflect2


def test_wave840():
    base = Image.new("RGB", (1, 1), (0, 0, 0))
    src = Image.new("L", (1, 1), 200)
    out = set_channel(base, 1, src)
    assert out.getpixel((0, 0)) == (0, 200, 0)
    n = noise_white(16, amp=0.5, seed=0)
    assert n.shape == (16,) and float(np_max_abs(n)) <= 0.5 + 1e-6
    assert sort_asc_frames([3.0, 1.0, 2.0]) == [1.0, 2.0, 3.0]
    rx, ry = reflect2(1, 0, 0, 1)
    assert abs(rx + 1.0) < 1e-12 and abs(ry) < 1e-12
    assert score_token_chars(["ab", "c"]) == 3
    assert score_sort_asc([3.0, 1.0, 2.0]) == [1.0, 2.0, 3.0]


def np_max_abs(arr):
    import numpy as np

    return float(np.max(np.abs(arr)))
