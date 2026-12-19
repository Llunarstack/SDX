"""Genesis wave 838: diff_gb, sine, center, angle2, max_len, argmin."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.center_frames import center_frames
from utils.agentic.score_argmin import score_argmin
from utils.audio.sine_tone import sine_tone
from utils.generation.channel_diff_gb import channel_diff_gb
from utils.prompt.max_token_len import max_token_len
from utils.world.angle2 import angle2


def test_wave838():
    assert channel_diff_gb(Image.new("RGB", (1, 1), (0, 80, 20))).getpixel((0, 0)) == 60
    tone = sine_tone(8, freq=0.0, amp=0.5)
    assert tone.shape == (8,) and abs(float(tone.mean())) < 1e-6
    centered = center_frames([1.0, 2.0, 3.0])
    assert abs(sum(centered)) < 1e-12
    assert abs(angle2(1, 0, 0, 1) - math.pi / 2) < 1e-12
    assert max_token_len(["a", "abcd"]) == 4
    assert score_argmin([5.0, 1.0, 3.0]) == 1
    _ = np  # silence unused if any
