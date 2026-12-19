"""Genesis wave 853: multiply, vibrato, harm_mean, clamp_point, semicolon, linf."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.harmonic_mean_frames import harmonic_mean_frames
from utils.agentic.score_linf import score_linf
from utils.audio.vibrato import vibrato
from utils.generation.blend_rgb_multiply import blend_rgb_multiply
from utils.prompt.semicolon_join import semicolon_join
from utils.world.clamp_point_bbox2 import clamp_point_bbox2


def test_wave853():
    a = Image.new("RGB", (1, 1), (255, 255, 255))
    b = Image.new("RGB", (1, 1), (128, 0, 0))
    assert blend_rgb_multiply(a, b).getpixel((0, 0))[0] == 128
    v = vibrato(np.linspace(0, 1, 32, dtype=np.float32), rate=2.0, depth=0.001, sr=32.0)
    assert v.shape == (32,)
    assert abs(harmonic_mean_frames([1.0, 1.0]) - 1.0) < 1e-12
    assert clamp_point_bbox2(0, 0, 10, 10, -1, 15) == (0.0, 10.0)
    assert semicolon_join(["a", "b"]) == "a;b"
    assert abs(score_linf([0.0, 0.0], [1.0, 5.0]) - 5.0) < 1e-12
