"""Genesis wave 854: overlay, chorus, rms_num, scale_bbox, colon, cosine."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.rms_frames_num import rms_frames_num
from utils.agentic.score_cosine import score_cosine
from utils.audio.chorus_simple import chorus_simple
from utils.generation.blend_rgb_overlay import blend_rgb_overlay
from utils.prompt.colon_join import colon_join
from utils.world.scale_bbox2 import scale_bbox2


def test_wave854():
    a = Image.new("RGB", (1, 1), (128, 128, 128))
    b = Image.new("RGB", (1, 1), (255, 255, 255))
    out = blend_rgb_overlay(a, b)
    assert out.mode == "RGB"
    ch = chorus_simple(np.linspace(0, 1, 16, dtype=np.float32), mix=0.5, sr=16.0)
    assert ch.shape == (16,)
    assert abs(rms_frames_num([3.0, 4.0]) - 3.5355339059327378) < 1e-9
    assert scale_bbox2(0, 0, 10, 10, 0.5) == (2.5, 2.5, 7.5, 7.5)
    assert colon_join(["a", "b"]) == "a:b"
    assert abs(score_cosine([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-12
