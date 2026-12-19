"""Genesis wave 861: hard_light, noise_gate, safe_std, perimeter, tilde, dice."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_std_frames import safe_std_frames
from utils.agentic.score_dice import score_dice
from utils.audio.noise_gate_simple import noise_gate_simple
from utils.generation.blend_rgb_hard_light import blend_rgb_hard_light
from utils.prompt.tilde_join import tilde_join
from utils.world.perimeter_bbox2 import perimeter_bbox2


def test_wave861():
    a = Image.new("RGB", (1, 1), (128, 128, 128))
    b = Image.new("RGB", (1, 1), (255, 255, 255))
    assert blend_rgb_hard_light(a, b).mode == "RGB"
    gated = noise_gate_simple(np.array([0.001, 0.5, 0.001], dtype=np.float32), threshold=0.01)
    assert float(gated[0]) == 0.0 and abs(float(gated[1]) - 0.5) < 1e-6
    assert abs(safe_std_frames([1.0, math.nan, 1.0])) < 1e-12
    assert abs(perimeter_bbox2(0, 0, 3, 4) - 14.0) < 1e-12
    assert tilde_join(["a", "b"]) == "a~b"
    assert abs(score_dice([0.9, 0.1], [0.8, 0.0], thresh=0.5) - 1.0) < 1e-12
