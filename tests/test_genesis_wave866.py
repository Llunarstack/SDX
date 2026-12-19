"""Genesis wave 866: linear_burn, sigmoid_ws, safe_rms, ciou, slash_space, cosine_dist."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_rms_frames import safe_rms_frames
from utils.agentic.score_cosine_distance import score_cosine_distance
from utils.audio.waveshape_sigmoid import waveshape_sigmoid
from utils.generation.blend_rgb_linear_burn import blend_rgb_linear_burn
from utils.prompt.slash_space_join import slash_space_join
from utils.world.ciou_bbox2 import ciou_bbox2


def test_wave866():
    a = Image.new("RGB", (1, 1), (255, 0, 0))
    b = Image.new("RGB", (1, 1), (255, 0, 0))
    assert blend_rgb_linear_burn(a, b).getpixel((0, 0))[0] == 255
    s = waveshape_sigmoid(np.array([0.0], dtype=np.float32))
    assert abs(float(s[0])) < 1e-6
    assert abs(safe_rms_frames([3.0, math.nan, 4.0]) - 3.5355339059327378) < 1e-9
    assert abs(ciou_bbox2((0, 0, 1, 1), (0, 0, 1, 1)) - 1.0) < 1e-12
    assert slash_space_join(["a", "b"]) == "a / b"
    assert abs(score_cosine_distance([1.0, 0.0], [1.0, 0.0])) < 1e-12
