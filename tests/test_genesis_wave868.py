"""Genesis wave 868: pin_light, poly4, safe_mad, area_inter, double_arrow, canberra."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_mad_frames import safe_mad_frames
from utils.agentic.score_canberra import score_canberra
from utils.audio.waveshape_poly4 import waveshape_poly4
from utils.generation.blend_rgb_pin_light import blend_rgb_pin_light
from utils.prompt.double_arrow_join import double_arrow_join
from utils.world.area_intersection_bbox2 import area_intersection_bbox2


def test_wave868():
    a = Image.new("RGB", (1, 1), (128, 128, 128))
    b = Image.new("RGB", (1, 1), (64, 64, 64))
    assert blend_rgb_pin_light(a, b).mode == "RGB"
    p = waveshape_poly4(np.array([0.0, 1.0], dtype=np.float32))
    assert abs(float(p[0])) < 1e-6 and abs(float(p[1]) - (1 - 1 / 3 + 1 / 5)) < 1e-5
    assert abs(safe_mad_frames([1.0, math.nan, 3.0]) - 1.0) < 1e-12
    assert abs(area_intersection_bbox2((0, 0, 2, 2), (1, 1, 3, 3)) - 1.0) < 1e-12
    assert double_arrow_join(["a", "b"]) == "a <=> b"
    assert score_canberra([1.0, 0.0], [0.0, 1.0]) > 0.0
