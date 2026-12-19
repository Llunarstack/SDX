"""Genesis wave 830: luma_to_unit, gain_db, sign, huber, overlap, score_mad."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.sign_frames import sign_frames
from utils.agentic.score_mad import score_mad
from utils.audio.apply_gain_db import apply_gain_db
from utils.generation.luma_to_unit import luma_to_unit
from utils.prompt.tokens_overlap import tokens_overlap
from utils.world.huber import huber


def test_wave830():
    img = Image.new("RGB", (2, 2), (255, 255, 255))
    unit = luma_to_unit(img)
    assert abs(float(unit.mean()) - 1.0) < 1e-6
    g = apply_gain_db(np.array([1.0], dtype=np.float32), db=-6.0)
    assert 0.4 < float(g[0]) < 0.6
    assert sign_frames([-2.0, 0.0, 3.0]) == [-1.0, 0.0, 1.0]
    assert abs(huber(0.5, delta=1.0) - 0.125) < 1e-12
    assert tokens_overlap(["a", "b"], ["b", "c"]) == {"b"}
    assert abs(score_mad([1.0, 2.0, 3.0]) - 1.0) < 1e-12
