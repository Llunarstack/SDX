"""Genesis wave 855: add blend, flanger, energy, translate_bbox, plus_join, score_dot."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.energy_frames import energy_frames
from utils.agentic.score_dot import score_dot
from utils.audio.flanger_simple import flanger_simple
from utils.generation.blend_rgb_add import blend_rgb_add
from utils.prompt.plus_join import plus_join
from utils.world.translate_bbox2 import translate_bbox2


def test_wave855():
    a = Image.new("RGB", (1, 1), (100, 0, 0))
    b = Image.new("RGB", (1, 1), (50, 0, 0))
    assert blend_rgb_add(a, b).getpixel((0, 0)) == (150, 0, 0)
    fl = flanger_simple(np.linspace(0, 1, 16, dtype=np.float32), sr=16.0)
    assert fl.shape == (16,)
    assert abs(energy_frames([1.0, 2.0]) - 5.0) < 1e-12
    assert translate_bbox2(0, 0, 1, 1, 2, 3) == (2.0, 3.0, 3.0, 4.0)
    assert plus_join(["soft", "warm"]) == "soft+warm"
    assert abs(score_dot([1.0, 2.0], [3.0, 4.0]) - 11.0) < 1e-12
