"""Genesis wave 852: screen, tremolo, geom_mean, contains_point, pipe, score_l2."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.geometric_mean_frames import geometric_mean_frames
from utils.agentic.score_l2 import score_l2
from utils.audio.tremolo import tremolo
from utils.generation.blend_rgb_screen import blend_rgb_screen
from utils.prompt.pipe_join import pipe_join
from utils.world.contains_point_bbox2 import contains_point_bbox2


def test_wave852():
    a = Image.new("RGB", (1, 1), (0, 0, 0))
    b = Image.new("RGB", (1, 1), (255, 0, 0))
    assert blend_rgb_screen(a, b).getpixel((0, 0))[0] == 255
    t = tremolo(np.ones(8, dtype=np.float32), rate=1.0, depth=0.5, sr=8.0)
    assert t.shape == (8,)
    assert abs(geometric_mean_frames([1.0, 4.0]) - 2.0) < 1e-12
    assert contains_point_bbox2(0, 0, 10, 10, 5, 5)
    assert not contains_point_bbox2(0, 0, 10, 10, 11, 5)
    assert pipe_join(["a", "b"]) == "a|b"
    assert abs(score_l2([0.0, 0.0], [3.0, 4.0]) - 5.0) < 1e-12
