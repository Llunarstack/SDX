"""Genesis wave 847: quantize_rgb, bitcrush, var, center_bbox, titlecase, score_var."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.var_frames import var_frames
from utils.agentic.score_var import score_var
from utils.audio.bitcrush import bitcrush
from utils.generation.quantize_rgb import quantize_rgb
from utils.prompt.titlecase_tokens import titlecase_tokens
from utils.world.center_bbox2 import center_bbox2


def test_wave847():
    img = Image.new("RGB", (1, 1), (255, 0, 0))
    q = quantize_rgb(img, levels=2)
    assert q.getpixel((0, 0))[0] == 255
    crushed = bitcrush(np.array([0.0, 1.0, -1.0], dtype=np.float32), bits=4)
    assert crushed.shape == (3,)
    assert abs(var_frames([1.0, 1.0, 1.0])) < 1e-12
    assert center_bbox2(0, 0, 10, 4) == (5.0, 2.0)
    assert titlecase_tokens(["hello", "WORLD"]) == ["Hello", "World"]
    assert abs(score_var([1.0, 1.0, 1.0])) < 1e-12
