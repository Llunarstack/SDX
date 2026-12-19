"""Genesis wave 835: channel_min, fade_in, reciprocal, dot2, sort_by_len, score_topk."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.reciprocal_frames import reciprocal_frames
from utils.agentic.score_topk import score_topk
from utils.audio.fade_in_mono import fade_in_mono
from utils.generation.channel_min import channel_min
from utils.prompt.sort_tokens_by_len import sort_tokens_by_len
from utils.world.dot2 import dot2


def test_wave835():
    img = Image.new("RGB", (1, 1), (10, 200, 50))
    assert channel_min(img).getpixel((0, 0)) == 10
    faded = fade_in_mono(np.ones(4, dtype=np.float32), fade=2)
    assert float(faded[0]) == 0.0 and abs(float(faded[-1]) - 1.0) < 1e-6
    assert reciprocal_frames([2.0, 4.0]) == [0.5, 0.25]
    assert abs(dot2(1, 2, 3, 4) - 11.0) < 1e-12
    assert sort_tokens_by_len(["bbb", "a", "cc"]) == ["a", "cc", "bbb"]
    assert score_topk([1.0, 5.0, 3.0], 2) == [5.0, 3.0]
