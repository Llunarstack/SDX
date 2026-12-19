"""Genesis wave 819: insert/remove tokens, clip stats, fade_edges, running_max, sawtooth."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.running_max import running_max
from utils.audio.fade_edges import fade_edges
from utils.generation.clip_luma_stats import clip_luma_stats
from utils.prompt.insert_token import insert_token
from utils.prompt.remove_token import remove_token
from utils.world.sawtooth import sawtooth


def test_wave819():
    assert insert_token(["a", "c"], 1, "b") == ["a", "b", "c"]
    assert remove_token(["a", "b", "a"], "a") == ["b"]
    black = Image.new("L", (2, 2), 0)
    lo, hi = clip_luma_stats(black)
    assert abs(lo - 1.0) < 1e-12 and abs(hi) < 1e-12
    faded = fade_edges(np.ones(6, dtype=np.float32), fade=2)
    assert float(faded[0]) == 0.0 and abs(float(faded[2]) - 1.0) < 1e-6
    assert running_max([1.0, 3.0, 2.0, 5.0]) == [1.0, 3.0, 3.0, 5.0]
    assert abs(sawtooth(1.25) - 0.25) < 1e-12
