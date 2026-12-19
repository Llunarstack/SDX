"""Genesis wave 815: p90/p10, crest_db, take_last/first, inv_lerp, drop/take tokens, remap, energy, cycle."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.take_first_n import take_first_n
from pipelines.video.take_last_n import take_last_n
from utils.audio.crest_factor_db import crest_factor_db
from utils.audio.energy_signal import energy_signal
from utils.generation.p10_luma import p10_luma
from utils.generation.p50_luma import p50_luma
from utils.generation.p90_luma import p90_luma
from utils.prompt.cycle_tokens import cycle_tokens
from utils.prompt.drop_tokens import drop_tokens
from utils.prompt.take_tokens import take_tokens
from utils.world.inv_lerp import inv_lerp
from utils.world.remap import remap


def test_wave815():
    img = Image.new("RGB", (2, 2), (80, 80, 80))
    assert abs(p90_luma(img) - 80.0) < 1e-6
    assert abs(p10_luma(img) - 80.0) < 1e-6
    assert abs(p50_luma(img) - 80.0) < 1e-6
    assert crest_factor_db(np.array([1.0, -1.0, 0.5])) > 0.0
    assert take_last_n([1, 2, 3, 4], 2) == [3, 4]
    assert take_first_n([1, 2, 3, 4], 2) == [1, 2]
    assert abs(inv_lerp(0, 10, 5) - 0.5) < 1e-12
    assert drop_tokens(["a", "b", "c"], 1) == ["b", "c"]
    assert take_tokens(["a", "b", "c"], 2) == ["a", "b"]
    assert abs(remap(5, 0, 10, 0, 100) - 50.0) < 1e-12
    assert abs(energy_signal(np.array([1.0, 2.0])) - 5.0) < 1e-12
    assert cycle_tokens(["a", "b", "c"], 1) == ["b", "c", "a"]
