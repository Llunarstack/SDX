"""Genesis wave 814: mod_positive, join, rms_to_db, stride, median_luma, clamp01, prefix, db_to_rms, window_mean."""

from __future__ import annotations

from PIL import Image
from pipelines.video.stride_slice import stride_slice
from pipelines.video.window_mean import window_mean
from utils.audio.db_to_rms import db_to_rms
from utils.audio.rms_to_db import rms_to_db
from utils.generation.median_luma import median_luma
from utils.prompt.join_tokens import join_tokens
from utils.prompt.prefix_tokens import prefix_tokens
from utils.prompt.space_join import space_join
from utils.world.clamp01 import clamp01
from utils.world.mod_positive import mod_positive


def test_wave814():
    assert abs(mod_positive(-1, 4) - 3.0) < 1e-12
    assert join_tokens(["a", "b"]) == "a, b"
    assert space_join(["a", "b"]) == "a b"
    assert abs(rms_to_db(1.0) - 0.0) < 1e-12
    assert stride_slice([0, 1, 2, 3, 4], 2) == [0, 2, 4]
    img = Image.new("RGB", (2, 2), (40, 40, 40))
    assert abs(median_luma(img) - 40.0) < 1e-6
    assert clamp01(1.5) == 1.0
    assert prefix_tokens(["x"], "pre:") == ["pre:x"]
    assert abs(db_to_rms(0.0) - 1.0) < 1e-12
    assert window_mean([1.0, 3.0, 5.0], 2) == [2.0, 4.0]
