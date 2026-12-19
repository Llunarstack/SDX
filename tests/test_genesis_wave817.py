"""Genesis wave 817: p95/p5, normalize_rms, smootherstep, pad, dc, step, replace, mirror, brightness, remove_dc."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.mirror_frames import mirror_frames
from pipelines.video.rotate_left import rotate_left
from pipelines.video.rotate_right import rotate_right
from utils.audio.dc_offset import dc_offset
from utils.audio.normalize_rms import normalize_rms
from utils.audio.remove_dc import remove_dc
from utils.generation.brightness_luma import brightness_luma
from utils.generation.p5_luma import p5_luma
from utils.generation.p95_luma import p95_luma
from utils.prompt.pad_tokens import pad_tokens
from utils.prompt.replace_token import replace_token
from utils.world.smootherstep import smootherstep
from utils.world.step import step


def test_wave817():
    img = Image.new("RGB", (2, 2), (127, 127, 127))
    assert abs(p95_luma(img) - 127.0) < 1e-6
    assert abs(p5_luma(img) - 127.0) < 1e-6
    y = normalize_rms(np.array([1.0, -1.0], dtype=np.float32), target=0.5)
    assert abs(float(np.sqrt(np.mean(y * y))) - 0.5) < 1e-4
    assert abs(smootherstep(0, 1, 0.5) - 0.5) < 1e-12
    assert pad_tokens(["a"], 3, fill="x") == ["a", "x", "x"]
    assert abs(dc_offset(np.array([1.0, 3.0])) - 2.0) < 1e-12
    assert step(0.5, 0.4) == 0.0 and step(0.5, 0.5) == 1.0
    assert replace_token(["a", "b", "a"], "a", "z") == ["z", "b", "z"]
    assert mirror_frames([1, 2, 3, 4]) == [1, 2, 3, 4, 3, 2]
    assert abs(brightness_luma(img) - 127.0 / 255.0) < 1e-6
    z = remove_dc(np.array([1.0, 3.0], dtype=np.float32))
    assert abs(float(np.mean(z))) < 1e-5
    assert rotate_left([1, 2, 3], 1) == [2, 3, 1]
    assert rotate_right([1, 2, 3], 1) == [3, 1, 2]
