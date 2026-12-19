"""Genesis wave 34: tempo map, gamut clamp."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.audio.tempo_map import TempoMap
from utils.generation.clamp_gamut import soft_clip_array, soft_clip_image


def test_tempo_and_gamut():
    tm = TempoMap(bpm=120, offset_s=0.0)
    beats = tm.beat_times(4)
    assert abs(beats[1] - 0.5) < 1e-6
    assert tm.quantize([0.48, 1.02])[0] == beats[1] or abs(tm.quantize([0.48])[0] - 0.5) < 1e-6
    arr = soft_clip_array(np.array([0.5, 1.2, 0.95], dtype=np.float32))
    assert arr.max() <= 1.0 + 1e-5
    img = soft_clip_image(Image.new("RGB", (8, 8), (255, 255, 255)))
    assert img.size == (8, 8)
