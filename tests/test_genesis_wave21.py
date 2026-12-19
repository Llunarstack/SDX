"""Genesis wave 21: smart crop, loudness."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.audio.loudness import analyze_mono, normalize_peak
from utils.generation.smart_crop import smart_crop


def test_smart_crop_and_loudness():
    img = Image.new("RGB", (100, 80), (10, 10, 10))
    img.paste((240, 240, 200), (60, 10, 90, 50))
    crop = smart_crop(img, width=40, height=40)
    assert crop.size == (40, 40)
    # Bright region should pull crop toward the right
    assert np.asarray(crop).mean() > 20

    t = np.linspace(0, 1, 1000, dtype=np.float64)
    wave = 0.2 * np.sin(2 * np.pi * 5 * t)
    rep = analyze_mono(wave)
    assert rep.peak > 0
    norm = normalize_peak(wave, peak=0.5)
    assert float(np.max(np.abs(norm))) <= 0.51
