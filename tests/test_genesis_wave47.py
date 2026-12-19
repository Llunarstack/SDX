"""Genesis wave 47: spectral noise, tilt shift, beat grid."""

from __future__ import annotations

from PIL import Image
from utils.audio.beat_grid import BeatGrid
from utils.generation.spectral_noise import blend_noise, spectral_noise
from utils.generation.tilt_shift import tilt_shift


def test_noise_tilt_beats():
    n = spectral_noise((32, 24), seed=2)
    assert n.size == (32, 24)
    img = Image.new("RGB", (48, 48), (100, 100, 100))
    assert blend_noise(img, amount=0.1).size == img.size
    assert tilt_shift(img).size == img.size
    tl = BeatGrid(bpm=120, n_beats=4).to_timeline()
    assert len(tl.events) == 4
    assert float(tl.at("beat_3")) > 0
