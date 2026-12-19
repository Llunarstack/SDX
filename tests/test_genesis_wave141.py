"""Genesis wave 141: AudioDiT Euler sampler scaffold."""

from __future__ import annotations

from models.audio_dit_scaffold import build_tiny_audio_dit
from training.audio_dit_sample import sample_euler, smoke_sample


def test_sample_euler():
    model = build_tiny_audio_dit()
    model.eval()
    out = sample_euler(model, shape=(1, 2, 32, 32), steps=3)
    assert out.shape == (1, 2, 32, 32)
    report = smoke_sample(steps=2)
    assert report["status"] == "scaffold-ok"
