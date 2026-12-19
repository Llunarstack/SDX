"""Genesis wave 134: AudioDiT conditioning path."""

from __future__ import annotations

import torch
from models.audio_dit_scaffold import build_tiny_audio_dit
from training.audio_dit_hooks import flow_matching_step, make_synthetic_batch


def test_audio_dit_cond_emb():
    model = build_tiny_audio_dit()
    batch = make_synthetic_batch(batch=2, freq=32, time=32)
    emb = torch.randn(2, model.dim)
    out = model(batch.spec, batch.t, cond={"emb": emb})
    assert out.shape == batch.spec.shape
    stats = flow_matching_step(model, batch, cond={"token_ids": torch.randint(0, 100, (2, 4))})
    assert "loss" in stats


def test_audio_dit_uncond_still_works():
    model = build_tiny_audio_dit()
    x = torch.randn(1, 2, 32, 32)
    t = torch.tensor([0.3])
    y = model(x, t)
    assert y.shape == x.shape
