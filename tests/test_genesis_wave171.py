"""Genesis wave 171: AudioDiT CFG velocity."""

from __future__ import annotations

import torch
from models.audio_dit_scaffold import build_tiny_audio_dit
from training.audio_cfg import cfg_velocity


def test_cfg_velocity():
    model = build_tiny_audio_dit()
    model.eval()
    x = torch.randn(1, 2, 32, 32)
    t = torch.tensor([0.4])
    emb = torch.randn(1, model.dim)
    v = cfg_velocity(model, x, t, cond={"emb": emb}, guidance=2.0)
    assert v.shape == x.shape
