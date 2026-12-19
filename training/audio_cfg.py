"""Classifier-free guidance helpers for AudioDiT sampling (scaffold)."""

from __future__ import annotations

from typing import Any

import torch
from models.audio_dit_scaffold import AudioDiT


@torch.no_grad()
def cfg_velocity(
    model: AudioDiT,
    x: torch.Tensor,
    t: torch.Tensor,
    *,
    cond: dict[str, Any] | None,
    guidance: float = 1.0,
) -> torch.Tensor:
    """``v = v_uncond + guidance * (v_cond - v_uncond)``; ``guidance<=1`` skips dual forward when no cond."""
    if cond is None or guidance == 1.0:
        return model(x, t, cond=cond)
    v_u = model(x, t, cond=None)
    v_c = model(x, t, cond=cond)
    return v_u + guidance * (v_c - v_u)
