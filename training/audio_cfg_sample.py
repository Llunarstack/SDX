"""Convenience: Euler sample with CFG + optional cosine schedule (AudioDiT scaffold)."""

from __future__ import annotations

from typing import Any

import torch
from models.audio_dit_scaffold import AudioDiT, build_tiny_audio_dit

from training.audio_cfg import cfg_velocity
from training.audio_schedule import cosine_t, linear_t


@torch.no_grad()
def sample_cfg(
    model: AudioDiT,
    *,
    shape: tuple[int, int, int, int] = (1, 2, 32, 32),
    steps: int = 8,
    cond: dict[str, Any] | None = None,
    guidance: float = 2.0,
    schedule: str = "linear",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    device = torch.device(device)
    x = torch.randn(shape, device=device)
    times = cosine_t(steps, device=device) if schedule == "cosine" else linear_t(steps, device=device)
    # append s=1 endpoint for last step size
    times_ext = torch.cat([times, torch.tensor([1.0], device=device)])
    for i in range(steps):
        t = times_ext[i].expand(shape[0])
        dt = float(times_ext[i + 1] - times_ext[i])
        v = cfg_velocity(model, x, t, cond=cond, guidance=guidance)
        x = x + v * dt
    return x


def smoke_cfg_sample() -> dict[str, Any]:
    model = build_tiny_audio_dit()
    model.eval()
    emb = torch.randn(1, model.dim)
    out = sample_cfg(model, steps=3, cond={"emb": emb}, guidance=1.5, schedule="cosine")
    return {"shape": list(out.shape), "status": "scaffold-ok"}
