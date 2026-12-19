"""Euler sampler for AudioDiT flow-matching scaffold (untrained weights)."""

from __future__ import annotations

from typing import Any

import torch
from models.audio_dit_scaffold import AudioDiT, build_tiny_audio_dit


@torch.no_grad()
def sample_euler(
    model: AudioDiT,
    *,
    shape: tuple[int, int, int, int] = (1, 2, 32, 32),
    steps: int = 8,
    cond: dict[str, Any] | None = None,
    guidance: float = 1.0,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Integrate noise→data with ``steps`` Euler steps. Returns ``(B,C,F,T)``."""
    from training.audio_cfg import cfg_velocity

    device = torch.device(device)
    x = torch.randn(shape, device=device, generator=generator)
    dt = 1.0 / max(steps, 1)
    for i in range(steps):
        t_val = i * dt
        t = torch.full((shape[0],), t_val, device=device, dtype=torch.float32)
        v = cfg_velocity(model, x, t, cond=cond, guidance=guidance)
        x = x + v * dt
    return x


def smoke_sample(steps: int = 4) -> dict[str, Any]:
    model = build_tiny_audio_dit()
    model.eval()
    out = sample_euler(model, steps=steps)
    return {"shape": list(out.shape), "steps": steps, "status": "scaffold-ok", "mean": float(out.mean())}
