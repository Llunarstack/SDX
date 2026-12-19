"""Training hooks for AudioDiT (data batching + flow-matching step). Untrained product.

Provides a minimal training step on random spectrogram patches so CI can verify the
graph. Real corpora and checkpoints are out of scope until Audio Genome datasets land.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from models.audio_dit_scaffold import AudioDiT, build_tiny_audio_dit


@dataclass
class AudioBatch:
    """``spec``: (B,C,F,T) spectrogram-like tensor."""

    spec: torch.Tensor
    t: torch.Tensor


def make_synthetic_batch(
    *,
    batch: int = 2,
    channels: int = 2,
    freq: int = 32,
    time: int = 32,
    device: torch.device | str = "cpu",
) -> AudioBatch:
    spec = torch.randn(batch, channels, freq, time, device=device)
    t = torch.rand(batch, device=device)
    return AudioBatch(spec=spec, t=t)


def batch_from_waveforms(
    waves: list[Any],
    *,
    freq: int = 32,
    time: int = 32,
    device: torch.device | str = "cpu",
) -> AudioBatch:
    """Build a 2-channel batch by stacking magnitude spectrograms (duped to C=2)."""
    import numpy as np

    from training.audio_spectrogram import magnitude_spectrogram, pad_spectrogram

    specs = []
    for w in waves:
        mag = pad_spectrogram(magnitude_spectrogram(np.asarray(w, dtype=np.float32)), freq=freq, time=time)
        dual = np.stack([mag, mag], axis=0)
        specs.append(dual)
    spec = torch.tensor(np.stack(specs, axis=0), device=device, dtype=torch.float32)
    t = torch.rand(spec.shape[0], device=device)
    return AudioBatch(spec=spec, t=t)


def flow_matching_step(
    model: AudioDiT,
    batch: AudioBatch,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    cond: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One CFM-style step: predict velocity toward noise→data (scaffold)."""
    x1 = batch.spec
    x0 = torch.randn_like(x1)
    t = batch.t
    # Linear path
    xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
    target_v = x1 - x0
    pred = model(xt, t, cond=cond)
    loss = torch.nn.functional.mse_loss(pred, target_v)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"loss": float(loss.detach()), "shape": list(pred.shape)}


def smoke_train(steps: int = 3) -> dict[str, Any]:
    """CPU smoke training loop on synthetic batches."""
    model = build_tiny_audio_dit()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: list[float] = []
    for _ in range(steps):
        batch = make_synthetic_batch()
        stats = flow_matching_step(model, batch, optimizer=opt)
        losses.append(stats["loss"])
    return {"losses": losses, "steps": steps, "status": "scaffold-ok"}
