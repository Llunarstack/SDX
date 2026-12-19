"""Collate WaveformFolder batches into AudioBatch with optional log-mag."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from training.audio_dit_hooks import AudioBatch, batch_from_waveforms
from training.audio_log_spec import log_magnitude


def collate_log_mag(
    waves: list[Any],
    *,
    freq: int = 32,
    time: int = 32,
    device: torch.device | str = "cpu",
) -> AudioBatch:
    batch = batch_from_waveforms(waves, freq=freq, time=time, device=device)
    # apply log mag per channel
    spec = batch.spec.detach().cpu().numpy()
    logged = np.stack([log_magnitude(spec[i, c]) for i in range(spec.shape[0]) for c in range(spec.shape[1])])
    logged = logged.reshape(spec.shape)
    return AudioBatch(spec=torch.tensor(logged, device=device, dtype=torch.float32), t=batch.t)
