"""Timestep schedules for AudioDiT flow-matching (scaffold)."""

from __future__ import annotations

import torch


def linear_t(steps: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """``steps`` values in ``[0, 1)`` ascending (noise→data integration abscissa)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    return torch.linspace(0.0, 1.0, steps + 1, device=device)[:-1]


def cosine_t(steps: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Cosine-spaced times in ``[0, 1)`` (more density near ends)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    s = torch.linspace(0.0, 1.0, steps + 1, device=device)[:-1]
    return 0.5 * (1.0 - torch.cos(s * torch.pi))
