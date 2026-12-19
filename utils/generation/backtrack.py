"""Visual backtracking v0: localized latent rewind without full-image restarts.

Works with VP sampling checkpoints from ``return_intermediate_state`` / stored
``(x_t, step)`` snapshots. Region masks select which latent cells revert to an
earlier snapshot while the rest keep the current state. Not a full search tree yet —
branching is explicit via multiple snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image


@dataclass
class LatentSnapshot:
    step: int
    x: torch.Tensor  # NCHW
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktrackBranch:
    name: str
    snapshots: list[LatentSnapshot] = field(default_factory=list)

    def push(self, step: int, x: torch.Tensor, **meta: Any) -> None:
        self.snapshots.append(LatentSnapshot(step=int(step), x=x.detach().clone(), meta=dict(meta)))

    def at(self, step: int) -> LatentSnapshot | None:
        hits = [s for s in self.snapshots if s.step == step]
        return hits[-1] if hits else None

    def latest(self) -> LatentSnapshot | None:
        return self.snapshots[-1] if self.snapshots else None


def mask_to_latent(mask: Image.Image | np.ndarray, latent_hw: tuple[int, int]) -> torch.Tensor:
    """Resize a spatial mask to latent ``(H,W)`` as float ``(1,1,H,W)`` in {0,1}."""
    if isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(mask, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
    h, w = latent_hw
    t = torch.from_numpy(arr)[None, None]
    t = torch.nn.functional.interpolate(t, size=(h, w), mode="nearest")
    return (t >= 0.5).to(dtype=torch.float32)


def localized_rewind(
    current: torch.Tensor,
    snapshot: torch.Tensor,
    mask_latent: torch.Tensor,
) -> torch.Tensor:
    """Where mask=1, take ``snapshot``; elsewhere keep ``current``. Broadcasts mask over batch/channels."""
    if current.shape != snapshot.shape:
        raise ValueError(f"shape mismatch current={tuple(current.shape)} snapshot={tuple(snapshot.shape)}")
    m = mask_latent.to(device=current.device, dtype=current.dtype)
    if m.shape[-2:] != current.shape[-2:]:
        raise ValueError("mask spatial size must match latent H,W")
    if m.shape[0] == 1 and current.shape[0] > 1:
        m = m.expand(current.shape[0], -1, -1, -1)
    if m.shape[1] == 1 and current.shape[1] > 1:
        m = m.expand(-1, current.shape[1], -1, -1)
    return snapshot * m + current * (1.0 - m)


def backtrack_region(
    current: torch.Tensor,
    branch: BacktrackBranch,
    *,
    to_step: int,
    mask: Image.Image | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Rewind only the masked region to ``branch`` snapshot at ``to_step``."""
    snap = branch.at(to_step)
    if snap is None:
        raise KeyError(f"no snapshot at step {to_step} (have {[s.step for s in branch.snapshots]})")
    if isinstance(mask, torch.Tensor):
        m = mask
        if m.ndim == 2:
            m = m[None, None]
        elif m.ndim == 3:
            m = m[None]
    else:
        m = mask_to_latent(mask, (current.shape[-2], current.shape[-1]))
    return localized_rewind(current, snap.x.to(device=current.device, dtype=current.dtype), m)


class BacktrackController:
    """Collect snapshots every ``every`` steps and expose region rewind."""

    def __init__(self, *, every: int = 5, max_keep: int = 32, name: str = "main") -> None:
        self.every = max(1, int(every))
        self.max_keep = max(1, int(max_keep))
        self.branch = BacktrackBranch(name=name)

    def maybe_record(self, step: int, x: torch.Tensor) -> None:
        if int(step) % self.every != 0:
            return
        self.branch.push(int(step), x)
        if len(self.branch.snapshots) > self.max_keep:
            self.branch.snapshots = self.branch.snapshots[-self.max_keep :]

    def rewind(
        self, current: torch.Tensor, to_step: int, mask: Image.Image | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        return backtrack_region(current, self.branch, to_step=to_step, mask=mask)
