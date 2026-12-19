"""Spatially adaptive denoising helpers (Genesis).

Not one of the branded 100 ``--ideas`` (that catalogue stays at 100). Enable with
``--adaptive-denoise``; injected into the sampling IdeaStack as an extra step hook.

Easy regions (low local latent energy) keep more of the previous step; hard regions
(high residual / edge energy) take the full solver update. Disableable; strength 0 = no-op.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from utils.ideas import Ctx, Idea


def difficulty_map(x: torch.Tensor, *, blur: int = 3) -> torch.Tensor:
    """Per-spatial difficulty in ``[0, 1]`` from high-frequency latent energy. Shape ``(B,1,H,W)``."""
    if x.ndim != 4:
        raise ValueError("expected NCHW latent")
    # High-pass vs local mean
    pad = blur // 2
    kernel = torch.ones(1, 1, blur, blur, device=x.device, dtype=torch.float32) / float(blur * blur)
    x32 = x.float()
    # Mean over channels first for a stable map
    luma = x32.mean(dim=1, keepdim=True)
    low = F.conv2d(F.pad(luma, (pad, pad, pad, pad), mode="replicate"), kernel)
    high = (luma - low).abs()
    # Normalize per-sample
    flat = high.flatten(2)
    lo = flat.amin(-1, keepdim=True).unsqueeze(-1)
    hi = flat.amax(-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    return ((high - lo) / (hi - lo)).clamp(0.0, 1.0)


def adaptive_step(x_new: torch.Tensor, x_prev: torch.Tensor, x0: torch.Tensor, ctx: Ctx) -> torch.Tensor:
    """Blend ``x_new`` with ``x_prev`` more in easy regions; hard regions keep ``x_new``."""
    if not torch.is_tensor(x_new) or x_new.ndim != 4 or ctx.strength <= 0:
        return x_new
    # Prefer x0 difficulty late; early use step residual
    if ctx.p < 0.35:
        diff = difficulty_map(x_new - x_prev)
    else:
        diff = difficulty_map(x0 if torch.is_tensor(x0) and x0.shape == x_new.shape else x_new)
    # easy → mix toward prev; hard → keep new
    # mix = strength * (1 - difficulty)
    mix = float(min(1.0, max(0.0, ctx.strength))) * (1.0 - diff)
    out = x_new.float() * (1.0 - mix) + x_prev.float() * mix
    return out.to(dtype=x_new.dtype)


def make_adaptive_idea(strength: float = 0.5) -> Idea:
    return Idea(
        name="genesis_adaptive_denoise",
        hook="step",
        fn=adaptive_step,
        summary="Genesis: spatially adaptive step blend (easy regions stabilize earlier).",
    )


def inject_adaptive_denoise(stack: Any, *, strength: float, seed: int = 0, native: int = 0, prompt: str = "") -> Any:
    """Append adaptive denoise onto an existing IdeaStack (or build a one-item stack)."""
    from utils.ideas import Ctx, IdeaStack

    if strength <= 0:
        return stack
    idea = make_adaptive_idea(strength)
    ctx = Ctx(idea.name, float(strength), int(seed), int(native), str(prompt or ""))
    if stack is None:
        # Minimal stack with no parseable ideas string
        empty = IdeaStack("", seed=seed, native=native, prompt=prompt)
        empty.items = [(idea, ctx)]
        return empty
    stack.items.append((idea, ctx))
    return stack
