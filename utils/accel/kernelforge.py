"""KernelForge: check optional kernels against the Torch/NumPy reference and record the result.

This does not pick a faster kernel by timing. A kernel is usable only when its
maximum absolute error stays inside the recorded tolerance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def verify_kernels(*, cuda: bool = False) -> dict[str, Any]:
    """Return per-kernel correctness. CUDA checks run only when ``cuda`` is true and a GPU is present."""
    report: dict[str, Any] = {
        "rms_norm": _rms(cuda),
        "layer_norm": _ln(cuda),
        "q_sample": _q(cuda),
        "alpha_over": _alpha(),
    }
    report["ok"] = all(item.get("ok") for item in report.values() if isinstance(item, dict))
    return report


def _rms(cuda: bool) -> dict[str, Any]:
    from models.triton_ops import RMSNorm, rms_norm_torch

    device = "cuda" if cuda and torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, device=device)
    mod = RMSNorm(16, eps=1e-6).to(device)
    y = mod(x)
    ref = rms_norm_torch(x, mod.weight, 1e-6, (16,))
    err = float((y - ref).abs().max().detach())
    return {"device": device, "max_abs_err": err, "ok": err < 2e-4}


def _ln(cuda: bool) -> dict[str, Any]:
    from models.triton_ops import LayerNorm, layer_norm_torch

    device = "cuda" if cuda and torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    x = torch.randn(2, 4, 16, device=device)
    mod = LayerNorm(16, eps=1e-6).to(device)
    y = mod(x)
    ref = layer_norm_torch(x, mod.weight, mod.bias, 1e-6, (16,))
    err = float((y - ref).abs().max().detach())
    return {"device": device, "max_abs_err": err, "ok": err < 2e-4}


def _q(cuda: bool) -> dict[str, Any]:
    from diffusion.gaussian_diffusion import create_diffusion

    device = "cuda" if cuda and torch.cuda.is_available() else "cpu"
    diffusion = create_diffusion(num_timesteps=16)
    x = torch.randn(2, 4, 8, 8, device=device)
    noise = torch.randn_like(x)
    t = torch.tensor([1, 7], device=device)
    diffusion._to_device(x.device)
    got = diffusion.q_sample(x, t, noise=noise)
    ref = (
        diffusion._coef("sqrt_alpha_cumprod", t, x) * x + diffusion._coef("sqrt_one_minus_alpha_cumprod", t, x) * noise
    )
    err = float((got - ref).abs().max().detach())
    return {"device": device, "max_abs_err": err, "ok": err < 1e-5}


def _alpha() -> dict[str, Any]:
    from utils.accel.composite import alpha_over

    fg = np.zeros((3, 3, 4), dtype=np.float32)
    bg = np.ones((3, 3, 4), dtype=np.float32)
    fg[..., 3] = 0.25
    out = alpha_over(fg, bg)
    err = float(np.max(np.abs(out[..., :3] - 0.75)))
    return {"max_abs_err": err, "ok": err < 1e-5}
