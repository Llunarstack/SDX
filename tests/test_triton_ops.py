"""Triton RMSNorm / q_sample parity against the Torch fallback."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from diffusion.gaussian_diffusion import create_diffusion
from models.triton_ops import (
    GELU,
    LayerNorm,
    RMSNorm,
    SiLU,
    layer_norm_torch,
    rms_norm_torch,
    triton_available,
    triton_q_sample,
    triton_rms_norm,
)


def test_rms_norm_cpu_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 16)
    mod = RMSNorm(16, eps=1e-6)
    ref = nn.RMSNorm(16, eps=1e-6)
    ref.weight.data.copy_(mod.weight.data)
    assert torch.allclose(mod(x), ref(x), atol=1e-5, rtol=1e-5)
    assert triton_rms_norm(x, mod.weight, 1e-6, (16,)) is None


def test_rms_norm_cpu_backward_matches_torch():
    torch.manual_seed(1)
    x = torch.randn(2, 4, 8, requires_grad=True)
    mod = RMSNorm(8, eps=1e-6)
    y = mod(x).square().sum()
    y.backward()
    x_ref = x.detach().clone().requires_grad_(True)
    ref = nn.RMSNorm(8, eps=1e-6)
    ref.weight.data.copy_(mod.weight.data)
    ref(x_ref).square().sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mod.weight.grad, ref.weight.grad, atol=1e-5, rtol=1e-5)


def test_q_sample_cpu_unchanged():
    d = create_diffusion(num_timesteps=20)
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([1, 7])
    noise = torch.randn_like(x)
    xt = d.q_sample(x, t, noise=noise)
    ref = d._coef("sqrt_alpha_cumprod", t, x) * x + d._coef("sqrt_one_minus_alpha_cumprod", t, x) * noise
    assert torch.allclose(xt, ref)


@pytest.mark.cuda
def test_triton_rms_norm_cuda_matches_torch():
    if not torch.cuda.is_available() or not triton_available():
        pytest.skip("CUDA + Triton required")
    torch.manual_seed(2)
    x = torch.randn(4, 7, 32, device="cuda", dtype=torch.float32, requires_grad=True)
    mod = RMSNorm(32, eps=1e-6).cuda()
    y = mod(x)
    ref = rms_norm_torch(x, mod.weight, 1e-6, (32,))
    assert torch.allclose(y, ref, atol=2e-4, rtol=2e-4)
    y.square().sum().backward()
    x_ref = x.detach().clone().requires_grad_(True)
    w = mod.weight.detach().clone().requires_grad_(True)
    rms_norm_torch(x_ref, w, 1e-6, (32,)).square().sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=3e-4, rtol=3e-4)
    assert torch.allclose(mod.weight.grad, w.grad, atol=3e-4, rtol=3e-4)


@pytest.mark.cuda
def test_triton_q_sample_cuda_matches_torch():
    if not torch.cuda.is_available() or not triton_available():
        pytest.skip("CUDA + Triton required")
    d = create_diffusion(num_timesteps=20)
    x = torch.randn(3, 4, 8, 8, device="cuda")
    noise = torch.randn_like(x)
    t = torch.tensor([0, 5, 19], device="cuda")
    d._to_device(x.device)
    fused = triton_q_sample(x, noise, t, d.sqrt_alpha_cumprod, d.sqrt_one_minus_alpha_cumprod)
    assert fused is not None
    ref = d._coef("sqrt_alpha_cumprod", t, x) * x + d._coef("sqrt_one_minus_alpha_cumprod", t, x) * noise
    assert torch.allclose(fused, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(d.q_sample(x, t, noise=noise), ref, atol=1e-5, rtol=1e-5)


def test_layer_norm_cpu_matches_torch():
    torch.manual_seed(3)
    x = torch.randn(2, 5, 16)
    mod = LayerNorm(16, eps=1e-6)
    ref = torch.nn.LayerNorm(16, eps=1e-6)
    ref.weight.data.copy_(mod.weight.data)
    ref.bias.data.copy_(mod.bias.data)
    assert torch.allclose(mod(x), ref(x), atol=1e-5, rtol=1e-5)
    assert torch.allclose(layer_norm_torch(x, mod.weight, mod.bias, 1e-6, (16,)), ref(x), atol=1e-5, rtol=1e-5)


def test_silu_gelu_cpu_match_torch():
    torch.manual_seed(4)
    x = torch.randn(3, 8)
    assert torch.allclose(SiLU()(x), torch.nn.functional.silu(x), atol=1e-6, rtol=1e-6)
    assert torch.allclose(GELU()(x), torch.nn.functional.gelu(x), atol=1e-6, rtol=1e-6)


@pytest.mark.cuda
def test_triton_layer_norm_silu_gelu_cuda_match_torch():
    if not torch.cuda.is_available() or not triton_available():
        pytest.skip("CUDA + Triton required")
    torch.manual_seed(5)
    x = torch.randn(2, 4, 32, device="cuda", requires_grad=True)
    mod = LayerNorm(32, eps=1e-6).cuda()
    y = mod(x)
    ref = torch.nn.functional.layer_norm(x, (32,), mod.weight, mod.bias, 1e-6)
    assert torch.allclose(y, ref, atol=2e-4, rtol=2e-4)
    y.square().sum().backward()
    assert x.grad is not None
    act = torch.randn(64, device="cuda", requires_grad=True)
    SiLU()(act).sum().backward()
    gelu_in = torch.randn(64, device="cuda", requires_grad=True)
    GELU()(gelu_in).sum().backward()
    assert act.grad is not None and gelu_in.grad is not None
