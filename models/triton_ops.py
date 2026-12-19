"""Triton kernels for DiT RMSNorm, LayerNorm, SiLU, GELU, RoPE and VP ``q_sample``.

PyTorch already fuses many of these ops. These kernels exist so the Windows Triton
runtime is actually used on the train/sample path, with the same numerics as the
Torch fallback. CPU, missing Triton, ``SDX_DISABLE_TRITON=1``, non-CUDA tensors,
or a compile failure all stay on Torch. No speedup is claimed until measured.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRITON: Any = None
_TRITON_ERROR: str | None = None
_RMS_OK: bool | None = None
_Q_SAMPLE_OK: bool | None = None
_LN_OK: bool | None = None
_SILU_OK: bool | None = None
_GELU_OK: bool | None = None
_ROPE_OK: bool | None = None

try:
    import triton
    import triton.language as tl

    _TRITON = triton
except Exception as exc:  # pragma: no cover - import environment
    tl = None  # type: ignore[assignment]
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"


def triton_available() -> bool:
    """True when the Triton package imported and custom kernels are not disabled."""
    if os.environ.get("SDX_DISABLE_TRITON", "").strip() in {"1", "true", "yes"}:
        return False
    return _TRITON is not None and tl is not None


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


if triton_available():

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        stride,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(y_ptr + row * stride + cols, y, mask=mask)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _rms_norm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        stride,
        n_cols,
        HAS_WEIGHT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xhat = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dxhat = dy * w
            tl.store(dw_partial_ptr + row * stride + cols, dy * xhat, mask=mask)
        else:
            dxhat = dy
        dot = tl.sum(dxhat * xhat, axis=0) / n_cols
        dx = (dxhat - xhat * dot) * rstd
        tl.store(dx_ptr + row * stride + cols, dx, mask=mask)

    @triton.jit
    def _q_sample_kernel(
        x_ptr,
        noise_ptr,
        out_ptr,
        t_ptr,
        a_ptr,
        b_ptr,
        n_elem,
        inner,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        batch = offs // inner
        t = tl.load(t_ptr + batch, mask=mask, other=0)
        a = tl.load(a_ptr + t, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + t, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        noise = tl.load(noise_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, a * x + b * noise, mask=mask)

    @triton.jit
    def _layer_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        stride,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / n_cols
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)
        y = xc * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + bias
        tl.store(y_ptr + row * stride + cols, y, mask=mask)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _layer_norm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        db_partial_ptr,
        stride,
        n_cols,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row)
        rstd = tl.load(rstd_ptr + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dxhat = dy * w
            tl.store(dw_partial_ptr + row * stride + cols, dy * xhat, mask=mask)
        else:
            dxhat = dy
        if HAS_BIAS:
            tl.store(db_partial_ptr + row * stride + cols, dy, mask=mask)
        dxhat = tl.where(mask, dxhat, 0.0)
        mean_dxhat = tl.sum(dxhat, axis=0) / n_cols
        mean_dxhat_xhat = tl.sum(dxhat * xhat, axis=0) / n_cols
        dx = (dxhat - mean_dxhat - xhat * mean_dxhat_xhat) * rstd
        tl.store(dx_ptr + row * stride + cols, dx, mask=mask)

    @triton.jit
    def _silu_fwd_kernel(x_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(x)
        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit
    def _silu_bwd_kernel(dy_ptr, x_ptr, dx_ptr, n_elem, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(x)
        tl.store(dx_ptr + offs, dy * sig * (1.0 + x * (1.0 - sig)), mask=mask)

    @triton.jit
    def _gelu_fwd_kernel(x_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit
    def _gelu_bwd_kernel(dy_ptr, x_ptr, dx_ptr, n_elem, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_sqrt2 = 0.7071067811865476
        cdf = 0.5 * (1.0 + tl.erf(x * inv_sqrt2))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
        tl.store(dx_ptr + offs, dy * (cdf + x * pdf), mask=mask)

    @triton.jit
    def _rope_kernel(x_ptr, cos_ptr, sin_ptr, y_ptr, n_elem, half, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(cos_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        pair = offs % (half * 2)
        rot_offs = tl.where(pair < half, offs + half, offs - half)
        rot = tl.load(x_ptr + rot_offs, mask=mask, other=0.0).to(tl.float32)
        signed = tl.where(pair < half, -rot, rot)
        tl.store(y_ptr + offs, x * cos + signed * sin, mask=mask)


def _can_run_triton(x: torch.Tensor, flag: bool | None) -> bool:
    if not triton_available() or not x.is_cuda or flag is False:
        return False
    return True


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float):
        n_cols = x.shape[-1]
        x2 = x.reshape(-1, n_cols).contiguous()
        rows = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, device=x2.device, dtype=torch.float32)
        block = _next_pow2(n_cols)
        has_weight = weight is not None
        w = weight.contiguous() if has_weight else x2
        _rms_norm_fwd_kernel[(rows,)](
            x2,
            w,
            y,
            rstd,
            x2.stride(0),
            n_cols,
            float(eps),
            HAS_WEIGHT=has_weight,
            BLOCK=block,
        )
        ctx.save_for_backward(x2, weight if has_weight else torch.empty(0, device=x.device), rstd)
        ctx.has_weight = has_weight
        ctx.n_cols = n_cols
        ctx.block = block
        ctx.orig_shape = x.shape
        ctx.x_dtype = x.dtype
        return y.reshape(x.shape).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        dy2 = dy.reshape(-1, ctx.n_cols).contiguous()
        dx = torch.empty_like(x2)
        dw_partial = torch.empty_like(x2) if ctx.has_weight else x2
        w = weight.contiguous() if ctx.has_weight else x2
        _rms_norm_bwd_kernel[(x2.shape[0],)](
            dy2,
            x2,
            w,
            rstd,
            dx,
            dw_partial,
            x2.stride(0),
            ctx.n_cols,
            HAS_WEIGHT=ctx.has_weight,
            BLOCK=ctx.block,
        )
        dweight = None
        if ctx.has_weight:
            dweight = dw_partial.sum(dim=0).to(dtype=weight.dtype)
        return dx.reshape(ctx.orig_shape).to(dtype=ctx.x_dtype), dweight, None


def rms_norm_torch(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float | None,
    normalized_shape: tuple[int, ...],
) -> torch.Tensor:
    """Torch RMSNorm matching ``nn.RMSNorm`` (including ``eps is None``)."""
    return F.rms_norm(x, normalized_shape, weight, eps)


def triton_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float | None,
    normalized_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Run the Triton RMSNorm kernel, or ``None`` so the caller uses Torch."""
    global _RMS_OK
    if not _can_run_triton(x, _RMS_OK) or x.ndim < 1 or len(normalized_shape) != 1:
        return None
    if x.shape[-1] != normalized_shape[0] or x.shape[-1] > 8192 or x.numel() == 0:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    use_eps = float(torch.finfo(x.dtype).eps if eps is None else eps)
    try:
        y = _RMSNormFn.apply(x, weight, use_eps)
        _RMS_OK = True
        return y
    except Exception:
        _RMS_OK = False
        return None


class RMSNorm(nn.Module):
    """Drop-in ``nn.RMSNorm`` that uses the Triton kernel on CUDA when it compiles."""

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        eps: float | None = None,
        elementwise_affine: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = triton_rms_norm(x, self.weight, self.eps, self.normalized_shape)
        if y is not None:
            return y
        return rms_norm_torch(x, self.weight, self.eps, self.normalized_shape)

    def extra_repr(self) -> str:
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


def triton_q_sample(
    x_start: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    sqrt_alpha_cumprod: torch.Tensor,
    sqrt_one_minus_alpha_cumprod: torch.Tensor,
) -> torch.Tensor | None:
    """Fused ``sqrt(abar)*x + sqrt(1-abar)*noise``, or ``None`` to use Torch."""
    global _Q_SAMPLE_OK
    if not _can_run_triton(x_start, _Q_SAMPLE_OK):
        return None
    if x_start.shape != noise.shape or x_start.device != noise.device:
        return None
    if x_start.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if x_start.requires_grad or noise.requires_grad:
        return None
    if t.ndim == 0:
        t = t.expand(x_start.shape[0])
    if t.ndim != 1 or t.shape[0] != x_start.shape[0]:
        return None
    try:
        x = x_start.contiguous()
        n = noise.contiguous()
        out = torch.empty_like(x)
        inner = x[0].numel()
        n_elem = x.numel()
        block = 256
        grid = (triton.cdiv(n_elem, block),)
        _q_sample_kernel[grid](
            x,
            n,
            out,
            t.contiguous().to(dtype=torch.int64),
            sqrt_alpha_cumprod.contiguous().float(),
            sqrt_one_minus_alpha_cumprod.contiguous().float(),
            n_elem,
            inner,
            BLOCK=block,
        )
        _Q_SAMPLE_OK = True
        return out.to(dtype=x_start.dtype)
    except Exception:
        _Q_SAMPLE_OK = False
        return None


class _LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps: float):
        n_cols = x.shape[-1]
        x2 = x.reshape(-1, n_cols).contiguous()
        rows = x2.shape[0]
        y = torch.empty_like(x2)
        mean = torch.empty(rows, device=x2.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x2.device, dtype=torch.float32)
        block = _next_pow2(n_cols)
        has_weight = weight is not None
        has_bias = bias is not None
        w = weight.contiguous() if has_weight else x2
        b = bias.contiguous() if has_bias else x2
        _layer_norm_fwd_kernel[(rows,)](
            x2,
            w,
            b,
            y,
            mean,
            rstd,
            x2.stride(0),
            n_cols,
            float(eps),
            HAS_WEIGHT=has_weight,
            HAS_BIAS=has_bias,
            BLOCK=block,
        )
        ctx.save_for_backward(
            x2,
            weight if has_weight else torch.empty(0, device=x.device),
            mean,
            rstd,
        )
        ctx.has_weight = has_weight
        ctx.has_bias = has_bias
        ctx.n_cols = n_cols
        ctx.block = block
        ctx.orig_shape = x.shape
        ctx.x_dtype = x.dtype
        return y.reshape(x.shape).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, mean, rstd = ctx.saved_tensors
        dy2 = dy.reshape(-1, ctx.n_cols).contiguous()
        dx = torch.empty_like(x2)
        dw_partial = torch.empty_like(x2) if ctx.has_weight else x2
        db_partial = torch.empty_like(x2) if ctx.has_bias else x2
        w = weight.contiguous() if ctx.has_weight else x2
        _layer_norm_bwd_kernel[(x2.shape[0],)](
            dy2,
            x2,
            w,
            mean,
            rstd,
            dx,
            dw_partial,
            db_partial,
            x2.stride(0),
            ctx.n_cols,
            HAS_WEIGHT=ctx.has_weight,
            HAS_BIAS=ctx.has_bias,
            BLOCK=ctx.block,
        )
        dweight = dw_partial.sum(dim=0).to(dtype=weight.dtype) if ctx.has_weight else None
        dbias = db_partial.sum(dim=0) if ctx.has_bias else None
        return dx.reshape(ctx.orig_shape).to(dtype=ctx.x_dtype), dweight, dbias, None


def layer_norm_torch(x, weight, bias, eps: float, normalized_shape: tuple[int, ...]) -> torch.Tensor:
    return F.layer_norm(x, normalized_shape, weight, bias, eps)


def triton_layer_norm(x, weight, bias, eps: float | None, normalized_shape: tuple[int, ...]) -> torch.Tensor | None:
    """Run the Triton LayerNorm kernel, or ``None`` so the caller uses Torch."""
    global _LN_OK
    if not _can_run_triton(x, _LN_OK) or x.ndim < 1 or len(normalized_shape) != 1:
        return None
    if x.shape[-1] != normalized_shape[0] or x.shape[-1] > 8192 or x.numel() == 0:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    use_eps = float(torch.finfo(x.dtype).eps if eps is None else eps)
    try:
        y = _LayerNormFn.apply(x, weight, bias, use_eps)
        _LN_OK = True
        return y
    except Exception:
        _LN_OK = False
        return None


class LayerNorm(nn.Module):
    """Drop-in ``nn.LayerNorm`` that uses the Triton kernel on CUDA when it compiles."""

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape, device=device, dtype=dtype))
            if bias:
                self.bias = nn.Parameter(torch.zeros(self.normalized_shape, device=device, dtype=dtype))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = triton_layer_norm(x, self.weight, self.bias, self.eps, self.normalized_shape)
        if y is not None:
            return y
        return layer_norm_torch(x, self.weight, self.bias, self.eps, self.normalized_shape)

    def extra_repr(self) -> str:
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class _ActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind: str):
        flat = x.contiguous().reshape(-1)
        y = torch.empty_like(flat)
        block = 256
        grid = (triton.cdiv(flat.numel(), block),)
        kernel = _silu_fwd_kernel if kind == "silu" else _gelu_fwd_kernel
        kernel[grid](flat, y, flat.numel(), BLOCK=block)
        ctx.save_for_backward(flat)
        ctx.kind = kind
        ctx.shape = x.shape
        ctx.dtype = x.dtype
        return y.reshape(x.shape).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dy_f = dy.contiguous().reshape(-1)
        dx = torch.empty_like(x)
        block = 256
        grid = (triton.cdiv(x.numel(), block),)
        kernel = _silu_bwd_kernel if ctx.kind == "silu" else _gelu_bwd_kernel
        kernel[grid](dy_f, x, dx, x.numel(), BLOCK=block)
        return dx.reshape(ctx.shape).to(dtype=ctx.dtype), None


def _triton_act(x: torch.Tensor, kind: str, flag_name: str) -> torch.Tensor | None:
    flag = globals()[flag_name]
    if not _can_run_triton(x, flag) or x.numel() == 0:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    try:
        y = _ActFn.apply(x, kind)
        globals()[flag_name] = True
        return y
    except Exception:
        globals()[flag_name] = False
        return None


class SiLU(nn.Module):
    """Drop-in ``nn.SiLU`` that uses the Triton kernel on CUDA when it compiles."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _triton_act(x, "silu", "_SILU_OK")
        return y if y is not None else F.silu(x)


class GELU(nn.Module):
    """Drop-in exact ``nn.GELU`` that uses the Triton kernel on CUDA when it compiles."""

    def __init__(self, approximate: str = "none") -> None:
        super().__init__()
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.approximate == "none":
            y = _triton_act(x, "gelu", "_GELU_OK")
            if y is not None:
                return y
        return F.gelu(x, approximate=self.approximate)


def triton_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    """Apply rotate-half RoPE, or ``None`` so the caller uses Torch."""
    global _ROPE_OK
    if not _can_run_triton(x, _ROPE_OK) or x.numel() == 0 or x.shape[-1] % 2:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    try:
        half = x.shape[-1] // 2
        x_c = x.contiguous()
        cos_b = torch.broadcast_to(cos.to(device=x.device, dtype=torch.float32), x.shape).contiguous()
        sin_b = torch.broadcast_to(sin.to(device=x.device, dtype=torch.float32), x.shape).contiguous()
        y = torch.empty_like(x_c)
        block = 256
        grid = (triton.cdiv(x_c.numel(), block),)
        _rope_kernel[grid](x_c, cos_b, sin_b, y, x_c.numel(), half, BLOCK=block)
        _ROPE_OK = True
        return y.to(dtype=x.dtype)
    except Exception:
        _ROPE_OK = False
        return None
