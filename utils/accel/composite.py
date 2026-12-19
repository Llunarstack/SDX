"""Straight-alpha image composite. Uses the HLSL D3D11 kernel when ``sdx_hlsl`` is built."""

from __future__ import annotations

import numpy as np


def alpha_over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """``fg`` over ``bg``. Both are float32 ``(H, W, 4)`` in 0..1. Returns a new array."""
    fg_a = np.ascontiguousarray(fg, dtype=np.float32)
    bg_a = np.ascontiguousarray(bg, dtype=np.float32)
    if fg_a.shape != bg_a.shape or fg_a.ndim != 3 or fg_a.shape[-1] != 4:
        raise ValueError("alpha_over expects matching (H, W, 4) arrays")
    native = _hlsl_alpha_over(fg_a, bg_a)
    if native is not None:
        return native
    slang = _slang_alpha_over(fg_a, bg_a)
    if slang is not None:
        return slang
    a = np.clip(fg_a[..., 3:4], 0.0, 1.0)
    out = np.empty_like(fg_a)
    out[..., :3] = fg_a[..., :3] * a + bg_a[..., :3] * (1.0 - a)
    out[..., 3:4] = a + bg_a[..., 3:4] * (1.0 - a)
    return out


def _hlsl_alpha_over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray | None:
    try:
        import ctypes

        import utils.native  # noqa: F401
        from sdx_native.native_tools import load_shared_library
    except Exception:
        return None
    lib = load_shared_library("sdx_hlsl")
    if lib is None or not hasattr(lib, "sdx_hlsl_alpha_over_f32"):
        return None
    height, width = fg.shape[:2]
    out = np.empty_like(fg)
    fn = lib.sdx_hlsl_alpha_over_f32
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    rc = fn(fg.ctypes.data, bg.ctypes.data, out.ctypes.data, int(height), int(width))
    return out if rc == 0 else None


def _slang_alpha_over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray | None:
    try:
        from utils.accel.slang_ops import slang_alpha_over
    except Exception:
        return None
    return slang_alpha_over(fg, bg)
