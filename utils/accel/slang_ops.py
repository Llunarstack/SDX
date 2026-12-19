"""Optional SlangPy elementwise add. Returns ``None`` when Slang cannot run the kernel."""

from __future__ import annotations

from typing import Any

_MODULE: Any = None
_FAILED = False

_SLANG = """
float add(float a, float b) { return a + b; }
float over(float fg, float bg, float a) { return fg * a + bg * (1.0 - a); }
"""


def slang_add(a, b):
    """Add two float sequences with SlangPy, or return ``None`` so the caller can fall back."""
    global _MODULE, _FAILED
    if _FAILED:
        return None
    try:
        import numpy as np
        import slangpy as spy

        aa = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
        bb = np.ascontiguousarray(b, dtype=np.float32).reshape(-1)
        if aa.shape != bb.shape:
            return None
        if _MODULE is None:
            device = spy.create_device()
            _MODULE = spy.Module.load_from_source(device, "sdx_add", _SLANG)
        result = _MODULE.add(a=aa, b=bb)
        return np.ascontiguousarray(result.to_numpy(), dtype=np.float32)
    except Exception:
        _FAILED = True
        return None


def slang_alpha_over(fg, bg):
    """Straight-alpha composite with SlangPy, or ``None`` so the caller can fall back."""
    global _MODULE, _FAILED
    if _FAILED:
        return None
    try:
        import numpy as np
        import slangpy as spy

        fg_a = np.ascontiguousarray(fg, dtype=np.float32)
        bg_a = np.ascontiguousarray(bg, dtype=np.float32)
        if fg_a.shape != bg_a.shape or fg_a.ndim != 3 or fg_a.shape[-1] != 4:
            return None
        if _MODULE is None:
            device = spy.create_device()
            _MODULE = spy.Module.load_from_source(device, "sdx_add", _SLANG)
        alpha = np.clip(fg_a[..., 3], 0.0, 1.0)
        out = np.empty_like(fg_a)
        for c in range(3):
            mixed = _MODULE.over(
                fg=np.ascontiguousarray(fg_a[..., c]).reshape(-1),
                bg=np.ascontiguousarray(bg_a[..., c]).reshape(-1),
                a=np.ascontiguousarray(alpha).reshape(-1),
            )
            out[..., c] = np.asarray(mixed.to_numpy(), dtype=np.float32).reshape(alpha.shape)
        out[..., 3] = alpha + bg_a[..., 3] * (1.0 - alpha)
        return out
    except Exception:
        _FAILED = True
        return None
