"""Render-engine aesthetic tokens (generic)."""

from __future__ import annotations

_ENGINES = {
    "octane": "octane-like path traced look, clean GI, sharp reflections",
    "unreal": "unreal-engine cinematic lighting, real-time polish",
    "cycles": "cycles-like physically based shading, soft GI",
    "painterly": "painterly non-photoreal render, brushy surfaces",
}


def render_engine_tokens(engine: str = "cycles") -> str:
    return _ENGINES.get(str(engine).strip().lower(), str(engine))
