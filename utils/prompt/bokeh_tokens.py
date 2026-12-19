"""Bokeh shape / quality prompt tokens."""

from __future__ import annotations


def bokeh_tokens(*, shape: str = "round") -> str:
    s = str(shape).strip().lower()
    if s in {"anamorphic", "oval"}:
        return "oval anamorphic bokeh, streaked speculars"
    if s in {"hex", "hexagonal"}:
        return "hexagonal aperture bokeh, geometric highlights"
    return "round creamy bokeh, smooth out-of-focus balls"
