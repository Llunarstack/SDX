"""Depth-of-field prompt tokens."""

from __future__ import annotations


def dof_tokens(*, style: str = "shallow") -> str:
    s = str(style).strip().lower()
    if s in {"deep", "deep-focus"}:
        return "deep focus, everything sharp, large depth of field"
    if s in {"rack", "rack-focus"}:
        return "rack focus, shifting plane of sharpness"
    return "shallow depth of field, creamy bokeh, subject isolation"
