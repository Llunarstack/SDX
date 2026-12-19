"""Text safe placement: ensure typography boxes sit inside title-safe area."""

from __future__ import annotations

from utils.generation.safe_area import SafeArea, broadcast_safe


def clamp_text_box(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    canvas_w: int,
    canvas_h: int,
    area: SafeArea | None = None,
) -> tuple[float, float]:
    """Return adjusted top-left so the box stays inside title-safe (normalized→pixel)."""
    area = area or broadcast_safe()
    tx0, ty0, tx1, ty1 = area.title
    min_x = tx0 * canvas_w
    min_y = ty0 * canvas_h
    max_x = tx1 * canvas_w - w
    max_y = ty1 * canvas_h - h
    nx = min(max(x, min_x), max(min_x, max_x))
    ny = min(max(y, min_y), max(min_y, max_y))
    return float(nx), float(ny)
