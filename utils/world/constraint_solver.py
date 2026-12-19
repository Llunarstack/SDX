"""Soft constraint solver for WorldIR layout: resolve overlapping AABB claims.

Deterministic greedy separation — not a full ILP solver.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AABB:
    id: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    def overlaps(self, other: AABB) -> bool:
        return not (self.x1 <= other.x0 or other.x1 <= self.x0 or self.y1 <= other.y0 or other.y1 <= self.y0)

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


def resolve_overlaps(
    boxes: list[AABB],
    *,
    canvas_w: float,
    canvas_h: float,
    iterations: int = 40,
    step: float = 2.0,
) -> list[AABB]:
    """Push overlapping boxes apart along the vector between centers; clamp to canvas."""
    out = [
        AABB(b.id, b.x0, b.y0, b.x1, b.y1) for b in boxes
    ]
    for _ in range(iterations):
        moved = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if not a.overlaps(b):
                    continue
                dx = a.cx - b.cx
                dy = a.cy - b.cy
                if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                    dx = 1.0
                norm = (dx * dx + dy * dy) ** 0.5
                ux, uy = dx / norm, dy / norm
                a.x0 += ux * step
                a.x1 += ux * step
                a.y0 += uy * step
                a.y1 += uy * step
                b.x0 -= ux * step
                b.x1 -= ux * step
                b.y0 -= uy * step
                b.y1 -= uy * step
                moved = True
        for b in out:
            w = b.x1 - b.x0
            h = b.y1 - b.y0
            b.x0 = min(max(0.0, b.x0), max(0.0, canvas_w - w))
            b.y0 = min(max(0.0, b.y0), max(0.0, canvas_h - h))
            b.x1 = b.x0 + w
            b.y1 = b.y0 + h
        if not moved:
            break
    return out


def overlap_count(boxes: list[AABB]) -> int:
    n = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                n += 1
    return n
