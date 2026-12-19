"""Non-maximum suppression for overlapping detection / ObjectSpace boxes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScoredBox:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    label: str = ""

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


def iou(a: ScoredBox, b: ScoredBox) -> float:
    xa0, ya0 = max(a.x0, b.x0), max(a.y0, b.y0)
    xa1, ya1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, xa1 - xa0) * max(0.0, ya1 - ya0)
    if inter <= 0:
        return 0.0
    return inter / (a.area() + b.area() - inter + 1e-9)


def nms(boxes: list[ScoredBox], *, iou_thresh: float = 0.5) -> list[ScoredBox]:
    order = sorted(boxes, key=lambda b: b.score, reverse=True)
    keep: list[ScoredBox] = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [b for b in order if iou(best, b) < iou_thresh]
    return keep
