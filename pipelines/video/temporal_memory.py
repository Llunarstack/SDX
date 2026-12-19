"""Persistent temporal object memory + conservation checks for SDX Video (v0).

Tracks object identities across frames using masks/boxes supplied by the caller
(scene graph, ObjectSpace, or external tracker). Detects unjustified appearance
drift between frames. Does not replace VideoDiT — it audits and stores state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class TemporalObject:
    id: str
    label: str = ""
    frame: int = 0
    bbox: list[int] | None = None
    centroid: tuple[float, float] | None = None
    color_hist: list[float] = field(default_factory=list)
    area: float = 0.0
    visible: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConservationViolation:
    object_id: str
    frame: int
    kind: str  # identity_drift | color_jump | area_jump | teleport
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hist_rgb(img: Image.Image, mask: Image.Image | None = None, bins: int = 8) -> list[float]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if mask is not None:
        m = np.asarray(mask.convert("L")) >= 128
        if not m.any():
            return [0.0] * (bins * 3)
        pix = arr[m]
    else:
        pix = arr.reshape(-1, 3)
    hist = []
    for c in range(3):
        h, _ = np.histogram(pix[:, c], bins=bins, range=(0, 256), density=True)
        hist.extend(h.astype(np.float64).tolist())
    s = sum(hist) + 1e-8
    return [float(x / s) for x in hist]


def _centroid_area(mask: Image.Image) -> tuple[tuple[float, float], float]:
    m = np.asarray(mask.convert("L")) >= 128
    ys, xs = np.where(m)
    if len(xs) == 0:
        return (0.0, 0.0), 0.0
    return (float(xs.mean()), float(ys.mean())), float(m.mean())


class TemporalObjectMemory:
    """Frame-by-frame object bank with conservation scoring."""

    def __init__(self, *, color_thresh: float = 0.35, area_thresh: float = 0.5, teleport_px: float = 80.0) -> None:
        self.color_thresh = color_thresh
        self.area_thresh = area_thresh
        self.teleport_px = teleport_px
        self.history: dict[str, list[TemporalObject]] = {}
        self.violations: list[ConservationViolation] = []

    def update(
        self,
        frame: int,
        object_id: str,
        image: Image.Image,
        mask: Image.Image | None = None,
        *,
        label: str = "",
        bbox: list[int] | None = None,
    ) -> TemporalObject:
        hist = _hist_rgb(image, mask)
        if mask is not None:
            centroid, area = _centroid_area(mask)
        elif bbox and len(bbox) == 4:
            x0, y0, x1, y1 = bbox
            centroid = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            area = float((x1 - x0) * (y1 - y0)) / float(max(1, image.size[0] * image.size[1]))
        else:
            centroid, area = (0.0, 0.0), 0.0
        obj = TemporalObject(
            id=object_id,
            label=label,
            frame=int(frame),
            bbox=bbox,
            centroid=centroid,
            color_hist=hist,
            area=area,
            visible=True,
        )
        prev_list = self.history.setdefault(object_id, [])
        if prev_list:
            self._check(prev_list[-1], obj)
        prev_list.append(obj)
        return obj

    def _check(self, prev: TemporalObject, cur: TemporalObject) -> None:
        if prev.color_hist and cur.color_hist:
            # L1 distance between histograms
            d = sum(abs(a - b) for a, b in zip(prev.color_hist, cur.color_hist, strict=True))
            if d > self.color_thresh:
                self.violations.append(
                    ConservationViolation(cur.id, cur.frame, "color_jump", float(d), f"hist_L1={d:.3f}")
                )
        if prev.area > 1e-6:
            rel = abs(cur.area - prev.area) / prev.area
            if rel > self.area_thresh:
                self.violations.append(
                    ConservationViolation(cur.id, cur.frame, "area_jump", float(rel), f"rel_area={rel:.3f}")
                )
        if prev.centroid and cur.centroid:
            dx = cur.centroid[0] - prev.centroid[0]
            dy = cur.centroid[1] - prev.centroid[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > self.teleport_px:
                self.violations.append(
                    ConservationViolation(cur.id, cur.frame, "teleport", float(dist), f"px={dist:.1f}")
                )

    def mark_occluded(self, frame: int, object_id: str) -> None:
        last = self.history.get(object_id, [])
        if not last:
            return
        occluded = TemporalObject(
            id=object_id,
            label=last[-1].label,
            frame=frame,
            bbox=last[-1].bbox,
            centroid=last[-1].centroid,
            color_hist=list(last[-1].color_hist),
            area=last[-1].area,
            visible=False,
            meta={"occluded": True},
        )
        self.history[object_id].append(occluded)

    def report(self) -> dict[str, Any]:
        return {
            "objects": {k: [o.to_dict() for o in v] for k, v in self.history.items()},
            "violations": [v.to_dict() for v in self.violations],
            "violation_count": len(self.violations),
        }
