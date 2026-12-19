"""Camera rig descriptors for shot lists / Blender adapter handoff."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CameraRig:
    name: str = "default"
    focal_mm: float = 35.0
    sensor_mm: float = 36.0
    aperture: float = 2.8
    focus_distance_m: float = 3.0
    position: tuple[float, float, float] = (0.0, 1.6, 4.0)
    look_at: tuple[float, float, float] = (0.0, 1.2, 0.0)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["position"] = list(self.position)
        d["look_at"] = list(self.look_at)
        return d

    def fov_deg(self) -> float:
        import math

        return float(2 * math.degrees(math.atan(self.sensor_mm / (2 * self.focal_mm))))


def rig_from_shot_size(size: str) -> CameraRig:
    s = size.upper()
    table = {
        "ECU": (85.0, 1.0),
        "CU": (70.0, 1.5),
        "MS": (50.0, 3.0),
        "WS": (35.0, 6.0),
        "EWS": (24.0, 12.0),
    }
    focal, dist = table.get(s, (35.0, 4.0))
    return CameraRig(name=s or "default", focal_mm=focal, focus_distance_m=dist, position=(0.0, 1.6, dist))


def save_rig(rig: CameraRig, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "sdx.camera_rig.v0", **rig.to_dict()}, indent=2), encoding="utf-8")
    return out
