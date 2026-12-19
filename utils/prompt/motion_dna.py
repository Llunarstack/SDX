"""Motion DNA v0: factorized motion characteristics for transfer without identity copy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MotionDNA:
    name: str
    attributes: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "sdxmotion",
            "version": self.version,
            "name": self.name,
            "attributes": {k: round(float(v), 4) for k, v in self.attributes.items()},
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MotionDNA:
        return cls(
            name=str(d.get("name") or "motion"),
            attributes={str(k): float(v) for k, v in (d.get("attributes") or {}).items()},
            notes=[str(x) for x in (d.get("notes") or [])],
            version=int(d.get("version") or 1),
        )


_DEFAULTS = {
    "speed": 0.5,
    "acceleration": 0.4,
    "rhythm": 0.5,
    "weight": 0.5,
    "momentum": 0.5,
    "fluidity": 0.5,
    "stiffness": 0.4,
    "balance": 0.6,
    "anticipation": 0.5,
    "follow_through": 0.5,
    "exaggeration": 0.3,
}


def preset(name: str, **overrides: float) -> MotionDNA:
    attrs = dict(_DEFAULTS)
    presets = {
        "walk": {"speed": 0.35, "weight": 0.55, "rhythm": 0.7, "fluidity": 0.55},
        "run": {"speed": 0.85, "acceleration": 0.7, "weight": 0.45, "exaggeration": 0.4},
        "sneak": {"speed": 0.2, "anticipation": 0.7, "stiffness": 0.55, "fluidity": 0.35},
        "dance": {"rhythm": 0.9, "fluidity": 0.85, "exaggeration": 0.65, "follow_through": 0.7},
        "heavy_hit": {"weight": 0.9, "acceleration": 0.85, "anticipation": 0.8, "follow_through": 0.75},
    }
    attrs.update(presets.get(name, {}))
    attrs.update(overrides)
    return MotionDNA(name=name, attributes=attrs, notes=["preset_v0"])


def mix_motion(a: MotionDNA, b: MotionDNA, t: float = 0.5, *, name: str = "mixed") -> MotionDNA:
    t = max(0.0, min(1.0, float(t)))
    keys = set(a.attributes) | set(b.attributes)
    attrs = {k: (1 - t) * a.attributes.get(k, 0.5) + t * b.attributes.get(k, 0.5) for k in keys}
    return MotionDNA(name=name, attributes=attrs)


def save_motion_dna(path: str | Path, dna: MotionDNA) -> Path:
    p = Path(path)
    p.write_text(json.dumps(dna.to_dict(), indent=2), encoding="utf-8")
    return p


def load_motion_dna(path: str | Path) -> MotionDNA:
    return MotionDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def motion_prompt_hints(dna: MotionDNA) -> str:
    a = dna.attributes
    bits = []
    if a.get("speed", 0.5) > 0.7:
        bits.append("fast motion")
    if a.get("speed", 0.5) < 0.3:
        bits.append("slow deliberate movement")
    if a.get("weight", 0.5) > 0.7:
        bits.append("heavy weighted motion")
    if a.get("fluidity", 0.5) > 0.7:
        bits.append("fluid graceful motion")
    if a.get("exaggeration", 0.5) > 0.6:
        bits.append("exaggerated cartoon timing")
    return ", ".join(bits)
