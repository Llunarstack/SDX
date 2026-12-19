"""Acoustic Material DNA v0: portable acoustic identity for objects/rooms (scaffold)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AcousticDNA:
    name: str
    attributes: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "sdxacoustic",
            "version": self.version,
            "name": self.name,
            "attributes": {k: round(float(v), 4) for k, v in self.attributes.items()},
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AcousticDNA:
        return cls(
            name=str(d.get("name") or "acoustic"),
            attributes={str(k): float(v) for k, v in (d.get("attributes") or {}).items()},
            notes=[str(x) for x in (d.get("notes") or [])],
            version=int(d.get("version") or 1),
        )


_PRESETS = {
    "concrete": {"hardness": 0.9, "resonance": 0.35, "absorption": 0.15, "scatter": 0.4},
    "carpet": {"hardness": 0.15, "resonance": 0.1, "absorption": 0.85, "scatter": 0.6},
    "glass": {"hardness": 0.8, "resonance": 0.75, "absorption": 0.1, "scatter": 0.2},
    "wood": {"hardness": 0.55, "resonance": 0.55, "absorption": 0.35, "scatter": 0.45},
    "cathedral": {"hardness": 0.7, "resonance": 0.95, "absorption": 0.2, "scatter": 0.5, "reverb": 0.95},
}


def preset(name: str, **overrides: float) -> AcousticDNA:
    attrs = dict(_PRESETS.get(name, {"hardness": 0.5, "resonance": 0.5, "absorption": 0.5, "scatter": 0.5}))
    attrs.update(overrides)
    return AcousticDNA(name=name, attributes=attrs, notes=["preset_v0"])


def save_acoustic_dna(path: str | Path, dna: AcousticDNA) -> Path:
    p = Path(path)
    p.write_text(json.dumps(dna.to_dict(), indent=2), encoding="utf-8")
    return p


def load_acoustic_dna(path: str | Path) -> AcousticDNA:
    return AcousticDNA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
