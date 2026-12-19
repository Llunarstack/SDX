"""Region memory v0: remember edited ROIs so later regenerations can avoid thrashing.

Persists as JSON next to a project; used by ObjectSpace / genesis ops callers.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RegionRecord:
    id: str
    x0: int
    y0: int
    x1: int
    y1: int
    label: str = ""
    edit_count: int = 0
    last_prompt: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def iou(self, other: RegionRecord) -> float:
        xa0, ya0 = max(self.x0, other.x0), max(self.y0, other.y0)
        xa1, ya1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0, xa1 - xa0) * max(0, ya1 - ya0)
        if inter <= 0:
            return 0.0
        a = max(1, (self.x1 - self.x0) * (self.y1 - self.y0))
        b = max(1, (other.x1 - other.x0) * (other.y1 - other.y0))
        return inter / float(a + b - inter)


@dataclass
class RegionMemory:
    regions: list[RegionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.region_memory.v0", "regions": [r.to_dict() for r in self.regions]}

    def touch(self, record: RegionRecord, *, iou_thresh: float = 0.5) -> RegionRecord:
        for existing in self.regions:
            if existing.iou(record) >= iou_thresh:
                existing.edit_count += 1
                existing.last_prompt = record.last_prompt or existing.last_prompt
                existing.ts = time.time()
                return existing
        record.edit_count = max(1, record.edit_count)
        self.regions.append(record)
        return record

    def hot_regions(self, *, min_edits: int = 2) -> list[RegionRecord]:
        return [r for r in self.regions if r.edit_count >= min_edits]


def save_region_memory(mem: RegionMemory, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mem.to_dict(), indent=2), encoding="utf-8")
    return out


def load_region_memory(path: str | Path) -> RegionMemory:
    p = Path(path)
    if not p.is_file():
        return RegionMemory()
    d = json.loads(p.read_text(encoding="utf-8"))
    mem = RegionMemory()
    for r in d.get("regions") or []:
        mem.regions.append(
            RegionRecord(
                id=str(r["id"]),
                x0=int(r["x0"]),
                y0=int(r["y0"]),
                x1=int(r["x1"]),
                y1=int(r["y1"]),
                label=str(r.get("label") or ""),
                edit_count=int(r.get("edit_count") or 0),
                last_prompt=str(r.get("last_prompt") or ""),
                ts=float(r.get("ts") or time.time()),
            )
        )
    return mem
