"""Negative research memory: permanent record of failed experiments so we don't rediscover them."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class FailedExperiment:
    id: str
    hypothesis: str
    approach: str
    failure: str
    conditions: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    revisit_if: str = ""
    recorded_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NegativeMemory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            self.path.write_text("[]\n", encoding="utf-8")

    def load(self) -> list[FailedExperiment]:
        raw = json.loads(self.path.read_text(encoding="utf-8") or "[]")
        return [FailedExperiment(**row) for row in raw]

    def append(self, exp: FailedExperiment) -> None:
        rows = [e.to_dict() for e in self.load()]
        rows.append(exp.to_dict())
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def find_similar(self, hypothesis: str) -> list[FailedExperiment]:
        q = hypothesis.lower()
        return [e for e in self.load() if q in e.hypothesis.lower() or q in e.approach.lower()]
