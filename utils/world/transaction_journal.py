"""Persist GenerationTransaction-like journals next to .sdx projects."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class JournalEntry:
    op: str
    payload: dict[str, Any] = field(default_factory=dict)
    parent: str | None = None
    id: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["id"]:
            d["id"] = f"tx_{int(d['ts'] * 1000)}"
        return d


def append_journal(project_root: str | Path, entry: JournalEntry) -> Path:
    root = Path(project_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "transactions.jsonl"
    row = entry.to_dict()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def read_journal(project_root: str | Path) -> list[dict[str, Any]]:
    path = Path(project_root) / "transactions.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(project_root: str | Path) -> dict[str, Any] | None:
    rows = read_journal(project_root)
    return rows[-1] if rows else None
