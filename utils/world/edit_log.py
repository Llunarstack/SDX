"""Append-only edit log for .sdx projects (human + agent actions)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EditEvent:
    action: str
    target: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    actor: str = "agent"
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_edit(project_root: str | Path, event: EditEvent) -> Path:
    root = Path(project_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "edits.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_edits(project_root: str | Path) -> list[dict[str, Any]]:
    path = Path(project_root) / "edits.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
