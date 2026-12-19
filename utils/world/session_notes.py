"""Freeform session notes attached to NWOS / .sdx projects."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Note:
    text: str
    tags: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_note(project_root: str | Path, note: Note) -> Path:
    root = Path(project_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "notes.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(note.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_notes(project_root: str | Path) -> list[dict[str, Any]]:
    path = Path(project_root) / "notes.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
