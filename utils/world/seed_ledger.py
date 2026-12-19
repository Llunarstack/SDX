"""Reproducibility seed ledger: append-only JSONL of generation decisions.

Records prompt hash, seed, sizes, and artifact paths — not weights.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SeedEntry:
    seed: int
    prompt: str
    negative_prompt: str = ""
    width: int = 0
    height: int = 0
    steps: int = 0
    ckpt: str = ""
    out: str = ""
    extras: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def prompt_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.prompt.encode("utf-8"))
        h.update(b"\0")
        h.update(self.negative_prompt.encode("utf-8"))
        return h.hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prompt_hash"] = self.prompt_hash()
        return d


def append_entry(ledger_path: str | Path, entry: SeedEntry) -> Path:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_entries(ledger_path: str | Path) -> list[dict[str, Any]]:
    path = Path(ledger_path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def find_by_prompt_hash(ledger_path: str | Path, prompt_hash: str) -> list[dict[str, Any]]:
    return [r for r in read_entries(ledger_path) if r.get("prompt_hash") == prompt_hash]
