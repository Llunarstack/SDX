"""Load prompt rows from a simple CSV (prompt[,negative[,seed]])."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class PromptRow:
    prompt: str
    negative: str = ""
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_prompt_csv(path: str | Path) -> list[PromptRow]:
    rows: list[PromptRow] = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for raw in reader:
            if not raw or all(not c.strip() for c in raw):
                continue
            if raw[0].strip().lower() in {"prompt", "text"}:
                continue
            prompt = raw[0].strip()
            negative = raw[1].strip() if len(raw) > 1 else ""
            seed = int(raw[2]) if len(raw) > 2 and raw[2].strip() else None
            rows.append(PromptRow(prompt=prompt, negative=negative, seed=seed))
    return rows
