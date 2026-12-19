"""Negative prompt bank: reusable anti-patterns for Style Genome / sample runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BANK: dict[str, list[str]] = {
    "anatomy": ["extra fingers", "mutated hands", "bad anatomy", "deformed face"],
    "text": ["gibberish text", "misspelled letters", "watermark", "logo"],
    "quality": ["blurry", "jpeg artifacts", "lowres", "oversaturated"],
    "composition": ["cut off", "out of frame", "awkward crop"],
}


@dataclass
class NegativeBank:
    categories: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_BANK.items()})

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.negative_bank.v0", "categories": self.categories}

    def compose(self, *category_names: str, extra: list[str] | None = None) -> str:
        parts: list[str] = []
        names = category_names or tuple(self.categories.keys())
        for name in names:
            parts.extend(self.categories.get(name) or [])
        parts.extend(extra or [])
        # de-dupe preserve order
        seen: set[str] = set()
        out: list[str] = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return ", ".join(out)


def save_bank(bank: NegativeBank, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bank.to_dict(), indent=2), encoding="utf-8")
    return out


def load_bank(path: str | Path) -> NegativeBank:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return NegativeBank(categories={k: list(v) for k, v in (d.get("categories") or {}).items()})
