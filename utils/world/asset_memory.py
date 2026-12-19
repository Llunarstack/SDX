"""Cross-project asset memory v0: reusable characters/objects/styles by id."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AssetRecord:
    id: str
    kind: str  # character | object | style | environment | motion | acoustic
    label: str
    refs: dict[str, str] = field(default_factory=dict)  # dna/project paths
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AssetLibrary:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if not self.index_path.is_file():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        return json.loads(self.index_path.read_text(encoding="utf-8") or "[]")

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.index_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def upsert(self, record: AssetRecord) -> None:
        rows = self._read()
        rows = [r for r in rows if r.get("id") != record.id]
        rows.append(record.to_dict())
        self._write(rows)

    def get(self, asset_id: str) -> AssetRecord | None:
        for r in self._read():
            if r.get("id") == asset_id:
                return AssetRecord(**r)
        return None

    def search(self, *, kind: str | None = None, tag: str | None = None) -> list[AssetRecord]:
        out = []
        for r in self._read():
            if kind and r.get("kind") != kind:
                continue
            if tag and tag not in (r.get("tags") or []):
                continue
            out.append(AssetRecord(**r))
        return out
