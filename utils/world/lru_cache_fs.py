"""Tiny filesystem-backed LRU for expensive genesis artifacts (thumbnails etc.)."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any


class FsLru:
    def __init__(self, root: str | Path, *, max_items: int = 64) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        self.index_path = self.root / "index.json"
        self._order: OrderedDict[str, float] = OrderedDict()
        if self.index_path.is_file():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            for k, ts in data.get("order") or []:
                self._order[str(k)] = float(ts)

    def _save(self) -> None:
        self.index_path.write_text(
            json.dumps({"order": list(self._order.items())}, indent=2),
            encoding="utf-8",
        )

    def path_for(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)[:120]
        return self.root / f"{safe}.bin"

    def get(self, key: str) -> bytes | None:
        p = self.path_for(key)
        if not p.is_file():
            return None
        self._order.pop(key, None)
        self._order[key] = time.time()
        self._save()
        return p.read_bytes()

    def put(self, key: str, data: bytes) -> Path:
        p = self.path_for(key)
        p.write_bytes(data)
        self._order.pop(key, None)
        self._order[key] = time.time()
        while len(self._order) > self.max_items:
            old, _ = self._order.popitem(last=False)
            self.path_for(old).unlink(missing_ok=True)
        self._save()
        return p

    def stats(self) -> dict[str, Any]:
        return {"items": len(self._order), "max_items": self.max_items, "root": str(self.root)}
