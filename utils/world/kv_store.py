"""Tiny JSON key-value store on disk for session scratch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.world.atomic_json import atomic_write_json


class KvStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = {}
        if self.path.is_file():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        atomic_write_json(self.path, self._data)

    def delete(self, key: str) -> None:
        if key in self._data:
            del self._data[key]
            atomic_write_json(self.path, self._data)
