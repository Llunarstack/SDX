"""Visual version control v0: branch/merge metadata for artistic decisions (not git)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass
class Decision:
    id: str
    branch: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    parent: str | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            self.path.write_text(json.dumps({"branches": {"main": []}, "head": "main"}, indent=2), encoding="utf-8")

    def _load(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def commit(self, summary: str, payload: dict[str, Any] | None = None, *, branch: str | None = None) -> Decision:
        data = self._load()
        br = branch or str(data.get("head") or "main")
        data.setdefault("branches", {}).setdefault(br, [])
        parent = data["branches"][br][-1]["id"] if data["branches"][br] else None
        d = Decision(id=uuid4().hex[:12], branch=br, summary=summary, payload=dict(payload or {}), parent=parent)
        data["branches"][br].append(d.to_dict())
        self._save(data)
        return d

    def branch(self, name: str, from_branch: str | None = None) -> None:
        data = self._load()
        src = from_branch or str(data.get("head") or "main")
        data.setdefault("branches", {})
        if name in data["branches"]:
            raise ValueError(f"branch exists: {name}")
        data["branches"][name] = list(data["branches"].get(src) or [])
        data["head"] = name
        self._save(data)

    def checkout(self, name: str) -> None:
        data = self._load()
        if name not in (data.get("branches") or {}):
            raise KeyError(name)
        data["head"] = name
        self._save(data)

    def history(self, branch: str | None = None) -> list[Decision]:
        data = self._load()
        br = branch or str(data.get("head") or "main")
        return [Decision(**row) for row in data.get("branches", {}).get(br, [])]
