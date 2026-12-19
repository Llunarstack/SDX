"""Inverted tag index for asset library / DNA tags."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TagIndex:
    tag_to_ids: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    id_to_tags: dict[str, list[str]] = field(default_factory=dict)

    def add(self, item_id: str, tags: list[str]) -> None:
        cleaned = [t.strip().lower() for t in tags if t.strip()]
        self.id_to_tags[item_id] = cleaned
        for t in cleaned:
            if item_id not in self.tag_to_ids[t]:
                self.tag_to_ids[t].append(item_id)

    def query_all(self, tags: list[str]) -> list[str]:
        sets = [set(self.tag_to_ids.get(t.strip().lower(), [])) for t in tags if t.strip()]
        if not sets:
            return []
        return sorted(set.intersection(*sets))

    def query_any(self, tags: list[str]) -> list[str]:
        out: set[str] = set()
        for t in tags:
            out.update(self.tag_to_ids.get(t.strip().lower(), []))
        return sorted(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.tag_index.v0",
            "tag_to_ids": {k: list(v) for k, v in self.tag_to_ids.items()},
            "id_to_tags": dict(self.id_to_tags),
        }
