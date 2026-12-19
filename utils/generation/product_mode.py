"""Exact Product Mode v0: lock supplied product geometry/branding constraints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProductSpec:
    product_id: str
    name: str
    brand_colors: list[str] = field(default_factory=list)  # hex
    logo_path: str | None = None
    dimensions_mm: list[float] | None = None  # W,H,D
    forbidden_edits: list[str] = field(default_factory=lambda: ["geometry", "logo", "brand_colors"])
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def constraint_items(self) -> list[dict[str, Any]]:
        return [
            {
                "id": f"product_lock_{self.product_id}",
                "kind": "lock",
                "spec": {"target": self.product_id, "properties": list(self.forbidden_edits)},
                "required": True,
                "status": "open",
            }
        ]
