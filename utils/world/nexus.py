"""Nexus: one JSON view of an existing ``.sdx`` project world. No new world schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.world.project import load_project


def nexus_document(project: str | Path) -> dict[str, Any]:
    """Shared object list, prompt and seed from a Genesis project folder."""
    proj = load_project(project)
    world = proj.world.to_dict() if hasattr(proj.world, "to_dict") else {"objects": []}
    return {
        "schema": "sdx.nexus.v0",
        "prompt": proj.prompt,
        "seed": proj.seed,
        "objects": world.get("objects", []),
        "object_count": len(world.get("objects", [])),
    }
