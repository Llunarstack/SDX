"""Genesis capability matrix: machine-readable status for tooling / UI."""

from __future__ import annotations

from typing import Any

# Keep in sync with docs/genesis/INVENTORY.md — high-level only.
CAPABILITIES: list[dict[str, str]] = [
    {"id": "worldir", "status": "I+T", "path": "utils/world/"},
    {"id": "typography", "status": "I+T", "path": "utils/generation/typography.py"},
    {"id": "layers", "status": "I+T", "path": "utils/generation/layers.py"},
    {"id": "ora_export", "status": "I+T", "path": "utils/generation/export_ora.py"},
    {"id": "psd_export", "status": "I+T", "path": "utils/generation/export_psd.py"},
    {"id": "photopea", "status": "Blocked", "path": "utils/tools/photopea_adapter.py"},
    {"id": "blender", "status": "I+T/Blocked", "path": "utils/tools/blender_adapter.py"},
    {"id": "audio_dit", "status": "I-U", "path": "models/audio_dit.py"},
    {"id": "diff_compiler", "status": "Exp", "path": "utils/world/diff_compiler.py"},
    {"id": "dna_bundle", "status": "I+T", "path": "utils/prompt/dna_bundle.py"},
    {"id": "trained_av", "status": "Missing", "path": ""},
]


def matrix() -> dict[str, Any]:
    return {"schema": "sdx.capability_matrix.v0", "capabilities": list(CAPABILITIES)}


def by_status(status: str) -> list[dict[str, str]]:
    return [c for c in CAPABILITIES if c["status"] == status or status in c["status"]]
