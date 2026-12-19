"""Krita adapter — prefer ORA round-trip; live automation blocked without external CLI.

Status: **blocked-by-tool** for live scripting unless ``krita`` binary + script bridge given.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class KritaResult:
    status: str
    message: str
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "message": self.message, "artifacts": dict(self.artifacts)}


def find_krita(explicit: str | None = None) -> str | None:
    if explicit:
        p = Path(explicit)
        return str(p) if p.exists() else None
    return shutil.which("krita")


def open_ora(ora_path: str | Path, *, krita_bin: str | None = None) -> KritaResult:
    path = Path(ora_path)
    if not path.is_file():
        return KritaResult(status="error", message=f"missing {path}")
    binary = find_krita(krita_bin)
    if binary is None:
        return KritaResult(
            status="blocked-by-tool",
            message=f"Krita not found; open {path.name} manually (ORA is portable)",
            artifacts={"ora": str(path.resolve())},
        )
    # We do not auto-launch GUI apps in headless CI — report ok-path for operator.
    return KritaResult(
        status="ok",
        message=f"ready: `{binary}` `{path}` (operator launch)",
        artifacts={"ora": str(path.resolve()), "krita": binary},
    )
