"""Photopea live automation adapter — blocked until a browser/CDP bridge is wired.

Status: **blocked-by-tool**. Documents the intended API and returns structured
``blocked-by-tool`` results so callers can fall back to ORA/PSD disk export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PhotopeaResult:
    status: str  # ok | blocked-by-tool | error
    message: str
    artifacts: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "artifacts": dict(self.artifacts),
            "details": dict(self.details),
        }


PHOTOPEA_URL = "https://www.photopea.com/"


def open_project(
    project_path: str | Path,
    *,
    browser_bridge: Any | None = None,
) -> PhotopeaResult:
    """Open a local .ora/.psd/.sdx in Photopea via an optional browser bridge.

    Without ``browser_bridge``, returns blocked-by-tool (no silent fake success).
    """
    path = Path(project_path)
    if not path.exists():
        return PhotopeaResult(status="error", message=f"project not found: {path}")
    if browser_bridge is None:
        return PhotopeaResult(
            status="blocked-by-tool",
            message=(
                "Photopea live automation requires a browser/CDP bridge; "
                f"export {path.name} and open manually at {PHOTOPEA_URL}"
            ),
            details={"url": PHOTOPEA_URL, "local_path": str(path.resolve())},
        )
    try:
        browser_bridge.open(PHOTOPEA_URL)
        browser_bridge.load_file(str(path.resolve()))
        return PhotopeaResult(
            status="ok",
            message="opened in Photopea via bridge",
            artifacts={"path": str(path.resolve())},
        )
    except Exception as exc:  # noqa: BLE001 — bridge is opaque
        return PhotopeaResult(status="error", message=str(exc))


def apply_script(
    script: str,
    *,
    browser_bridge: Any | None = None,
) -> PhotopeaResult:
    """Run a Photopea scripting API string. Blocked without a bridge."""
    if browser_bridge is None:
        return PhotopeaResult(
            status="blocked-by-tool",
            message="Photopea scripting requires a browser/CDP bridge",
            details={"script_preview": script[:200]},
        )
    try:
        browser_bridge.eval_photopea(script)
        return PhotopeaResult(status="ok", message="script applied")
    except Exception as exc:  # noqa: BLE001
        return PhotopeaResult(status="error", message=str(exc))
