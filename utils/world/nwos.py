"""NWOS (Neural World Operating System) session scaffold — multimodal workspace state.

Holds references to image/video/audio/3D project handles without claiming a full OS.
Serialization is JSON; media bytes stay on disk.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModalityHandle:
    modality: str  # image | video | audio | scene3d | text
    path: str
    role: str = "primary"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NWOSSession:
    id: str
    title: str = "untitled"
    handles: list[ModalityHandle] = field(default_factory=list)
    focus: str | None = None  # modality currently foregrounded
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.nwos.v0",
            "id": self.id,
            "title": self.title,
            "handles": [h.to_dict() for h in self.handles],
            "focus": self.focus,
            "created_at": self.created_at,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NWOSSession:
        handles = [
            ModalityHandle(
                modality=str(h["modality"]),
                path=str(h["path"]),
                role=str(h.get("role") or "primary"),
                meta=dict(h.get("meta") or {}),
            )
            for h in (d.get("handles") or [])
        ]
        return cls(
            id=str(d["id"]),
            title=str(d.get("title") or "untitled"),
            handles=handles,
            focus=d.get("focus"),
            created_at=float(d.get("created_at") or time.time()),
            meta=dict(d.get("meta") or {}),
        )

    def attach(self, modality: str, path: str | Path, *, role: str = "primary", **meta: Any) -> ModalityHandle:
        h = ModalityHandle(modality=modality, path=str(path), role=role, meta=dict(meta))
        self.handles.append(h)
        if self.focus is None:
            self.focus = modality
        return h

    def by_modality(self, modality: str) -> list[ModalityHandle]:
        return [h for h in self.handles if h.modality == modality]


def save_session(session: NWOSSession, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(session.to_dict(), indent=2), encoding="utf-8")
    return out


def load_session(path: str | Path) -> NWOSSession:
    return NWOSSession.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
