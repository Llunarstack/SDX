"""Invisible / off-screen cause reasoning v0: store hypothesized off-camera entities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OffscreenCause:
    id: str
    kind: str  # light | object | window | reflector | character
    evidence: str
    hypothesized: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OffscreenWorld:
    causes: list[OffscreenCause] = field(default_factory=list)

    def add(self, cause: OffscreenCause) -> None:
        self.causes.append(cause)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.offscreen.v0", "causes": [c.to_dict() for c in self.causes]}


def infer_from_prompt(prompt: str) -> OffscreenWorld:
    """Cheap lexical hypotheses — not vision. E.g. 'silhouette' → backlight off-camera."""
    p = prompt.lower()
    w = OffscreenWorld()
    if any(k in p for k in ("silhouette", "backlit", "rim light", "contre-jour")):
        w.add(
            OffscreenCause(
                "light_behind_camera_or_subject",
                "light",
                "prompt suggests strong backlight",
                {"direction": "behind_subject"},
                0.7,
            )
        )
    if "mirror" in p or "reflection of" in p:
        w.add(OffscreenCause("reflected_subject", "reflector", "mirror/reflection language", {}, 0.65))
    if "looking off" in p or "gazing out" in p or "looking away" in p:
        w.add(OffscreenCause("gaze_target", "character", "gaze directed off-frame", {}, 0.55))
    if "shadow of" in p:
        w.add(OffscreenCause("shadow_caster", "object", "explicit shadow-of language", {}, 0.6))
    return w
