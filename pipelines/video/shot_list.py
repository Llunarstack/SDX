"""Autonomous film director v0: plan a shot list from a narrative objective (structured, not rendered)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Shot:
    id: str
    size: str  # ECU|CU|MS|WS|EWS
    angle: str
    description: str
    duration_s: float = 3.0
    camera_move: str = "static"
    emotion: str = ""
    audio_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShotList:
    title: str
    objective: str
    shots: list[Shot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.shotlist.v0",
            "title": self.title,
            "objective": self.objective,
            "shots": [s.to_dict() for s in self.shots],
        }


def plan_shot_list(objective: str, *, title: str = "untitled") -> ShotList:
    """Heuristic three-act micro shot list from an objective sentence."""
    o = objective.strip()
    sl = ShotList(title=title, objective=o)
    sl.shots.append(Shot("s1", "WS", "eye", f"Establish world for: {o}", 4.0, "slow_push", "orientation"))
    sl.shots.append(Shot("s2", "MS", "eye", "Introduce subject / conflict", 3.5, "static", "tension"))
    sl.shots.append(Shot("s3", "CU", "slight_low", "Emotional beat / decision", 2.5, "handheld_subtle", "intimacy"))
    sl.shots.append(
        Shot("s4", "WS", "high", "Consequence / exit", 3.0, "crane_or_static", "resolution", "fade ambience")
    )
    if any(k in o.lower() for k in ("chase", "run", "escape")):
        sl.shots.insert(2, Shot("s2b", "MS", "dutch", "Pursuit beat", 2.0, "tracking", "urgency", "footsteps"))
    return sl
