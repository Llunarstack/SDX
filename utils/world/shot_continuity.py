"""Shot continuity checklist: carry object registry + DNA tags across storyboard beats."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pipelines.video.shot_list import Shot, ShotList

from utils.world.object_registry import ObjectRegistry


@dataclass
class ContinuityNote:
    shot_id: str
    must_keep: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContinuityReport:
    notes: list[ContinuityNote] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.continuity.v0", "notes": [n.to_dict() for n in self.notes]}


def plan_continuity(
    shots: ShotList | list[Shot],
    registry: ObjectRegistry,
    *,
    locked_labels: list[str] | None = None,
) -> ContinuityReport:
    seq = shots.shots if isinstance(shots, ShotList) else list(shots)
    locked = locked_labels or [o.label for o in registry.objects.values()]
    report = ContinuityReport()
    prev_emotion = ""
    for shot in seq:
        note = ContinuityNote(shot_id=shot.id, must_keep=list(locked))
        if prev_emotion and shot.emotion and shot.emotion != prev_emotion:
            note.warnings.append(f"emotion shift {prev_emotion} → {shot.emotion}")
        if shot.camera_move not in ("static", "", "slow_push") and locked:
            note.warnings.append("moving camera with locked identities — watch face drift")
        report.notes.append(note)
        prev_emotion = shot.emotion or prev_emotion
    return report
