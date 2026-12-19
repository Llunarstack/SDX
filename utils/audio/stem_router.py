"""Audio stem router v0: map Acoustic DNA / event kinds to stem slots.

Scaffold for future AudioDiT multi-stem rendering — no waveforms generated here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

STEM_SLOTS = ("dialogue", "music", "ambience", "foley", "sfx")


@dataclass
class StemAssignment:
    slot: str
    source: str
    gain_db: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StemPlan:
    assignments: list[StemAssignment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.stem_plan.v0", "assignments": [a.to_dict() for a in self.assignments]}


def route_stems(
    *,
    has_dialogue: bool = False,
    has_music: bool = False,
    ambience_tag: str | None = None,
    foley_events: list[str] | None = None,
    sfx_events: list[str] | None = None,
) -> StemPlan:
    plan = StemPlan()
    if has_dialogue:
        plan.assignments.append(StemAssignment("dialogue", "tts_or_take", 0.0))
    if has_music:
        plan.assignments.append(StemAssignment("music", "score_bed", -3.0))
    if ambience_tag:
        plan.assignments.append(StemAssignment("ambience", ambience_tag, -6.0, meta={"tag": ambience_tag}))
    for ev in foley_events or []:
        plan.assignments.append(StemAssignment("foley", ev, -2.0))
    for ev in sfx_events or []:
        plan.assignments.append(StemAssignment("sfx", ev, 0.0))
    return plan


def validate_plan(plan: StemPlan) -> list[str]:
    errs = []
    for a in plan.assignments:
        if a.slot not in STEM_SLOTS:
            errs.append(f"unknown slot {a.slot}")
    return errs
