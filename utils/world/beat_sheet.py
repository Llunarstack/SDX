"""Narrative beat sheet → creative intent + shot list seeds."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pipelines.video.shot_list import Shot, ShotList

from utils.prompt.creative_intent import plan_intention


@dataclass
class Beat:
    id: str
    name: str
    summary: str
    emotion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BeatSheet:
    title: str
    beats: list[Beat] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "sdx.beat_sheet.v0", "title": self.title, "beats": [b.to_dict() for b in self.beats]}


def default_three_act(title: str, premise: str) -> BeatSheet:
    return BeatSheet(
        title=title,
        beats=[
            Beat("b1", "setup", f"Establish world for: {premise}", "orientation"),
            Beat("b2", "confrontation", "Raise stakes / obstruct desire", "tension"),
            Beat("b3", "resolution", "Payoff / irreversible change", "catharsis"),
        ],
    )


def beats_to_shot_list(sheet: BeatSheet) -> ShotList:
    sl = ShotList(title=sheet.title, objective="; ".join(b.summary for b in sheet.beats))
    sizes = ["WS", "MS", "CU"]
    for i, beat in enumerate(sheet.beats):
        sl.shots.append(
            Shot(
                id=beat.id,
                size=sizes[i % len(sizes)],
                angle="eye",
                description=beat.summary,
                duration_s=3.0 + (i % 2),
                emotion=beat.emotion,
            )
        )
    return sl


def beats_to_intent(sheet: BeatSheet) -> dict[str, Any]:
    premise = sheet.beats[0].summary if sheet.beats else sheet.title
    intent = plan_intention(premise)
    return {"beat_sheet": sheet.to_dict(), "intent": intent.to_dict()}
