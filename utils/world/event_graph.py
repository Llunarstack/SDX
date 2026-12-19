"""Multimodal causal event graph v0: shared events that should drive video/audio/3D together.

Links to ``Timeline`` offsets. Payloads are structured facts (not waveforms/pixels).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

from utils.world.timeline import SCHEMA_TIMELINE, Event, Timeline


@dataclass
class CausalEvent:
    id: str
    kind: str  # impact | fracture | footsteps | speech | light_change | camera_move | custom
    time: Fraction = Fraction(0)
    subjects: list[str] = field(default_factory=list)  # object ids
    causes: list[str] = field(default_factory=list)  # other event ids
    effects: dict[str, Any] = field(default_factory=dict)  # modality hints
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["time"] = str(self.time)
        return d

    def to_timeline_event(self) -> Event:
        return Event(
            id=self.id,
            kind=self.kind,
            offset=self.time,
            after=tuple(self.causes),
            object_id=self.subjects[0] if self.subjects else None,
            payload={**self.payload, "effects": self.effects, "subjects": self.subjects},
        )


@dataclass
class EventGraph:
    events: list[CausalEvent] = field(default_factory=list)

    def add(self, event: CausalEvent) -> CausalEvent:
        self.events.append(event)
        return event

    def to_timeline(self) -> Timeline:
        return Timeline(events=tuple(e.to_timeline_event() for e in self.events))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.events.v0",
            "timeline_schema": SCHEMA_TIMELINE,
            "events": [e.to_dict() for e in self.events],
        }


def example_glass_drop() -> EventGraph:
    """Canonical cross-modal example: glass falls and breaks."""
    g = EventGraph()
    g.add(
        CausalEvent(
            id="fall_0",
            kind="impact",
            time=Fraction(0),
            subjects=["glass_1"],
            effects={"video": "trajectory", "audio": "whoosh_optional", "physics": "gravity"},
            payload={"from_height_m": 1.2},
        )
    )
    g.add(
        CausalEvent(
            id="break_0",
            kind="fracture",
            time=Fraction("1/5"),
            subjects=["glass_1"],
            causes=["fall_0"],
            effects={
                "video": "shatter_fragments",
                "audio": "glass_impact",
                "geometry": "fracture_mesh",
            },
            payload={"surface": "concrete"},
        )
    )
    return g
