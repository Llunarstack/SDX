"""Exact, causal onsets for project events. No torch or media backend dependencies."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from graphlib import TopologicalSorter
from typing import Any

SCHEMA_TIMELINE = "sdx.timeline.v1"


def _rational(value: int | str | Fraction) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError("use integer seconds or a rational string such as 1/5")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid rational {value!r}") from exc


@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    offset: Fraction = Fraction(0)
    after: tuple[str, ...] = ()
    object_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.after, (tuple, list)) or not isinstance(self.payload, dict):
            raise ValueError("event requires an array of dependencies and an object payload")
        keys = (self.id, self.kind, *self.after)
        if self.object_id is not None:
            keys += (self.object_id,)
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("event ids and kind must be nonempty strings")
        object.__setattr__(self, "offset", _rational(self.offset))
        object.__setattr__(self, "after", tuple(self.after))
        if self.offset < 0 or len(set(self.after)) != len(self.after):
            raise ValueError("negative offset or duplicate predecessor")

    def to_dict(self) -> dict[str, Any]:
        return dict(
            id=self.id,
            kind=self.kind,
            offset=str(self.offset),
            after=list(self.after),
            object_id=self.object_id,
            payload=dict(self.payload),
        )


@dataclass(frozen=True)
class Timeline:
    events: tuple[Event, ...]
    fps: Fraction = Fraction(24)
    sample_rate: int = 48000
    _times: dict[str, Fraction] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "fps", _rational(self.fps))
        if self.fps <= 0 or type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("invalid frame rate or sample rate")
        nodes = {event.id: event for event in self.events}
        if len(nodes) != len(self.events):
            raise ValueError("duplicate event id")
        deps = {key: node.after for key, node in nodes.items()}
        missing = {key for row in deps.values() for key in row if key not in nodes}
        if missing:
            raise ValueError(f"unknown predecessors: {sorted(missing)}")
        times: dict[str, Fraction] = {}
        for key in TopologicalSorter(deps).static_order():
            times[key] = max((times[parent] for parent in deps[key]), default=Fraction(0)) + nodes[key].offset
        object.__setattr__(self, "_times", times)

    def at(self, key: str) -> Fraction:
        return self._times[key]

    def frame(self, key: str) -> int:
        return math.ceil(self.at(key) * self.fps)

    def sample(self, key: str) -> int:
        return math.ceil(self.at(key) * self.sample_rate)

    def shift(self, key: str, delta: Fraction) -> Timeline:
        """Change one relative onset. Recompute joins, retaining unaffected times."""
        if key not in self._times:
            raise KeyError(key)
        events = tuple(replace(e, offset=e.offset + _rational(delta)) if e.id == key else e for e in self.events)
        return replace(self, events=events)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            schema=SCHEMA_TIMELINE,
            fps=str(self.fps),
            sample_rate=self.sample_rate,
            events=[e.to_dict() for e in self.events],
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Timeline:
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_TIMELINE:
            raise ValueError("unsupported timeline schema")
        if not isinstance(data.get("events"), list):
            raise ValueError("expected timeline events")
        events = tuple(
            Event(
                row["id"],
                row["kind"],
                row.get("offset", 0),
                row.get("after", []),
                row.get("object_id"),
                row.get("payload", {}),
            )
            for row in data["events"]
        )
        return cls(events, data["fps"], data["sample_rate"])
