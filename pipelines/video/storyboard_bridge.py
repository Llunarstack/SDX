"""Storyboard → Timeline bridge: map shot cards into ``utils.world.timeline`` events.

Deterministic packing of shot list entries onto a Timeline; does not render video.
Uses causal ``Event.offset`` / ``after`` joins (v1 Timeline contract).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from utils.world.timeline import Event, Timeline

from pipelines.video.shot_list import Shot, ShotList


@dataclass
class BridgeReport:
    events_added: int
    duration_s: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "events_added": self.events_added,
            "duration_s": self.duration_s,
            "details": dict(self.details),
        }


def shots_to_timeline(
    shots: ShotList | list[Shot],
    *,
    fps: float | Fraction = 24,
    default_duration_s: float = 2.0,
    sample_rate: int = 48000,
) -> tuple[Timeline, BridgeReport]:
    """Build a Timeline with one Event per shot, chained via ``after``."""
    seq = shots.shots if isinstance(shots, ShotList) else list(shots)
    events: list[Event] = []
    prev: str | None = None
    total = 0.0
    for i, shot in enumerate(seq):
        dur = float(getattr(shot, "duration_s", 0) or 0) or default_duration_s
        sid = str(getattr(shot, "id", f"shot_{i}"))
        eid = f"sb_{sid}"
        label = str(getattr(shot, "description", "") or sid)
        if prev is None:
            offset = Fraction(0)
        else:
            prev_shot = seq[i - 1]
            prev_dur = float(getattr(prev_shot, "duration_s", 0) or 0) or default_duration_s
            offset = Fraction(str(prev_dur)).limit_denominator(1000)
        events.append(
            Event(
                id=eid,
                kind="shot",
                offset=offset,
                after=() if prev is None else (prev,),
                payload={
                    "shot_id": sid,
                    "description": label,
                    "index": i,
                    "duration_s": dur,
                    "size": getattr(shot, "size", ""),
                    "camera_move": getattr(shot, "camera_move", ""),
                },
            )
        )
        total += dur
        prev = eid
    tl = Timeline(events=tuple(events), fps=Fraction(fps).limit_denominator(1000), sample_rate=sample_rate)
    report = BridgeReport(
        events_added=len(events),
        duration_s=total,
        details={"fps": float(fps), "shot_count": len(events)},
    )
    return tl, report
