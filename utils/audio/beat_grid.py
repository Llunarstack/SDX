"""Beat grid markers for timeline sync from TempoMap."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from utils.audio.tempo_map import TempoMap
from utils.world.timeline import Event, Timeline


@dataclass
class BeatGrid:
    bpm: float
    n_beats: int
    offset_s: float = 0.0

    def to_timeline(self, *, fps: float = 24) -> Timeline:
        tm = TempoMap(bpm=self.bpm, offset_s=self.offset_s)
        times = tm.beat_times(self.n_beats)
        events: list[Event] = []
        prev = None
        for i, t in enumerate(times):
            eid = f"beat_{i}"
            if prev is None:
                offset = Fraction(0)
                after: tuple[str, ...] = ()
            else:
                offset = Fraction(str(times[i] - times[i - 1])).limit_denominator(1000)
                after = (prev,)
            events.append(Event(id=eid, kind="beat", offset=offset, after=after, payload={"t": t, "i": i}))
            prev = eid
        return Timeline(events=tuple(events), fps=Fraction(fps).limit_denominator(1000))
