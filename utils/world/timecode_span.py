"""Inclusive frame spans with duration helpers (edit lists)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from utils.world.shot_timing import duration_frames, frame_to_timecode


@dataclass
class FrameSpan:
    start: int
    end: int  # inclusive
    fps: float = 24.0

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("end must be >= start")
        if self.start < 0:
            raise ValueError("start must be >= 0")

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["length"] = self.length
        d["start_tc"] = str(frame_to_timecode(self.start, fps=self.fps))
        d["end_tc"] = str(frame_to_timecode(self.end, fps=self.fps))
        return d


def span_from_seconds(start_sec: float, end_sec: float, *, fps: float = 24.0) -> FrameSpan:
    if end_sec < start_sec:
        raise ValueError("end_sec must be >= start_sec")
    start = duration_frames(start_sec, fps=fps)
    end = max(start, duration_frames(end_sec, fps=fps) - 1)
    return FrameSpan(start=start, end=end, fps=fps)
