"""Shot timing helpers: fps ↔ frame index ↔ timecode for storyboard bridges."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Timecode:
    hours: int
    minutes: int
    seconds: int
    frames: int
    fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return f"{self.hours:02d}:{self.minutes:02d}:{self.seconds:02d}:{self.frames:02d}"


def frame_to_timecode(frame: int, *, fps: float = 24.0) -> Timecode:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if frame < 0:
        raise ValueError("frame must be >= 0")
    total_seconds = int(frame // fps)
    rem_frames = int(frame - total_seconds * fps)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return Timecode(hours, minutes, seconds, rem_frames, fps)


def timecode_to_frame(tc: Timecode | str, *, fps: float | None = None) -> int:
    if isinstance(tc, str):
        parts = tc.split(":")
        if len(parts) != 4:
            raise ValueError(f"expected HH:MM:SS:FF, got {tc!r}")
        h, m, s, f = (int(p) for p in parts)
        rate = float(fps if fps is not None else 24.0)
        return int(((h * 3600 + m * 60 + s) * rate) + f)
    rate = float(fps if fps is not None else tc.fps)
    return int(((tc.hours * 3600 + tc.minutes * 60 + tc.seconds) * rate) + tc.frames)


def duration_frames(seconds: float, *, fps: float = 24.0) -> int:
    return max(0, int(round(seconds * fps)))
