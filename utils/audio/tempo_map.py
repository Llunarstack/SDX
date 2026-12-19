"""Tempo map for phoneme/shot sync: BPM → beat timestamps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TempoMap:
    bpm: float
    offset_s: float = 0.0

    def beat_times(self, n_beats: int) -> list[float]:
        if self.bpm <= 0:
            raise ValueError("bpm must be positive")
        spb = 60.0 / self.bpm
        return [self.offset_s + i * spb for i in range(n_beats)]

    def nearest_beat(self, t: float, n_beats: int = 256) -> float:
        times = self.beat_times(n_beats)
        return min(times, key=lambda x: abs(x - t))

    def quantize(self, times: list[float], n_beats: int = 256) -> list[float]:
        return [self.nearest_beat(t, n_beats=n_beats) for t in times]
