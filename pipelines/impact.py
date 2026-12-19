"""A two-second, no-bounce impact fixture for cross-modal experiments (SI units)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from utils.world.timeline import Event, Timeline

GRAVITY = 9.81
RADIUS = 0.16
DURATION = 2
MODES = {"wood": (196, 19), "steel": (659, 7)}  # fundamental Hz, decay 1/s
PARTIAL = (2.63, 0.45)  # second mode: frequency ratio to the fundamental, relative amplitude


@dataclass(frozen=True)
class Drop:
    height_m: float = 1.8
    release: Fraction = Fraction(1, 4)
    material: str = "wood"
    fps: Fraction = Fraction(30)
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if not isinstance(self.release, Fraction) or not 0 <= self.release <= Fraction(1, 2):
            raise ValueError("release must be a fraction in [0, 1/2]")
        if not isinstance(self.fps, (Fraction, int)) or not 12 <= self.fps <= 120:
            raise ValueError("expected 12 to 120 fps")
        if type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 96000:
            raise ValueError("expected 8000 to 96000 samples/s")
        if self.material not in ("wood", "steel") or not 0.2 <= self.height_m <= 2.5:
            raise ValueError("expected wood or steel, height 0.2 to 2.5 metres")


@dataclass(frozen=True)
class Clip:
    timeline: Timeline
    heights: np.ndarray
    audio: np.ndarray


def ring(out: np.ndarray, start: int, sr: int, material: str, speed: float) -> None:
    """Add one impact's damped modes from ``start``; louder with speed. Illustrative, not calibrated."""
    t = np.arange(len(out) - start, dtype=np.float64) / sr
    freq, decay = MODES[material]
    ratio, weight = PARTIAL
    modes = np.cos(2 * math.pi * freq * t) + weight * np.cos(2 * math.pi * ratio * freq * t)
    out[start:] += (0.075 * speed) * modes * np.exp(-decay * t)


def simulate(drop: Drop) -> Clip:
    """Integrate analytically. Quantize flight time once to the nearest microsecond."""
    flight = Fraction(round(1_000_000 * math.sqrt(2 * drop.height_m / GRAVITY)), 1_000_000)
    speed = math.sqrt(2 * GRAVITY * drop.height_m)
    events = (
        Event("release", "release", drop.release, object_id="ball", payload={"height_m": drop.height_m}),
        Event("impact", "collision", flight, ("release",), "ball", {"speed_m_s": speed}),
        Event("contact", "rest", after=("impact",), object_id="ball"),
        Event("sound", "sfx", after=("impact",), object_id="ball", payload={"material": drop.material}),
    )
    clock = Timeline(events, drop.fps, drop.sample_rate)
    times = np.arange(math.ceil(DURATION * clock.fps)) / float(clock.fps)
    elapsed = np.maximum(0, times - float(clock.at("release")))
    heights = np.maximum(0, drop.height_m - 0.5 * GRAVITY * elapsed**2)
    heights[clock.frame("contact") :] = 0
    audio = np.zeros(DURATION * clock.sample_rate, dtype=np.float32)
    ring(audio, clock.sample("sound"), clock.sample_rate, drop.material, speed)
    return Clip(clock, heights, audio)
