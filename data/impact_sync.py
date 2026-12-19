"""Paired impact tracks for an offline synchrony test. No media downloads or file inputs."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from pipelines.impact import Drop, simulate

FPS = 30
RATE = 16_000
TICKS = 3_000
OFFSETS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Family:
    height_mm: int
    material: str
    release_tick: int
    offset_ticks: int

    def drop(self, later: bool) -> Drop:
        return Drop(
            height_m=self.height_mm / 1000,
            material=self.material,
            release=Fraction(self.release_tick + (self.offset_ticks if later else 0), TICKS),
            fps=Fraction(FPS),
            sample_rate=RATE,
        )


def families(size: int, *, train: bool, seed: int) -> list[Family]:
    """Hold out all drops of 1.8 m or more. Balance materials within each shift."""
    if type(size) is not int or not 8 <= size <= 256 or size % 8:
        raise ValueError("split size must be a multiple of 8 between 8 and 256 families")
    rng = np.random.default_rng([seed, int(train)])
    heights = np.arange(200, 1800) if train else np.arange(1800, 2501)
    rows = []
    for i, height in enumerate(rng.choice(heights, size, replace=False)):
        shift = OFFSETS[i % len(OFFSETS)] * TICKS // FPS
        material = ("wood", "steel")[i // len(OFFSETS) % 2]
        latest_tick = TICKS // 2 - shift
        rows.append(Family(int(height), material, int(rng.integers(latest_tick + 1)), shift))
    return rows


def tracks(heights: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """Return normalized contact acceleration and RMS rise [2, 60] at frame starts."""
    h, x = np.asarray(heights, dtype=np.float64), np.asarray(audio, dtype=np.float64)
    if h.shape != (2 * FPS,) or x.shape != (2 * RATE,) or not np.isfinite(h).all() or not np.isfinite(x).all():
        raise ValueError("expected two finite seconds of heights at 30 Hz and mono audio at 16 kHz")
    # Center the second difference at the motion sample. This is an offline feature.
    acceleration = np.diff(h, n=2, prepend=h[0], append=h[-1])
    # Each sample n falls into frame ceil(n * FPS / RATE), without cumulative rounding.
    end = np.arange(h.size) * RATE // FPS + 1
    begin = np.r_[0, end[:-1]]
    rms = np.sqrt(np.add.reduceat(x[: end[-1]] ** 2, begin) / (end - begin))
    features = np.maximum(0.0, np.stack([acceleration, np.diff(rms, prepend=0.0)]))
    return (features / np.maximum(1e-12, features.max(axis=1, keepdims=True))).astype(np.float32)


@dataclass
class Pairs:
    recipes: list[Family]
    features: np.ndarray  # [4 * families, 2, 60]
    aligned: np.ndarray  # [4 * families]
    frame_match: np.ndarray  # [4 * families]
    ballistic: np.ndarray  # [4 * families]


def _baselines(h: np.ndarray, x: np.ndarray) -> tuple[bool, bool]:
    """Only for clean simulated tracks with a hard stop and a single sound onset."""
    contact = np.flatnonzero(h <= 0)
    onset = np.flatnonzero(np.abs(x) > 0.01 * np.max(np.abs(x)))
    if not contact.size or contact[0] < 3 or not onset.size:
        raise ValueError("expected a ground contact and audible impact in every simulated drop")
    frame = int(contact[0])
    frame_match = frame == (int(onset[0]) * FPS + RATE - 1) // RATE
    # Fit constant acceleration to the last three airborne samples. Use only the observed signals.
    h0, h1, h2 = h[frame - 3 : frame]
    a = h2 - 2 * h1 + h0
    v = h2 - h1 + 0.5 * a
    # Positive root of h2 + v*dt + 0.5*a*dt² = 0, in frames from the last airborne sample.
    dt = 2 * h2 / (np.sqrt(v * v - 2 * a * h2) - v)
    ballistic = abs(frame - 1 + dt - onset[0] * FPS / RATE) <= 0.125
    return frame_match, bool(ballistic)


def generate(recipes: list[Family]) -> Pairs:
    """For every pair A,B make AA, AB, BB, BA. Neither stream alone can predict the label."""
    features, aligned, frame_match, ballistic = [], [], [], []
    for recipe in recipes:
        a, b = simulate(recipe.drop(False)), simulate(recipe.drop(True))
        if b.timeline.at("impact") - a.timeline.at("impact") != Fraction(recipe.offset_ticks, TICKS):
            raise ValueError("retiming a drop must shift contact by the same duration")
        for motion, sound in ((a, a), (a, b), (b, b), (b, a)):
            h, x = np.asarray(motion.heights), np.asarray(sound.audio)
            features.append(tracks(h, x))
            aligned.append(motion.timeline.at("impact") == sound.timeline.at("impact"))
            coarse, precise = _baselines(h, x)
            frame_match.append(coarse)
            ballistic.append(precise)
    return Pairs(recipes, np.stack(features), np.array(aligned), np.array(frame_match), np.array(ballistic))
