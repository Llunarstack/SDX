"""3D level-of-detail helpers v0: choose mesh budget from distance / screen fraction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LODChoice:
    level: int
    max_tris: int
    reason: str


def choose_lod(*, distance_m: float, screen_fraction: float, hero: bool = False) -> LODChoice:
    if hero or screen_fraction > 0.35:
        return LODChoice(0, 80_000, "hero/close")
    if distance_m < 5 or screen_fraction > 0.15:
        return LODChoice(1, 25_000, "near")
    if distance_m < 20 or screen_fraction > 0.05:
        return LODChoice(2, 8_000, "mid")
    return LODChoice(3, 1_500, "far/impostor")
