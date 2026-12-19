"""Artistic intention / emotional DNA scaffolds (v0) — structured plans, not felt emotion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EmotionalDNA:
    weights: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"format": "sdxemotion", "weights": {k: round(float(v), 3) for k, v in self.weights.items()}}


@dataclass
class ArtisticIntention:
    prompt: str
    intention: str
    emotions: EmotionalDNA = field(default_factory=EmotionalDNA)
    devices: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.intention.v0",
            "prompt": self.prompt,
            "intention": self.intention,
            "emotions": self.emotions.to_dict(),
            "devices": list(self.devices),
            "avoid": list(self.avoid),
            "notes": list(self.notes),
        }


def plan_intention(prompt: str) -> ArtisticIntention:
    """Heuristic intention sketch from lexical cues."""
    p = prompt.lower()
    emo: dict[str, float] = {}
    devices: list[str] = []
    intention = "depict the scene clearly"
    if any(k in p for k in ("lonely", "alone", "empty", "abandoned")):
        emo.update({"loneliness": 0.8, "nostalgia": 0.45})
        devices += ["negative space", "small subject in large frame"]
        intention = "communicate absence and solitude"
    if any(k in p for k in ("hope", "dawn", "sunrise", "light breaking")):
        emo["hope"] = 0.7
        devices.append("emerging light")
    if any(k in p for k in ("dread", "horror", "uneasy", "liminal")):
        emo["dread"] = 0.75
        devices += ["ambiguous silhouette", "unsettling proportions"]
        intention = "withhold full information; imply threat"
    if any(k in p for k in ("tender", "intimate", "soft")):
        emo["tenderness"] = 0.7
        devices.append("soft directional light")
    if not emo:
        emo["neutral"] = 0.5
    avoid = ["generic stock composition"] if emo else []
    return ArtisticIntention(
        prompt=prompt,
        intention=intention,
        emotions=EmotionalDNA(emo),
        devices=devices,
        avoid=avoid,
        notes=["heuristic_v0"],
    )
