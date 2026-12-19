"""Emotion / affective DNA v0: map prompt keywords + image luma to affect tags."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_AFFECT = {
    "joy": ("joy", "happy", "bright", "celebrate", "smile"),
    "melancholy": ("sad", "melancholy", "lonely", "rain", "blue hour"),
    "tension": ("tense", "suspense", "danger", "chase", "dark alley"),
    "serenity": ("calm", "serene", "peaceful", "zen", "still water"),
    "awe": ("epic", "vast", "majestic", "sublime", "cosmic"),
    "intimacy": ("intimate", "close", "whisper", "portrait", "soft light"),
}


@dataclass
class EmotionDNA:
    primary: str = "neutral"
    scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def from_prompt(prompt: str) -> EmotionDNA:
    p = prompt.lower()
    scores = {k: 0.0 for k in _AFFECT}
    for label, keys in _AFFECT.items():
        for k in keys:
            if k in p:
                scores[label] += 1.0
    total = sum(scores.values()) or 1.0
    scores = {k: v / total for k, v in scores.items()}
    primary = max(scores, key=scores.get) if any(scores.values()) else "neutral"
    tags = [k for k, v in scores.items() if v > 0]
    return EmotionDNA(primary=primary, scores=scores, tags=tags, meta={"source": "prompt"})


def blend_with_image(dna: EmotionDNA, image: Image.Image) -> EmotionDNA:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    mean = float(gray.mean())
    scores = dict(dna.scores)
    if mean > 0.65:
        scores["joy"] = scores.get("joy", 0) + 0.2
        scores["serenity"] = scores.get("serenity", 0) + 0.1
    elif mean < 0.3:
        scores["melancholy"] = scores.get("melancholy", 0) + 0.2
        scores["tension"] = scores.get("tension", 0) + 0.1
    total = sum(scores.values()) or 1.0
    scores = {k: v / total for k, v in scores.items()}
    primary = max(scores, key=scores.get) if scores else dna.primary
    return EmotionDNA(
        primary=primary, scores=scores, tags=sorted({*dna.tags, primary}), meta={"source": "prompt+image"}
    )


def save_emotion_dna(dna: EmotionDNA, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "sdx.emotion_dna.v0", **dna.to_dict()}, indent=2), encoding="utf-8")
    return out
