"""SDX ArtBench v0: rubric definitions for creative evaluation (no fake scores).

Provides category IDs and a JSON schema for human/agent ratings. Does not invent numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES = (
    "emotional_fidelity",
    "originality",
    "visual_storytelling",
    "artistic_intention",
    "symbolic_coherence",
    "emotional_complexity",
    "memorability",
    "artistic_restraint",
    "style_authenticity",
    "human_preference",
)


@dataclass
class ArtBenchRating:
    image_id: str
    scores: dict[str, float] = field(default_factory=dict)  # 0..1 per category
    rater: str = "human"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        errs = []
        for k, v in self.scores.items():
            if k not in CATEGORIES:
                errs.append(f"unknown category {k}")
            if not 0.0 <= float(v) <= 1.0:
                errs.append(f"score out of range for {k}")
        return errs


def empty_scorecard() -> dict[str, None]:
    return {c: None for c in CATEGORIES}
