"""Neural visual textbook curriculum v0: ordered lessons with independent tests.

Structures training focus areas; does not auto-train. Mastery tooling can consume lesson ids.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Lesson:
    id: str
    title: str
    level: str  # foundational | intermediate | advanced | frontier
    objectives: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    prerequisites: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CURRICULUM: list[Lesson] = [
    Lesson(
        "geom_01",
        "Shapes and perspective",
        "foundational",
        ["vanishing points", "proportions"],
        ["draw_box_perspective"],
    ),
    Lesson("mat_01", "Materials and light", "foundational", ["diffuse", "specular"], ["render_sphere_materials"]),
    Lesson("anat_01", "Basic anatomy", "intermediate", ["limb ratios", "hand topology"], ["hand_joint_check"]),
    Lesson("comp_01", "Composition", "intermediate", ["balance", "negative space"], ["rule_of_thirds_score"]),
    Lesson("story_01", "Visual storytelling", "advanced", ["subtext", "motif"], ["emotion_blind_pref"]),
    Lesson("cross_01", "Cross-modal causality", "frontier", ["shared events"], ["glass_drop_av_sync"]),
]


def curriculum_manifest() -> dict[str, Any]:
    return {"schema": "sdx.curriculum.v0", "lessons": [L.to_dict() for L in DEFAULT_CURRICULUM]}


def next_lessons(completed: set[str]) -> list[Lesson]:
    out = []
    for L in DEFAULT_CURRICULUM:
        if L.id in completed:
            continue
        if all(p in completed for p in L.prerequisites):
            out.append(L)
    return out
