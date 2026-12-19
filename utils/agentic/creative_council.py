"""Creative council scaffold: structured critique roles without claiming Muse weights.

Status: **I+T** for rubric routing; **I-U** for any neural Muse. Produces typed
advice records from heuristic checks — not a trained multi-agent product.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from PIL import Image


@dataclass
class CouncilAdvice:
    role: str
    severity: str  # info | warn | block
    message: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CouncilReport:
    advice: list[CouncilAdvice] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"advice": [a.to_dict() for a in self.advice]}


def _luma_stats(image: Image.Image) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return {
        "mean_luma": float(arr.mean()),
        "std_luma": float(arr.std()),
        "clip_hi": float((arr > 0.98).mean()),
        "clip_lo": float((arr < 0.02).mean()),
    }


def role_composition(image: Image.Image) -> CouncilAdvice:
    s = _luma_stats(image)
    if s["std_luma"] < 0.05:
        return CouncilAdvice(
            role="composition",
            severity="warn",
            message="Very flat luminance — scene may lack focal contrast",
            metrics=s,
        )
    return CouncilAdvice(
        role="composition",
        severity="info",
        message="Luminance contrast within a typical range",
        metrics=s,
    )


def role_exposure(image: Image.Image) -> CouncilAdvice:
    s = _luma_stats(image)
    if s["clip_hi"] > 0.15 or s["clip_lo"] > 0.15:
        return CouncilAdvice(
            role="exposure",
            severity="warn",
            message="Large clipped regions — check highlights/shadows",
            metrics=s,
        )
    return CouncilAdvice(
        role="exposure",
        severity="info",
        message="Clipping fraction looks moderate",
        metrics=s,
    )


def role_intent(intent: str | None) -> CouncilAdvice:
    text = (intent or "").strip()
    if not text:
        return CouncilAdvice(
            role="intent",
            severity="info",
            message="No creative intent string supplied",
        )
    if len(text) < 8:
        return CouncilAdvice(
            role="intent",
            severity="warn",
            message="Intent string is very short — consider richer direction",
            metrics={"intent_len": float(len(text))},
        )
    return CouncilAdvice(
        role="intent",
        severity="info",
        message="Intent string present",
        metrics={"intent_len": float(len(text))},
    )


def role_emotion(image: Image.Image, intent: str | None) -> CouncilAdvice:
    from utils.prompt.emotion_dna import blend_with_image, from_prompt

    dna = blend_with_image(from_prompt(intent or ""), image)
    return CouncilAdvice(
        role="emotion",
        severity="info",
        message=f"Affect primary={dna.primary}",
        metrics=dict(dna.scores),
    )


def convene(
    image: Image.Image,
    *,
    intent: str | None = None,
    roles: tuple[str, ...] = ("composition", "exposure", "intent", "emotion"),
) -> CouncilReport:
    """Run heuristic council roles. Neural Muse not invoked."""
    report = CouncilReport()
    for role in roles:
        if role == "composition":
            report.advice.append(role_composition(image))
        elif role == "exposure":
            report.advice.append(role_exposure(image))
        elif role == "intent":
            report.advice.append(role_intent(intent))
        elif role == "emotion":
            report.advice.append(role_emotion(image, intent))
        else:
            report.advice.append(
                CouncilAdvice(role=role, severity="info", message=f"unknown role skipped: {role}")
            )
    return report
