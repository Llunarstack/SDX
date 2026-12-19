"""Composable finishing chain for post-sample CPU polish."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

FinishFn = Callable[[Image.Image], Image.Image]


@dataclass
class FinishStep:
    name: str
    fn: FinishFn


@dataclass
class FinishReport:
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": list(self.steps)}


def run_chain(image: Image.Image, steps: list[FinishStep]) -> tuple[Image.Image, FinishReport]:
    out = image.convert("RGB")
    report = FinishReport()
    for step in steps:
        out = step.fn(out)
        report.steps.append(step.name)
    return out, report


def default_polish_chain(*, sharpen: float = 0.4, contrast: float = 0.3) -> list[FinishStep]:
    from utils.generation.local_contrast import local_contrast
    from utils.generation.unsharp import unsharp_mask

    return [
        FinishStep("local_contrast", lambda im: local_contrast(im, amount=contrast)),
        FinishStep("unsharp", lambda im: unsharp_mask(im, amount=sharpen)),
    ]
