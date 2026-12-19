"""Counterfactual visual learning scaffold: families of scenes with one controlled change.

Generates metadata + optional procedural RGB pairs (not a trained causal model). Use with
Blender or external renderers later; CPU synthetic pairs exist for unit tests and curriculum
prototyping.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

ChangeKind = Literal[
    "color",
    "lighting",
    "material",
    "camera",
    "scale",
    "weather",
    "count",
]


@dataclass
class CounterfactualPair:
    family_id: str
    base_id: str
    variant_id: str
    change: ChangeKind
    held_constant: list[str]
    base_meta: dict[str, Any] = field(default_factory=dict)
    variant_meta: dict[str, Any] = field(default_factory=dict)
    base_image: str | None = None
    variant_image: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _draw_scene(
    size: tuple[int, int],
    *,
    color: tuple[int, int, int],
    light: float,
    count: int,
    scale: float,
    camera_y: int,
) -> Image.Image:
    W, H = size
    bg = tuple(max(0, min(255, int(c * light))) for c in (40, 50, 70))
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    # Horizon shifts with camera_y
    horizon = max(H // 3, min(2 * H // 3, H // 2 + camera_y))
    draw.rectangle([0, horizon, W, H], fill=tuple(max(0, min(255, int(c * light))) for c in (60, 90, 50)))
    r = max(4, int(18 * scale))
    cx0 = W // (count + 1)
    for i in range(count):
        cx = cx0 * (i + 1)
        cy = horizon - r
        col = tuple(max(0, min(255, int(c * light))) for c in color)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    return img


def synthesize_family(
    out_dir: str | Path,
    family_id: str,
    *,
    change: ChangeKind = "color",
    size: tuple[int, int] = (128, 96),
    seed: int = 0,
) -> CounterfactualPair:
    """Write a base + variant PNG and a JSON sidecar describing the single controlled change."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_meta = {
        "color": (200, 60, 60),
        "light": 1.0,
        "count": 2,
        "scale": 1.0,
        "camera_y": 0,
        "material": "matte",
        "weather": "clear",
    }
    variant_meta = dict(base_meta)
    held = [k for k in ("color", "light", "count", "scale", "camera_y", "material", "weather") if k != change]

    if change == "color":
        variant_meta["color"] = (60, 60, 200)
    elif change == "lighting":
        variant_meta["light"] = 0.45
    elif change == "material":
        variant_meta["material"] = "glossy"
        # Visual proxy: brighten highlight via light bump
        variant_meta["light"] = 1.15
        held = [h for h in held if h != "light"]
    elif change == "camera":
        variant_meta["camera_y"] = -12
    elif change == "scale":
        variant_meta["scale"] = 1.6
    elif change == "weather":
        variant_meta["weather"] = "overcast"
        variant_meta["light"] = 0.7
        held = [h for h in held if h != "light"]
    elif change == "count":
        variant_meta["count"] = 3
    else:
        raise ValueError(f"unknown change {change!r}")

    base_img = _draw_scene(
        size,
        color=tuple(base_meta["color"]),  # type: ignore[arg-type]
        light=float(base_meta["light"]),
        count=int(base_meta["count"]),
        scale=float(base_meta["scale"]),
        camera_y=int(base_meta["camera_y"]),
    )
    var_img = _draw_scene(
        size,
        color=tuple(variant_meta["color"]),  # type: ignore[arg-type]
        light=float(variant_meta["light"]),
        count=int(variant_meta["count"]),
        scale=float(variant_meta["scale"]),
        camera_y=int(variant_meta["camera_y"]),
    )
    base_path = out / f"{family_id}_base.png"
    var_path = out / f"{family_id}_variant.png"
    base_img.save(base_path)
    var_img.save(var_path)
    pair = CounterfactualPair(
        family_id=family_id,
        base_id=f"{family_id}_base",
        variant_id=f"{family_id}_variant",
        change=change,
        held_constant=held,
        base_meta=base_meta,
        variant_meta=variant_meta,
        base_image=str(base_path.name),
        variant_image=str(var_path.name),
    )
    (out / f"{family_id}.json").write_text(json.dumps(pair.to_dict(), indent=2), encoding="utf-8")
    return pair


def synthesize_curriculum(
    out_dir: str | Path,
    *,
    changes: list[ChangeKind] | None = None,
    n_per_change: int = 2,
) -> list[CounterfactualPair]:
    """Write a small curriculum of counterfactual families."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kinds: list[ChangeKind] = changes or ["color", "lighting", "count", "scale", "camera"]
    pairs: list[CounterfactualPair] = []
    for kind in kinds:
        for i in range(n_per_change):
            pairs.append(synthesize_family(out, f"{kind}_{i:02d}", change=kind, seed=i))
    manifest = {"schema": "sdx.counterfactual.v0", "pairs": [p.to_dict() for p in pairs]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pairs


def load_manifest(path: str | Path) -> list[CounterfactualPair]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["pairs"] if isinstance(data, dict) and "pairs" in data else data
    return [CounterfactualPair(**{k: r[k] for k in CounterfactualPair.__dataclass_fields__ if k in r}) for r in rows]
