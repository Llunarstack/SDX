"""Visual Compiler v0: Blueprint / hard-prompt plans → WorldIR + Visual Proof checklist.

Not a differentiable compiler. It builds an explicit requirement graph from existing
Blueprint / realism planners so generation and post-ops can verify counts, text, and
relations instead of only scoring aesthetics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from utils.world.schema import SCHEMA_WORLD_V0, WorldObject, WorldState


@dataclass
class ProofItem:
    id: str
    requirement: str
    kind: str  # count | object | text | relation | style | lighting | camera
    status: str = "pending"  # pending | verified | failed | uncertain | skipped
    evidence: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualProof:
    prompt: str
    items: list[ProofItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_WORLD_V0,
            "prompt": self.prompt,
            "items": [i.to_dict() for i in self.items],
            "notes": list(self.notes),
            "summary": self.summary(),
        }

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for i in self.items:
            counts[i.status] = counts.get(i.status, 0) + 1
        return counts


def world_from_blueprint(
    bp: dict[str, Any],
    *,
    width: int = 0,
    height: int = 0,
) -> tuple[WorldState, VisualProof]:
    """Convert a Blueprint JSON (from ``plan_blueprint``) into WorldIR + proof items."""
    if not isinstance(bp, dict):
        raise TypeError("blueprint must be a dict")
    prompt = str(bp.get("prompt") or "")
    objects: list[WorldObject] = []
    proof = VisualProof(prompt=prompt)

    w = int(width or bp.get("width") or 0)
    h = int(height or bp.get("height") or 0)

    for i, obj in enumerate(bp.get("objects") or []):
        if not isinstance(obj, dict):
            continue
        oid = str(obj.get("id") or f"obj_{i:03d}")
        noun = str(obj.get("noun") or obj.get("phrase") or "object")
        count = obj.get("count")
        bbox = None
        box = obj.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4 and w > 0 and h > 0:
            x0, y0, x1, y1 = (float(v) for v in box)
            # Blueprint boxes are normalized 0..1 when from layouts
            if max(x0, y0, x1, y1) <= 1.0 + 1e-6:
                bbox = [int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)]
            else:
                bbox = [int(x0), int(y0), int(x1), int(y1)]
        attrs = [str(a) for a in (obj.get("attributes") or [])]
        objects.append(
            WorldObject(
                id=oid,
                semantic_class="subject",
                label=noun,
                bbox=bbox,
                material_tags=attrs,
                meta={
                    "phrase": obj.get("phrase"),
                    "count": count,
                    "blueprint": True,
                },
            )
        )
        proof.items.append(
            ProofItem(
                id=f"obj:{oid}",
                requirement=f"include {obj.get('phrase') or noun}",
                kind="object",
                status="pending",
                evidence={"object_id": oid, "label": noun},
            )
        )
        if count is not None and int(count) >= 1:
            proof.items.append(
                ProofItem(
                    id=f"count:{oid}",
                    requirement=f"exactly {int(count)} × {noun}",
                    kind="count",
                    status="pending",
                    evidence={"object_id": oid, "expected": int(count)},
                    weight=1.2,
                )
            )
        for a in attrs:
            proof.items.append(
                ProofItem(
                    id=f"attr:{oid}:{a}",
                    requirement=f"{noun} is {a}",
                    kind="object",
                    status="pending",
                    evidence={"object_id": oid, "attribute": a},
                    weight=0.8,
                )
            )

    for j, rel in enumerate(bp.get("relations") or []):
        if not isinstance(rel, dict):
            continue
        proof.items.append(
            ProofItem(
                id=f"rel:{j}",
                requirement=f"{rel.get('subject')} {rel.get('relation')} {rel.get('object')}",
                kind="relation",
                status="pending",
                evidence=dict(rel),
            )
        )

    for t in bp.get("text") or []:
        s = str(t).strip()
        if not s:
            continue
        proof.items.append(
            ProofItem(
                id=f"text:{s[:40]}",
                requirement=f'text that says "{s}"',
                kind="text",
                status="pending",
                evidence={"expected_text": s},
                weight=1.5,
            )
        )

    style = bp.get("style") or {}
    if style.get("medium"):
        proof.items.append(
            ProofItem(
                id="style:medium",
                requirement=f"medium={style.get('medium')}",
                kind="style",
                status="pending",
                evidence=dict(style),
                weight=0.5,
            )
        )
    lighting = bp.get("lighting") or {}
    if lighting.get("key_side") or lighting.get("time_of_day"):
        proof.items.append(
            ProofItem(
                id="lighting",
                requirement="lighting matches plan",
                kind="lighting",
                status="pending",
                evidence=dict(lighting),
                weight=0.5,
            )
        )
    camera = bp.get("camera") or {}
    if camera.get("shot") or camera.get("focal_mm"):
        proof.items.append(
            ProofItem(
                id="camera",
                requirement="camera matches plan",
                kind="camera",
                status="pending",
                evidence=dict(camera),
                weight=0.4,
            )
        )

    for a in bp.get("assumptions") or []:
        proof.notes.append(f"assumption: {a}")
    for q in bp.get("questions") or []:
        if isinstance(q, dict) and q.get("answer") is None and q.get("default") is None:
            proof.notes.append(f"unanswered question: {q.get('prompt') or q.get('id')}")

    return WorldState(objects=objects), proof


def world_from_prompt(
    prompt: str, *, negative: str = "", width: int = 0, height: int = 0
) -> tuple[WorldState, VisualProof]:
    """Plan a blueprint from a prompt, then compile WorldIR + proof."""
    from utils.prompt.blueprint import plan_blueprint

    bp = plan_blueprint(prompt, negative, width=width, height=height)
    return world_from_blueprint(bp, width=width, height=height)


def evaluate_proof(
    proof: VisualProof,
    *,
    detected_labels: list[str] | None = None,
    detected_counts: dict[str, int] | None = None,
    ocr_results: dict[str, dict[str, Any]] | None = None,
) -> VisualProof:
    """Update proof item statuses from available detectors (honest: uncertain when no evidence)."""
    labels = {s.lower() for s in (detected_labels or [])}
    counts = {k.lower(): int(v) for k, v in (detected_counts or {}).items()}
    ocr = ocr_results or {}

    for item in proof.items:
        if item.kind == "object":
            label = str(item.evidence.get("label") or "").lower()
            attr = str(item.evidence.get("attribute") or "").lower()
            if attr:
                # Attribute checks need vision critics; mark uncertain without a dedicated detector
                item.status = "uncertain"
                item.evidence["reason"] = "attribute detector not wired"
            elif not labels:
                item.status = "uncertain"
                item.evidence["reason"] = "no detections"
            elif label and any(label in L or L in label for L in labels):
                item.status = "verified"
            else:
                item.status = "failed"
        elif item.kind == "count":
            label = str(item.evidence.get("object_id") or "").split("_")[0].lower()
            # Prefer noun from requirement tail
            noun = label
            req = item.requirement.lower()
            if "×" in req:
                noun = req.split("×", 1)[-1].strip()
            expected = int(item.evidence.get("expected") or 0)
            if noun not in counts and not counts:
                item.status = "uncertain"
                item.evidence["reason"] = "no count detections"
            elif counts.get(noun, counts.get(label, -1)) == expected:
                item.status = "verified"
            elif noun in counts or label in counts:
                item.status = "failed"
                item.evidence["observed"] = counts.get(noun, counts.get(label))
            else:
                item.status = "uncertain"
        elif item.kind == "text":
            expected = str(item.evidence.get("expected_text") or "")
            hit = ocr.get(expected) or ocr.get(expected.lower())
            if not hit:
                item.status = "uncertain"
                item.evidence["reason"] = "OCR not run"
            elif hit.get("ok"):
                item.status = "verified"
                item.evidence["ocr"] = hit
            else:
                item.status = "failed"
                item.evidence["ocr"] = hit
        elif item.kind in ("relation", "style", "lighting", "camera"):
            item.status = "uncertain"
            item.evidence["reason"] = f"{item.kind} auto-verify not implemented"
        else:
            item.status = "skipped"
    return proof
