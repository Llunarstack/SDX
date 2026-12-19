"""Artistic intention scaffolds and a versioned Creative Intent Graph.

``plan_intention`` is the v0 lexical sketch. ``build_intent_graph`` is the v1 typed graph that
Director / sample / Genesis CLI share: explicit prompt text, inferred emotion devices, forbidden
negatives, and unresolved slots for decisions the user did not make. It does not ask questions
and it does not claim the model understood the scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SlotStatus = Literal["explicit", "inferred", "delegated", "unresolved"]
ConstraintKind = Literal["hard", "soft", "none"]

INTENT_SLOTS = (
    "subjects",
    "identity",
    "pose",
    "expression",
    "clothing",
    "materials",
    "environment",
    "camera",
    "composition",
    "lighting",
    "palette",
    "medium",
    "style",
    "emotion",
    "narrative",
    "restrictions",
    "references",
    "freedom",
)

_SLOT_CUES: dict[str, tuple[str, ...]] = {
    "camera": ("close-up", "closeup", "wide shot", "aerial", "overhead", "low angle", "dutch", "pov", "macro"),
    "lighting": ("dawn", "dusk", "sunset", "backlit", "rim light", "neon", "candle", "overcast", "golden hour"),
    "palette": ("monochrome", "pastel", "teal and orange", "muted", "high contrast"),
    "medium": ("oil painting", "watercolor", "watercolour", "photograph", "photo", "anime", "pixel art", "ink"),
    "style": ("cinematic", "minimalist", "baroque", "noir", "surreal"),
    "pose": ("sitting", "standing", "running", "kneeling", "lying"),
    "environment": ("forest", "kitchen", "street", "desert", "studio", "interior", "underwater"),
}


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


@dataclass
class IntentSlot:
    """One typed decision in a Creative Intent Graph."""

    name: str
    value: Any
    status: SlotStatus
    constraint: ConstraintKind = "none"
    confidence: float = 0.0
    provenance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "status": self.status,
            "constraint": self.constraint,
            "confidence": round(float(self.confidence), 3),
            "provenance": self.provenance,
        }


@dataclass
class CreativeIntentGraph:
    """Versioned intent shared by Genesis CLI and ``sample.py --write-intent``."""

    prompt: str
    slots: list[IntentSlot] = field(default_factory=list)
    intention: ArtisticIntention | None = None
    revision: int = 0

    def unresolved(self) -> list[str]:
        return [s.name for s in self.slots if s.status == "unresolved"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sdx.creative_intent.v1",
            "revision": int(self.revision),
            "prompt": self.prompt,
            "intention": None if self.intention is None else self.intention.to_dict(),
            "slots": [s.to_dict() for s in self.slots],
            "unresolved": self.unresolved(),
            "questions": intent_questions(self),
            "notes": [
                "heuristic_v1",
                "unresolved slots are decisions the prompt did not settle",
                "questions are optional; Quick Generate does not wait for answers",
                "this graph is not a learned scene understanding",
            ],
        }


def _cue_hits(prompt_l: str, cues: tuple[str, ...]) -> list[str]:
    return [c for c in cues if c in prompt_l]


_SLOT_QUESTIONS = {
    "identity": "Whose identity should stay fixed?",
    "pose": "What pose should the subject hold?",
    "expression": "What expression should the subject show?",
    "clothing": "What clothing or covering is required?",
    "materials": "Which materials must be visible?",
    "environment": "Where does the scene take place?",
    "camera": "What camera framing should this use?",
    "composition": "How should the frame be composed?",
    "lighting": "What lighting should the scene use?",
    "palette": "What color palette should dominate?",
    "medium": "What medium should the image look like?",
    "style": "What style should the image follow?",
    "narrative": "What is happening in the scene?",
    "restrictions": "What must not appear?",
    "references": "Which reference images should constrain this?",
}


def intent_questions(graph: CreativeIntentGraph) -> list[dict[str, str]]:
    """Optional questions for unresolved slots. Callers must not block Quick Generate on answers."""
    questions = []
    for name in graph.unresolved():
        text = _SLOT_QUESTIONS.get(name)
        if text:
            questions.append({"slot": name, "question": text})
    return questions


def _slot_phrases(slot: IntentSlot) -> list[str]:
    if slot.status not in {"explicit", "inferred"} or slot.value in (None, "", [], {}):
        return []
    if slot.name in {"subjects", "emotion", "freedom", "restrictions", "references"}:
        return []
    if isinstance(slot.value, str):
        return [slot.value]
    if isinstance(slot.value, (list, tuple)):
        return [str(v) for v in slot.value if str(v).strip()]
    return []


def apply_intent_graph(
    prompt: str,
    negative_prompt: str,
    graph: CreativeIntentGraph,
) -> tuple[str, str]:
    """Consume a v1 graph as prompt text. This is Muse/Director text conditioning, not DiT understanding."""
    base = (prompt or "").strip()
    additions: list[str] = []
    if graph.intention is not None:
        additions.extend(d for d in graph.intention.devices if d and d.lower() not in base.lower())
    for slot in graph.slots:
        for phrase in _slot_phrases(slot):
            if phrase.lower() not in base.lower() and phrase not in additions:
                additions.append(phrase)
    applied = f"{base}, {', '.join(additions)}" if additions else base
    negative = (negative_prompt or "").strip()
    restrictions = next((s for s in graph.slots if s.name == "restrictions"), None)
    if restrictions is not None and restrictions.status == "explicit" and restrictions.value:
        extra = str(restrictions.value).strip()
        if extra and extra.lower() not in negative.lower():
            negative = f"{negative}, {extra}" if negative else extra
    if graph.intention is not None:
        for item in graph.intention.avoid:
            if item and item.lower() not in negative.lower():
                negative = f"{negative}, {item}" if negative else item
    return applied, negative


def graph_from_dict(data: dict[str, Any]) -> CreativeIntentGraph:
    """Load a previously written ``sdx.creative_intent.v1`` document."""
    if str(data.get("schema") or "") != "sdx.creative_intent.v1":
        raise ValueError("intent JSON must use schema sdx.creative_intent.v1")
    slots = []
    for raw in data.get("slots") or []:
        if not isinstance(raw, dict) or not raw.get("name"):
            continue
        slots.append(
            IntentSlot(
                name=str(raw["name"]),
                value=raw.get("value"),
                status=str(raw.get("status") or "unresolved"),  # type: ignore[arg-type]
                constraint=str(raw.get("constraint") or "none"),  # type: ignore[arg-type]
                confidence=float(raw.get("confidence") or 0.0),
                provenance=str(raw.get("provenance") or ""),
            )
        )
    intention = None
    raw_intention = data.get("intention")
    if isinstance(raw_intention, dict):
        emo = raw_intention.get("emotions") or {}
        weights = emo.get("weights") if isinstance(emo, dict) else {}
        intention = ArtisticIntention(
            prompt=str(raw_intention.get("prompt") or data.get("prompt") or ""),
            intention=str(raw_intention.get("intention") or ""),
            emotions=EmotionalDNA({str(k): float(v) for k, v in (weights or {}).items()}),
            devices=[str(x) for x in (raw_intention.get("devices") or [])],
            avoid=[str(x) for x in (raw_intention.get("avoid") or [])],
            notes=[str(x) for x in (raw_intention.get("notes") or [])],
        )
    return CreativeIntentGraph(
        prompt=str(data.get("prompt") or ""),
        slots=slots,
        intention=intention,
        revision=int(data.get("revision") or 0),
    )


def load_intent_graph(path: str) -> CreativeIntentGraph:
    import json
    from pathlib import Path

    return graph_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_intent_graph(
    prompt: str,
    *,
    negative_prompt: str = "",
    references: list[str] | None = None,
) -> CreativeIntentGraph:
    """Build a v1 intent graph from the user prompt. Quick Generate stays prompt-only."""
    text = (prompt or "").strip()
    prompt_l = text.lower()
    intention = plan_intention(text)
    refs = [r.strip() for r in (references or []) if r and str(r).strip()]
    slots: list[IntentSlot] = [
        IntentSlot("subjects", text, "explicit", "hard", 1.0, "user_prompt"),
        IntentSlot(
            "emotion",
            intention.emotions.to_dict(),
            "inferred",
            "soft",
            0.4,
            "plan_intention_v0",
        ),
        IntentSlot(
            "freedom",
            {"devices": list(intention.devices), "intention": intention.intention},
            "inferred",
            "soft",
            0.35,
            "plan_intention_v0",
        ),
    ]
    neg = (negative_prompt or "").strip()
    if neg:
        slots.append(IntentSlot("restrictions", neg, "explicit", "hard", 1.0, "negative_prompt"))
    else:
        slots.append(IntentSlot("restrictions", None, "unresolved", "none", 0.0, "not_specified"))
    if refs:
        slots.append(IntentSlot("references", refs, "explicit", "soft", 1.0, "reference_paths"))
    else:
        slots.append(IntentSlot("references", [], "unresolved", "none", 0.0, "not_specified"))

    filled = {s.name for s in slots}
    for name in INTENT_SLOTS:
        if name in filled:
            continue
        hits = _cue_hits(prompt_l, _SLOT_CUES.get(name, ()))
        if hits:
            slots.append(IntentSlot(name, hits, "explicit", "soft", 0.7, "lexical_cue"))
        else:
            slots.append(IntentSlot(name, None, "unresolved", "none", 0.0, "not_specified"))
    return CreativeIntentGraph(prompt=text, slots=slots, intention=intention)
