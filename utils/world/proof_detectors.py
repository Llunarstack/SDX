"""Detectors that feed Visual Proof evaluation (counts, labels, OCR).

CPU-first. Optional ObjectSpace masks / OCR; never fabricates confidence.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from utils.world.compiler import VisualProof, evaluate_proof


def counts_from_objectspace(objects_doc: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    """Labels list + per-label counts from ObjectSpace ``objects.json``."""
    labels: list[str] = []
    counts: dict[str, int] = {}
    for o in objects_doc.get("objects") or []:
        lab = str(o.get("label") or "").strip().lower()
        if not lab:
            continue
        labels.append(lab)
        counts[lab] = counts.get(lab, 0) + 1
    return labels, counts


def ocr_map_for_proof(image: Image.Image, expected_texts: list[str]) -> dict[str, dict[str, Any]]:
    from utils.generation.typography import verify_text_with_ocr

    out: dict[str, dict[str, Any]] = {}
    for t in expected_texts:
        t = str(t).strip()
        if t:
            out[t] = verify_text_with_ocr(image, t)
    return out


def mask_coverage(mask: Image.Image, bbox: list[int] | None = None) -> float:
    """Fraction of (bbox or full) pixels that are object (>127)."""
    m = np.asarray(mask.convert("L"))
    if bbox and len(bbox) == 4:
        x0, y0, x1, y1 = bbox
        m = m[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if m.size == 0:
        return 0.0
    return float((m >= 128).mean())


def evaluate_proof_from_artifacts(
    proof: VisualProof,
    *,
    image: Image.Image | None = None,
    objects_doc: dict[str, Any] | None = None,
) -> VisualProof:
    """Run available detectors and update proof statuses."""
    labels: list[str] = []
    counts: dict[str, int] = {}
    if objects_doc:
        labels, counts = counts_from_objectspace(objects_doc)
    ocr: dict[str, dict[str, Any]] = {}
    if image is not None:
        expected = [str(i.evidence.get("expected_text") or "") for i in proof.items if i.kind == "text"]
        ocr = ocr_map_for_proof(image, expected)
    return evaluate_proof(proof, detected_labels=labels, detected_counts=counts, ocr_results=ocr)
