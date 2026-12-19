"""Genesis wave 3: backtrack, style DNA, video memory, audio DiT, immune, events, object DNA."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import torch
from models.audio_dit_scaffold import build_tiny_audio_dit
from PIL import Image, ImageDraw
from pipelines.video.temporal_memory import TemporalObjectMemory
from utils.generation.backtrack import BacktrackController, localized_rewind
from utils.generation.constraints import ConstraintSet
from utils.generation.immune import scan_latent, scan_rgb
from utils.generation.multi_hypothesis import Hypothesis, HypothesisPool
from utils.generation.object_dna import extract_object_dna, identity_similarity, load_object_dna, save_object_dna
from utils.prompt.style_dna import (
    attributes_to_prompt_hints,
    extract_style_dna,
    load_sdxstyle,
    mix_style_dna,
    save_sdxstyle,
    subtract_style_dna,
)
from utils.world.compiler import world_from_blueprint
from utils.world.event_graph import example_glass_drop
from utils.world.proof_detectors import counts_from_objectspace, evaluate_proof_from_artifacts
from utils.world.thought_tokens import thoughts_from_proof_and_world


def test_localized_backtrack():
    cur = torch.ones(1, 4, 8, 8)
    snap = torch.zeros(1, 4, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., :4, :4] = 1
    out = localized_rewind(cur, snap, mask)
    assert float(out[..., :4, :4].sum()) == 0
    assert float(out[..., 4:, 4:].mean()) == 1.0
    ctrl = BacktrackController(every=1)
    ctrl.maybe_record(0, snap)
    ctrl.maybe_record(2, cur)
    mimg = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(mimg).rectangle([0, 0, 32, 32], fill=255)
    rewound = ctrl.rewind(cur, 0, mimg)
    assert rewound.shape == cur.shape


def test_style_dna_roundtrip(tmp_path: Path):
    img = Image.new("RGB", (64, 64), (200, 40, 40))
    dna = extract_style_dna(img, name="red")
    assert 0 <= dna.attributes["color_saturation"] <= 1
    path = save_sdxstyle(tmp_path / "s.sdxstyle", dna)
    loaded = load_sdxstyle(path)
    assert loaded.name == "red"
    other = extract_style_dna(Image.new("RGB", (64, 64), (40, 40, 40)), name="gray")
    mixed = mix_style_dna(dna, other, 0.5, name="m")
    sub = subtract_style_dna(dna, other)
    assert mixed.attributes and sub.attributes
    assert isinstance(attributes_to_prompt_hints(dna), str)


def test_temporal_memory_detects_color_jump():
    mem = TemporalObjectMemory(color_thresh=0.05, teleport_px=5)
    red = Image.new("RGB", (32, 32), (220, 20, 20))
    blue = Image.new("RGB", (32, 32), (20, 20, 220))
    mask = Image.new("L", (32, 32), 255)
    mem.update(0, "car", red, mask, label="car")
    mem.update(1, "car", blue, mask, label="car")
    assert any(v.kind == "color_jump" for v in mem.violations)
    assert mem.report()["violation_count"] >= 1


def test_audio_dit_forward_cpu():
    m = build_tiny_audio_dit()
    x = torch.randn(2, 2, 32, 32)
    t = torch.rand(2)
    y = m(x, t)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_immune_scan():
    flat = Image.new("RGB", (64, 64), (128, 128, 128))
    rep = scan_rgb(flat)
    assert isinstance(rep.intervene, bool)
    z = torch.zeros(1, 4, 8, 8)
    z[..., :2, :2] = 100
    lat = scan_latent(z)
    assert lat.alerts


def test_event_graph_timeline():
    g = example_glass_drop()
    tl = g.to_timeline()
    assert tl.at("break_0") == Fraction(0) + Fraction("1/5")
    assert tl.frame("break_0") >= 1
    assert tl.sample("break_0") > 0


def test_object_dna(tmp_path: Path):
    img = Image.new("RGB", (40, 40), (10, 100, 200))
    mask = Image.new("L", (40, 40), 0)
    mask.paste(255, (5, 5, 25, 25))
    dna = extract_object_dna(img, mask, object_id="obj_1", label="vase")
    p = save_object_dna(tmp_path / "o.json", dna)
    loaded = load_object_dna(p)
    assert identity_similarity(dna, loaded) > 0.9


def test_hypotheses_and_constraints():
    pool = HypothesisPool()
    pool.add(Hypothesis("a", "lit from left", score=0.8))
    pool.add(Hypothesis("b", "lit from right", score=0.2))
    pool.add(Hypothesis("c", "flat light", score=0.5))
    kept = pool.prune(keep=2)
    assert len(kept) == 2 and pool.best() is not None
    cs = ConstraintSet.from_proof(
        [{"id": "c1", "kind": "count", "requirement": "exactly 3", "evidence": {"expected": 3}}]
    )
    assert cs.items[0].kind == "count"


def test_proof_detectors_and_thoughts():
    doc = {"objects": [{"label": "apple"}, {"label": "apple"}, {"label": "glass"}]}
    labels, counts = counts_from_objectspace(doc)
    assert counts["apple"] == 2 and "glass" in labels
    world, proof = world_from_blueprint(
        {
            "prompt": "apples",
            "objects": [{"id": "apple_1", "noun": "apple", "phrase": "apple", "count": 2, "attributes": []}],
            "text": [],
        }
    )
    evaluate_proof_from_artifacts(proof, objects_doc=doc)
    g = thoughts_from_proof_and_world([o.to_dict() for o in world.objects], [i.to_dict() for i in proof.items])
    assert g.tokens
