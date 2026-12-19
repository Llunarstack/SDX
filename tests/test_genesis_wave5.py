"""Genesis wave 5: semantic compute, mistakes, offscreen, creative intent."""

from __future__ import annotations

from pathlib import Path

from data.mistake_bank import synthesize_bank
from PIL import Image
from utils.generation.semantic_compute import allocate_steps, importance_map
from utils.prompt.creative_intent import plan_intention
from utils.world.offscreen import infer_from_prompt


def test_importance_and_allocation():
    mask = Image.new("L", (64, 48), 0)
    mask.paste(255, (10, 10, 30, 30))
    imp = importance_map((64, 48), [mask])
    assert imp.shape == (48, 64) and float(imp.max()) <= 1.0 + 1e-6
    alloc = allocate_steps(30, imp)
    assert 0 < alloc["recommended_refine_frac"] <= 0.9


def test_mistake_bank(tmp_path: Path):
    ex = synthesize_bank(tmp_path)
    assert len(ex) >= 6
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / ex[0].image).is_file()


def test_offscreen_and_intention():
    w = infer_from_prompt("a silhouette of a traveler at dusk, backlit")
    assert any(c.kind == "light" for c in w.causes)
    intent = plan_intention("an lonely abandoned kitchen at dawn with hope")
    assert intent.emotions.weights
    assert intent.devices
