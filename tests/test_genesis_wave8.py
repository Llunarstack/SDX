"""Genesis wave 8: asset library, decision log, product mode."""

from __future__ import annotations

from pathlib import Path

from utils.generation.product_mode import ProductSpec
from utils.world.asset_memory import AssetLibrary, AssetRecord
from utils.world.version_control import DecisionLog


def test_asset_library(tmp_path: Path):
    lib = AssetLibrary(tmp_path / "lib")
    lib.upsert(AssetRecord("char_1", "character", "Ava", refs={"dna": "ava.json"}, tags=["hero"]))
    assert lib.get("char_1") and lib.search(kind="character", tag="hero")


def test_decision_log_branch(tmp_path: Path):
    log = DecisionLog(tmp_path / "decisions.json")
    log.commit("initial lighting", {"key": "left"})
    log.branch("alt_wardrobe")
    log.commit("red jacket", {"garment": "red"})
    assert len(log.history()) == 2
    log.checkout("main")
    assert len(log.history()) == 1


def test_product_spec_constraints():
    p = ProductSpec("sku1", "Bottle", brand_colors=["#112233"], dimensions_mm=[60, 200, 60])
    items = p.constraint_items()
    assert items[0]["kind"] == "lock" and "logo" in items[0]["spec"]["properties"]
