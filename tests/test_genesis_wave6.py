"""Genesis wave 6: instruction set, provenance, responsive aspect."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.instruction_set import VisualState, run_program
from utils.generation.responsive import recompose_aspect
from utils.world.provenance import ProvenanceEdge, ProvenanceGraph, ProvenanceNode, load_provenance, save_provenance
from utils.world.schema import WorldState


def test_instruction_set_program():
    state = VisualState(world=WorldState())
    state = run_program(
        state,
        [
            {"op": "CREATE_OBJECT", "args": {"id": "hero", "label": "knight", "semantic_class": "character"}},
            {"op": "PRESERVE_IDENTITY", "args": {"id": "hero"}},
            {"op": "CHANGE_MATERIAL", "args": {"id": "hero", "material": "steel"}},
            {"op": "LOCK_COMPOSITION", "args": {}},
            {"op": "VERIFY_GEOMETRY", "args": {"notes": ["ok"]}},
            {"op": "RESTORE_REGION", "args": {"layer": "hero", "snapshot": 3}},
        ],
    )
    obj = state.world.by_id("hero")
    assert obj and "identity" in obj.locks and "steel" in obj.material_tags
    assert state.meta and state.meta.get("composition_locked")


def test_provenance_and_responsive(tmp_path: Path):
    g = ProvenanceGraph()
    g.add_node(ProvenanceNode("img0", "source", "rgb.png"))
    g.add_node(ProvenanceNode("tool0", "tool", "typography"))
    g.add_edge(ProvenanceEdge("img0", "tool0", "edited_by"))
    path = save_provenance(tmp_path / "p.json", g)
    loaded = load_provenance(path)
    assert len(loaded.nodes) == 2 and loaded.edges[0].relation == "edited_by"
    img = Image.new("RGB", (40, 20), (1, 2, 3))
    letter = recompose_aspect(img, 40, 40, mode="letterbox")
    cover = recompose_aspect(img, 20, 40, mode="cover")
    assert letter.size == (40, 40) and cover.size == (20, 40)
