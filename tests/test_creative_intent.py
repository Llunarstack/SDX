"""Creative Intent Graph v1: typed slots, unresolved decisions, CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.tools.genesis import _intent
from utils.prompt.creative_intent import (
    INTENT_SLOTS,
    apply_intent_graph,
    build_intent_graph,
    intent_questions,
    plan_intention,
)


def test_v0_intention_unchanged():
    intent = plan_intention("an lonely abandoned kitchen at dawn with hope")
    assert intent.to_dict()["schema"] == "sdx.intention.v0"
    assert intent.emotions.weights


def test_graph_marks_prompt_explicit_and_camera_unresolved():
    graph = build_intent_graph("a red cube on a wooden table")
    data = graph.to_dict()
    assert data["schema"] == "sdx.creative_intent.v1"
    by_name = {s["name"]: s for s in data["slots"]}
    assert set(by_name) == set(INTENT_SLOTS)
    assert by_name["subjects"]["status"] == "explicit"
    assert by_name["subjects"]["constraint"] == "hard"
    assert by_name["camera"]["status"] == "unresolved"
    assert "camera" in data["unresolved"]
    assert by_name["emotion"]["status"] == "inferred"


def test_graph_records_cues_negatives_and_references():
    graph = build_intent_graph(
        "cinematic close-up portrait at golden hour, oil painting",
        negative_prompt="blurry, extra fingers",
        references=["refs/face.png"],
    )
    by_name = {s.name: s for s in graph.slots}
    assert by_name["camera"].status == "explicit"
    assert "close-up" in by_name["camera"].value
    assert by_name["lighting"].status == "explicit"
    assert by_name["medium"].status == "explicit"
    assert by_name["restrictions"].value == "blurry, extra fingers"
    assert by_name["restrictions"].constraint == "hard"
    assert by_name["references"].value == ["refs/face.png"]
    assert "camera" not in graph.unresolved()


def test_genesis_intent_graph_cli(capsys):
    assert _intent(["--prompt", "a lonely harbor at dawn", "--graph", "--negative", "text"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "sdx.creative_intent.v1"
    assert payload["prompt"] == "a lonely harbor at dawn"
    restrictions = next(s for s in payload["slots"] if s["name"] == "restrictions")
    assert restrictions["value"] == "text"


def test_write_intent_sidecar(tmp_path: Path):
    from utils.generation.sample_run import main as sample_main

    out = tmp_path / "intent.json"
    # Early --help-style path is not used; --write-intent still requires a full parser, so pass a dummy ckpt
    # and --export-comfy-workflow to exit before model load.
    wf = tmp_path / "wf.json"
    sample_main(
        [
            "--ckpt",
            str(tmp_path / "missing.pt"),
            "--prompt",
            "a red cube",
            "--write-intent",
            str(out),
            "--export-comfy-workflow",
            str(wf),
        ]
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "sdx.creative_intent.v1"
    assert data["prompt"] == "a red cube"
    assert data["questions"]
    assert wf.is_file()


def test_apply_intent_adds_muse_devices_without_questions():
    graph = build_intent_graph("a lonely abandoned kitchen")
    prompt, negative = apply_intent_graph(graph.prompt, "", graph)
    assert "negative space" in prompt
    assert "generic stock composition" in negative
    assert intent_questions(graph)
    assert all("question" in q for q in intent_questions(graph))
