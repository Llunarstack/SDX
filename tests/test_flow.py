"""Typed Flow runs CPU stages without a checkpoint and does not invent a sample."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.tools.genesis import main as genesis_main
from utils.world.project import SdxProjectV0, load_project, save_project, undo_project
from utils.world.workflow import run_flow


def test_flow_stops_at_needs_weights_without_checkpoint(tmp_path: Path):
    run = run_flow("a lonely harbor at dawn", out_dir=tmp_path / "flow", retries=0)
    by_id = {n.id: n for n in run.nodes}
    assert by_id["intent"].status == "ok"
    assert "negative space" in by_id["compose"].output["prompt"]
    assert by_id["generate"].status == "needs-weights"
    assert by_id["critique"].status == "skipped"
    payload = json.loads((tmp_path / "flow" / "flow.json").read_text(encoding="utf-8"))
    assert payload["schema"] == "sdx.flow.v1"
    assert not (tmp_path / "flow" / "flow.png").exists()


def test_genesis_flow_cli(tmp_path: Path, capsys):
    assert genesis_main(["flow", "--prompt", "a red cube", "--out", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "sdx.flow.v1" in out
    assert "needs-weights" in out


def test_project_undo_restores_previous_prompt(tmp_path: Path):
    root = tmp_path / "demo.sdx"
    save_project(root, SdxProjectV0(prompt="first", seed=1))
    save_project(root, SdxProjectV0(prompt="second", seed=2))
    assert load_project(root).prompt == "second"
    undo_project(root)
    assert load_project(root).prompt == "first"
