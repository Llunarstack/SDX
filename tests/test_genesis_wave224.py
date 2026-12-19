"""Genesis wave 224: CSV prompts."""

from __future__ import annotations

from pathlib import Path

from utils.prompt.csv_prompts import load_prompt_csv


def test_load_prompt_csv(tmp_path: Path):
    p = tmp_path / "p.csv"
    p.write_text("prompt,negative,seed\na cat,blurry,7\na dog,,\n", encoding="utf-8")
    rows = load_prompt_csv(p)
    assert rows[0].prompt == "a cat" and rows[0].seed == 7
    assert rows[1].negative == "" and rows[1].seed is None
