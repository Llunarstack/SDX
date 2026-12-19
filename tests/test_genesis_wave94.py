"""Genesis wave 94: jsonl io."""

from __future__ import annotations

from pathlib import Path

from utils.world.jsonl_io import read_jsonl, write_jsonl


def test_jsonl(tmp_path: Path):
    p = write_jsonl(tmp_path / "a.jsonl", [{"a": 1}, {"b": 2}])
    write_jsonl(p, [{"c": 3}], append=True)
    rows = read_jsonl(p)
    assert len(rows) == 3 and rows[-1]["c"] == 3
