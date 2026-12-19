"""Genesis wave 176: JSONL event log."""

from __future__ import annotations

from pathlib import Path

from utils.world.jsonl_log import append_event, iter_events


def test_jsonl_log(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    append_event(path, {"step": 1, "loss": 0.5})
    append_event(path, {"step": 2, "loss": 0.4})
    events = list(iter_events(path))
    assert len(events) == 2 and events[1]["step"] == 2
