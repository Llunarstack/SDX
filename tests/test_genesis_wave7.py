"""Genesis wave 7: negative memory, shot list, phonemes, LOD."""

from __future__ import annotations

from pathlib import Path

from frontier.lod import choose_lod
from pipelines.video.shot_list import plan_shot_list
from utils.audio.phoneme_sync import rough_align
from utils.research.negative_memory import FailedExperiment, NegativeMemory


def test_negative_memory(tmp_path: Path):
    mem = NegativeMemory(tmp_path / "neg.json")
    mem.append(
        FailedExperiment(
            id="e1",
            hypothesis="bigger CFG always helps text",
            approach="cfg=20",
            failure="overcooked / artifacts",
            revisit_if="new text encoder",
        )
    )
    assert mem.find_similar("CFG")


def test_shot_list_phoneme_lod():
    sl = plan_shot_list("a chase through rainy alleys", title="rain_chase")
    assert len(sl.shots) >= 4
    phones = rough_align("hello world", duration_s=1.0)
    assert phones and abs(phones[-1].end_s - 1.0) < 1e-6
    assert choose_lod(distance_m=1.0, screen_fraction=0.5, hero=True).level == 0
    assert choose_lod(distance_m=50.0, screen_fraction=0.01).level == 3
