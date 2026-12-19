"""Genesis wave 23: shot continuity."""

from __future__ import annotations

from pipelines.video.shot_list import plan_shot_list
from utils.world.object_registry import ObjectRegistry
from utils.world.shot_continuity import plan_continuity


def test_continuity_notes():
    sl = plan_shot_list("chase through neon rain")
    reg = ObjectRegistry()
    reg.upsert("hero", "Runner")
    report = plan_continuity(sl, reg)
    assert len(report.notes) == len(sl.shots)
    assert report.notes[0].must_keep == ["Runner"]
