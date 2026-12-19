"""Genesis Challenge B: move one object; every modality is re-derived from the world and checked."""

import pytest
from pipelines import scene_edit as se
from utils.world.transactions import TransactionError


def test_move_redraws_only_the_moved_object_and_commits():
    scene = se.build(se.demo_world())
    untouched = {lid: img for lid, img in scene.images.items() if not lid.endswith(":red")}
    blue = scene.stems["blue"]
    report = se.move(scene, "red", 0.55, 3.4)
    assert report.ok, {k: c for k, c in report.checks.items() if not c["ok"]}
    assert report.rendered == ["sprite:red", "shadow:red", "stem:red"] and report.full_nodes == 9
    assert all(scene.images[lid] is img for lid, img in untouched.items()) and scene.stems["blue"] is blue
    z = {layer.id: layer.z_index for layer in scene.stack.layers}
    assert z["sprite:green"] < z["sprite:red"] < z["sprite:blue"]  # red now passes in front of green
    assert report.checks["conservation"]["protected_mae"] == 0.0
    assert report.checks["projection"]["seen"][0] > 128 and report.checks["audio_geometry"]["pan"] > 0


def test_a_missing_dependency_edge_is_caught_and_rolled_back(monkeypatch):
    scene = se.build(se.demo_world())
    before = scene.composite().tobytes()
    monkeypatch.setattr(se.LayerStack, "mark_deps_dirty", lambda self, layer_id: [])  # shadow never invalidated
    report = se.move(scene, "red", 0.55, 3.4)
    assert report.transaction.status == "rolled_back"
    assert "shadow:red" in report.checks["matches_full_render"]["mismatched"]
    assert not report.checks["rests_on_shadow"]["ok"]
    assert scene.composite().tobytes() == before


def test_collision_lock_and_frame_limits_are_refused():
    scene = se.build(se.demo_world())
    before = scene.composite().tobytes()
    report = se.move(scene, "red", 0.3, 4.0)  # into green
    assert report.transaction.status == "rolled_back" and report.checks["no_interpenetration"]["hits"] == ["green"]
    with pytest.raises(ValueError, match="frame"):
        se.move(scene, "red", 4.0, 3.0)
    blue = scene.world.by_id("blue")
    assert blue is not None
    blue.locks.append("position")
    with pytest.raises(TransactionError):
        se.move(scene, "blue", 0.0, 3.0)
    assert scene.composite().tobytes() == before


def test_animation_is_a_sequence_of_verified_incremental_edits():
    frames, reports = se.animate(se.build(se.demo_world()), "red", se.demo_path(6))
    assert len(frames) == 6 and all(r.ok for r in reports)
    assert {len(r.rendered) for r in reports} == {3}
    pans = [r.checks["audio_geometry"]["pan"] for r in reports]
    assert pans[0] < 0 < pans[-1]  # heard crossing left to right, as it is seen
