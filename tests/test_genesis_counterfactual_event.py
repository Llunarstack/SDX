"""Genesis Challenge F: change one cause of a physical event; outputs downstream of it update, nothing else."""

import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image, ImageSequence
from pipelines import counterfactual_event, scene_edit
from pipelines.counterfactual_event import compare, demo_world, intervene
from scripts.tools.genesis import main as genesis

SMALL = scene_edit.Camera(width=128, height=96, focal_px=90.0, seconds=3)  # same geometry, a quarter of the pixels


@pytest.fixture(scope="module")
def bouncier():
    return intervene(demo_world(), "red", camera=SMALL, restitution=0.8)


def test_restitution_edit_changes_only_what_follows_the_first_impact(bouncier):
    assert bouncier.ok, {k: c for k, c in bouncier.checks.items() if not c["ok"]}
    fact, cf = bouncier.factual.timeline, bouncier.counterfactual.timeline
    assert fact.at("red:impact1") == cf.at("red:impact1") and fact.at("red:impact2") < cf.at("red:impact2")
    checks = bouncier.checks
    assert Fraction(checks["frames_causal"]["first_changed_frame"]) / fact.fps > fact.at("red:impact1")
    assert checks["mix_causal"]["first_changed_sample"] == fact.sample("red:sound2")  # the first ring is unchanged
    assert checks["rest_of_scene_unchanged"]["pixels_changed_outside_footprint"] == 0
    heard = (checks[f"{w}.sounds_follow_physics:red"]["restitution_heard"] for w in ("factual", "counterfactual"))
    assert [set(h) for h in heard] == [{0.6}, {0.8}]  # measured from the samples alone
    assert all(c["av_sync_ms"] < 1 for k, c in checks.items() if "contacts_seen" in k)  # heard vs seen


def test_video_a_frame_behind_its_timeline_is_caught(monkeypatch):
    real = counterfactual_event.heights

    def late(b, clock, n):
        h = real(b, clock, n)
        return np.r_[h[:1], h[:-1]]

    monkeypatch.setattr(counterfactual_event, "heights", late)
    report = intervene(demo_world(), "red", camera=SMALL, restitution=0.8)
    assert report.transaction.status == "rolled_back"
    assert report.checks["factual.contacts_seen:red"]["worst_ms"] > 30  # a whole 40 ms frame, not noise


def test_material_edit_changes_the_sound_and_no_frame():
    report = intervene(demo_world(), "red", camera=SMALL, material="steel")
    assert report.ok
    assert report.checks["frames_causal"]["changed_frames"] == 0
    onset = report.factual.timeline.sample("red:sound1")
    # A ring's first sample is the same for both materials; the modes part on the next one.
    assert report.checks["mix_causal"]["first_changed_sample"] == onset + 1


def test_height_edit_moves_collision_and_sound_but_not_the_other_ball():
    report = intervene(demo_world(), "red", camera=SMALL, height_m=0.6)
    assert report.ok
    fact, cf = report.factual.timeline, report.counterfactual.timeline
    assert cf.at("red:impact1") < fact.at("red:impact1")
    assert report.checks["frames_causal"]["first_changed_frame"] == 0  # held lower from the start
    assert all(fact.at(e.id) == cf.at(e.id) for e in fact.events if e.object_id == "blue")
    assert np.array_equal(report.factual.stems["blue"], report.counterfactual.stems["blue"])


def test_checks_catch_changes_outside_the_cone(bouncier):
    cf = bouncier.counterfactual
    px = np.asarray(cf.frames[0]).copy()
    px[0, 0, 0] ^= 1  # one backdrop pixel, before the cause and far from the red ball
    blue = cf.stems["blue"].copy()
    blue[0, 100] += 1e-3
    doctored = replace(cf, frames=[Image.fromarray(px), *cf.frames[1:]], stems={**cf.stems, "blue": blue})
    checks = compare(bouncier.factual, doctored, "red")
    assert not checks["frames_causal"]["ok"] and not checks["mix_causal"]["ok"]
    assert checks["rest_of_scene_unchanged"] == {
        "ok": False,
        "changed_other_stems": ["blue"],
        "pixels_changed_outside_footprint": 1,
    }


def test_unseeded_backdrop_noise_rolls_the_edit_back(monkeypatch):
    rng = np.random.default_rng()  # the bug: a fresh backdrop texture on every render
    clean = scene_edit.background_rgba

    def noisy(cam):
        px = np.asarray(clean(cam)).copy()
        px[..., 0] ^= rng.integers(0, 2, px.shape[:2], dtype=np.uint8)
        return Image.fromarray(px)

    monkeypatch.setattr(scene_edit, "background_rgba", noisy)
    report = intervene(demo_world(), "red", camera=SMALL, restitution=0.8)
    assert report.transaction.status == "rolled_back"
    assert not report.checks["rest_of_scene_unchanged"]["ok"] and not report.checks["frames_causal"]["ok"]


def test_one_known_cause_per_edit():
    with pytest.raises(ValueError, match="exactly one"):
        intervene(demo_world(), "red", restitution=0.8, material="steel")
    with pytest.raises(ValueError, match="exactly one"):
        intervene(demo_world(), "red", radius=0.3)
    with pytest.raises(ValueError, match="restitution"):
        intervene(demo_world(), "red", restitution=1.2)
    with pytest.raises(KeyError):
        intervene(demo_world(), "green", restitution=0.8)


def test_cli_writes_both_branches_and_the_report(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(counterfactual_event, "Camera", lambda **kw: replace(SMALL, **kw))  # demo at test size
    assert genesis(["counterfactual-event", "--out", str(tmp_path), "--set", "release=1/2"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "committed" and summary["pixels_changed_outside_footprint"] == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "factual.gif",
        "factual.wav",
        "counterfactual.gif",
        "counterfactual.wav",
        "report.json",
    }
    # The GIF writer merges repeated frames into longer ones, so check time, not frame count.
    gif = Image.open(tmp_path / "counterfactual.gif")
    assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif)) == 3000
