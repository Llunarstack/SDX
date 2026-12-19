"""CPU checks for the Genesis lab verdict rule and pixel metrics. GPU train/eval is out of scope."""

from __future__ import annotations

import numpy as np
from pipelines import genesis_lab as lab


def _metrics(**overrides: float) -> dict[str, float]:
    base = {
        "count_acc": 0.9,
        "psnr_base": 20.0,
        "leak": 1.0,
        "edit_success": 0.9,
        "move_shadow_iou": 0.7,
        "psnr_view": 18.0,
        "centre_err_view": 1.0,
        "miss_view": 0.05,
    }
    base.update(overrides)
    return base


def test_verdict_go_when_entity_beats_caption_and_meets_bars():
    entity = [_metrics(), _metrics(leak=0.8, psnr_view=19.0, centre_err_view=0.8)]
    caption = [
        _metrics(count_acc=0.7, leak=3.0, edit_success=0.6, move_shadow_iou=0.4, psnr_view=14.0, centre_err_view=3.0)
    ]
    out = lab.verdict({"entity": entity, "caption": caption}, empty_psnr=10.0)
    assert out["gate"] == {"entity": True, "caption": True}
    assert out["C1 edit locality"] == "GO"
    assert out["C2 shadow consistency"] == "GO"
    assert out["C3 viewpoint"] == "GO"
    assert out["C4 counting"] == "GO"


def test_verdict_promising_when_entity_wins_but_misses_a_bar():
    entity = [_metrics(leak=2.5)]
    caption = [_metrics(leak=3.0, psnr_view=14.0, centre_err_view=3.0, count_acc=0.7, move_shadow_iou=0.4)]
    out = lab.verdict({"entity": entity, "caption": caption}, empty_psnr=10.0)
    assert out["C1 edit locality"] == "PROMISING"


def test_verdict_no_go_when_ranges_overlap():
    entity = [_metrics(leak=1.5), _metrics(leak=2.2)]
    caption = [_metrics(leak=2.0)]
    out = lab.verdict({"entity": entity, "caption": caption}, empty_psnr=10.0)
    assert out["C1 edit locality"] == "NO-GO"


def test_verdict_inconclusive_when_neither_arm_learns():
    weak = _metrics(count_acc=0.1, psnr_base=11.0)
    out = lab.verdict({"entity": [weak], "caption": [weak]}, empty_psnr=10.0)
    assert out["gate"] == {"entity": False, "caption": False}
    assert out["C1 edit locality"] == "INCONCLUSIVE"
    assert out["C4 counting"] == "INCONCLUSIVE"


def test_verdict_nan_fails_comparisons():
    entity = [_metrics(leak=float("nan"))]
    caption = [_metrics(leak=3.0)]
    out = lab.verdict({"entity": entity, "caption": caption}, empty_psnr=10.0)
    assert out["C1 edit locality"] == "NO-GO"


def test_score_ground_truth_beats_empty_floor():
    items = lab.eval_set(1, seed=1)
    gt = np.stack([[it[c][2].image for c in lab.CONDITIONS] for it in items])
    perfect = lab.score(items, gt)
    assert perfect["count_acc"] == 1.0
    assert perfect["edit_success"] == 1.0
    assert perfect["leak"] == 0.0
    empty = np.broadcast_to(np.round(lab._BACKGROUND).astype(np.uint8), gt.shape).copy()
    failed = lab.score(items, empty)
    assert failed["count_acc"] == 0.0
    assert failed["edit_success"] == 0.0
    assert lab.empty_floor_psnr(items) < perfect["psnr_base"]
    seen, shadow = lab.read_image(items[0]["base"][2].image)
    truth_colours = {sp.color for sp in items[0]["base"][1].spheres}
    assert set(seen) == truth_colours
    assert shadow.any()
