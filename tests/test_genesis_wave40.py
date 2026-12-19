"""Genesis wave 40: NMS, resize ladder."""

from __future__ import annotations

from utils.generation.bbox_nms import ScoredBox, nms
from utils.generation.resize_ladder import build_ladder


def test_nms_and_ladder():
    boxes = [
        ScoredBox(0, 0, 10, 10, 0.9, "a"),
        ScoredBox(1, 1, 11, 11, 0.8, "b"),
        ScoredBox(50, 50, 60, 60, 0.7, "c"),
    ]
    kept = nms(boxes, iou_thresh=0.5)
    assert len(kept) == 2
    assert kept[0].label == "a"
    ladder = build_ladder(512, 512, min_side=64, factor=0.5)
    assert ladder[-1].width == 512
    assert ladder[0].width <= 128
