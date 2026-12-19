"""Genesis wave 46: cross process, shot board."""

from __future__ import annotations

from PIL import Image
from pipelines.video.shot_list import plan_shot_list
from utils.generation.cross_process import cross_process
from utils.world.shot_board import render_shot_board


def test_cross_and_board():
    img = Image.new("RGB", (24, 24), (100, 100, 120))
    out = cross_process(img)
    assert out.size == img.size
    board = render_shot_board(plan_shot_list("a quiet farewell"), thumb=64)
    assert board.size[0] > 64
