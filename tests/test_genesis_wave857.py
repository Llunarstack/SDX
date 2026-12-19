"""Genesis wave 857: darken, echo, within_count, inflate, hash_join, euclidean."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.within_count_frames import within_count_frames
from utils.agentic.score_euclidean import score_euclidean
from utils.audio.echo_simple import echo_simple
from utils.generation.blend_rgb_darken import blend_rgb_darken
from utils.prompt.hash_join import hash_join
from utils.world.inflate_bbox2 import inflate_bbox2


def test_wave857():
    a = Image.new("RGB", (1, 1), (10, 200, 10))
    b = Image.new("RGB", (1, 1), (100, 50, 100))
    assert blend_rgb_darken(a, b).getpixel((0, 0)) == (10, 50, 10)
    e = echo_simple(np.ones(8, dtype=np.float32), delay_samples=2)
    assert e.shape == (8,)
    assert within_count_frames([-1.0, 0.5, 2.0], 0.0, 1.0) == 1
    assert inflate_bbox2(0, 0, 10, 10, 1, 2) == (-1.0, -2.0, 11.0, 12.0)
    assert hash_join(["tag", "v1"]) == "tag#v1"
    assert abs(score_euclidean([0.0, 0.0], [3.0, 4.0]) - 5.0) < 1e-12
