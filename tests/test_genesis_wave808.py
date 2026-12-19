"""Genesis wave 808: thumbnail_box / clip_signal / group_by / quot / unique_join / where_clip."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.group_by import group_by
from utils.audio.clip_signal import clip_signal
from utils.audio.where_clip import where_clip
from utils.generation.thumbnail_box import thumbnail_box
from utils.prompt.unique_join import unique_join
from utils.world.quot import quot


def test_wave808():
    assert thumbnail_box(Image.new("RGB", (100, 50)), (40, 40)) == (40, 20)
    assert clip_signal(np.array([2.0, -2.0]), -1, 1).tolist() == [1.0, -1.0]
    assert group_by([1, 1, 2, 2, 2, 3], key=lambda x: x) == [(1, [1, 1]), (2, [2, 2, 2]), (3, [3])]
    assert quot(17, 5) == 3
    assert unique_join(["a", "b", "a"]) == "a, b"
    assert where_clip(np.array([0.5, 1.0, -1.5]), threshold=1.0) == [1, 2]
