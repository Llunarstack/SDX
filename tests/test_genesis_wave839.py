"""Genesis wave 839: extract_channel, cosine_tone, zscore, project2, min_len, sort_desc."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.zscore_frames import zscore_frames
from utils.agentic.score_sort_desc import score_sort_desc
from utils.audio.cosine_tone import cosine_tone
from utils.generation.extract_channel import extract_channel
from utils.prompt.min_token_len import min_token_len
from utils.world.project2 import project2


def test_wave839():
    img = Image.new("RGB", (1, 1), (10, 20, 30))
    assert extract_channel(img, 1).getpixel((0, 0)) == 20
    c = cosine_tone(4, freq=0.0, amp=0.75)
    assert abs(float(c[0]) - 0.75) < 1e-5
    z = zscore_frames([1.0, 2.0, 3.0])
    assert abs(sum(z)) < 1e-9
    px, py = project2(2, 0, 1, 0)
    assert abs(px - 2.0) < 1e-12 and abs(py) < 1e-12
    assert min_token_len(["aa", "b", "ccc"]) == 1
    assert score_sort_desc([1.0, 5.0, 3.0]) == [5.0, 3.0, 1.0]
    _ = np
