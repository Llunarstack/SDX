"""Genesis wave 837: diff_rb, ramp, normalize01, normalize2, avg_len, argmax."""

from __future__ import annotations

from PIL import Image
from pipelines.video.normalize01_frames import normalize01_frames
from utils.agentic.score_argmax import score_argmax
from utils.audio.linear_ramp import linear_ramp
from utils.generation.channel_diff_rb import channel_diff_rb
from utils.prompt.avg_token_len import avg_token_len
from utils.world.normalize2 import normalize2


def test_wave837():
    assert channel_diff_rb(Image.new("RGB", (1, 1), (100, 0, 40))).getpixel((0, 0)) == 60
    ramp = linear_ramp(3, start=0.0, end=1.0)
    assert abs(float(ramp[0])) < 1e-6 and abs(float(ramp[-1]) - 1.0) < 1e-6
    assert normalize01_frames([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]
    nx, ny = normalize2(3, 4)
    assert abs(nx - 0.6) < 1e-12 and abs(ny - 0.8) < 1e-12
    assert abs(avg_token_len(["ab", "cdef"]) - 3.0) < 1e-12
    assert score_argmax([1.0, 5.0, 3.0]) == 1
