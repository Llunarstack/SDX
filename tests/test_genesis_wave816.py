"""Genesis wave 816: zip_pairs, contrast_luma, smoothstep, normalize_peak, chunk, interleave, zero_cross, lerp."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.chunk_frames import chunk_frames
from pipelines.video.drop_every import drop_every
from pipelines.video.repeat_each import repeat_each
from pipelines.video.zip_pairs import zip_pairs
from utils.audio.normalize_peak import normalize_peak
from utils.audio.peak_to_rms import peak_to_rms
from utils.audio.zero_cross_rate import zero_cross_rate
from utils.generation.contrast_luma import contrast_luma
from utils.prompt.interleave_tokens import interleave_tokens
from utils.world.lerp import lerp
from utils.world.smoothstep import smoothstep


def test_wave816():
    assert zip_pairs([1, 2, 3]) == [(1, 2), (2, 3)]
    graded = Image.new("L", (2, 1))
    graded.putpixel((0, 0), 0)
    graded.putpixel((1, 0), 255)
    assert abs(contrast_luma(graded) - 1.0) < 1e-6
    assert abs(smoothstep(0, 1, 0.5) - 0.5) < 1e-12
    peak = normalize_peak(np.array([0.5, -0.25], dtype=np.float32), peak=1.0)
    assert abs(float(np.max(np.abs(peak))) - 1.0) < 1e-5
    assert chunk_frames([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert interleave_tokens(["a", "b"], ["1", "2"]) == ["a", "1", "b", "2"]
    assert zero_cross_rate(np.array([1.0, -1.0, 1.0])) == 1.0
    assert abs(lerp(0, 10, 0.5) - 5.0) < 1e-12
    assert abs(peak_to_rms(np.array([1.0, -1.0])) - 1.0) < 1e-5
    assert repeat_each([1, 2], 2) == [1, 1, 2, 2]
    assert drop_every([1, 2, 3, 4], 2) == [1, 3]
