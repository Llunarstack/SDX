"""Genesis wave 774: aspect_of / fill_value / unique / noop / subject."""

from __future__ import annotations

from PIL import Image
from pipelines.video.unique_frames import unique_frames
from utils.audio.fill_value import fill_value
from utils.generation.aspect_of import aspect_of
from utils.prompt.subject_tokens import subject_tokens
from utils.world.noop import noop


def test_wave774():
    assert abs(aspect_of(Image.new("RGB", (16, 8))) - 2.0) < 1e-9
    assert fill_value(3, 0.5).tolist() == [0.5, 0.5, 0.5]
    assert unique_frames([1, 2, 1, 3]) == [1, 2, 3]
    assert noop() is None
    assert "hero" in subject_tokens("fox")
