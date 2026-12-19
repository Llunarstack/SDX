"""Genesis wave 779: bounding_square / from_list / chunk_pairs."""

from __future__ import annotations

from PIL import Image
from pipelines.video.chunk_pairs import chunk_pairs
from utils.audio.from_list import from_list
from utils.generation.bounding_square import bounding_square


def test_wave779():
    assert bounding_square(Image.new("RGB", (10, 7))) == 10
    assert from_list([1, 2, 3]).tolist() == [1.0, 2.0, 3.0]
    assert chunk_pairs([1, 2, 3, 4, 5]) == [(1, 2), (3, 4)]
