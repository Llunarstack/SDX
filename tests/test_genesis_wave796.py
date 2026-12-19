"""Genesis wave 796: dedupe_tokens / same_size_img."""

from __future__ import annotations

from PIL import Image
from utils.generation.same_size_img import same_size_img
from utils.prompt.dedupe_tokens import dedupe_tokens


def test_wave796():
    assert dedupe_tokens(["a", "b", "a", "c"]) == ["a", "b", "c"]
    assert same_size_img(Image.new("RGB", (2, 2)), Image.new("RGB", (2, 2))) is True
