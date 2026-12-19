"""Genesis wave 794: suffix_tokens / same_mode."""

from __future__ import annotations

from PIL import Image
from utils.generation.same_mode import same_mode
from utils.prompt.suffix_tokens import suffix_tokens


def test_wave794():
    assert suffix_tokens(["cat"], "!") == ["cat!"]
    assert same_mode(Image.new("RGB", (1, 1)), Image.new("RGB", (2, 2))) is True
