"""Genesis wave 36: auto levels, lexicon merge."""

from __future__ import annotations

from PIL import Image
from utils.generation.auto_levels import auto_levels
from utils.prompt.lexicon_merge import clauses_from_dna_bundle, merge_clauses


def test_levels_and_lexicon():
    img = Image.new("RGB", (16, 16), (40, 40, 40))
    img.paste((200, 200, 200), (4, 4, 12, 12))
    out = auto_levels(img)
    assert out.size == img.size
    text = merge_clauses(["red cat"], ["red cat", "soft light"])
    assert text == "red cat, soft light"
    tags = clauses_from_dna_bundle({"emotion": {"primary": "serenity", "tags": ["calm"]}, "film": {"tags": ["warm"]}})
    assert "serenity" in tags and "warm" in tags
