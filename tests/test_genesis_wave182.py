"""Genesis wave 182: prompt weight parse."""

from __future__ import annotations

from utils.prompt.weight_parse import parse_weights, strip_weights


def test_weight_parse():
    p = "a (cat:1.3) and (dog:0.8) scene"
    w = parse_weights(p)
    assert [(x.text, x.weight) for x in w] == [("cat", 1.3), ("dog", 0.8)]
    assert strip_weights(p) == "a cat and dog scene"
