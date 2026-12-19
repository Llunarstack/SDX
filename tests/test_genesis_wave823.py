"""Genesis wave 823: delta_encode, logit, starts_with, score_std."""

from __future__ import annotations

from pipelines.video.delta_encode import delta_encode
from utils.agentic.score_std import score_std
from utils.prompt.starts_with_token import starts_with_token
from utils.world.logit import logit
from utils.world.sigmoid import sigmoid


def test_wave823():
    assert delta_encode([10.0, 12.0, 15.0]) == [10.0, 2.0, 3.0]
    assert abs(logit(sigmoid(1.5)) - 1.5) < 1e-9
    assert starts_with_token(["hello", "world"], "hello")
    assert not starts_with_token(["hello"], "nope")
    assert abs(score_std([1.0, 1.0, 1.0])) < 1e-12
    assert score_std([0.0, 2.0]) > 0.0
