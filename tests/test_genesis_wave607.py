"""Genesis wave 607: bokeh_tokens."""

from __future__ import annotations

from utils.prompt.bokeh_tokens import bokeh_tokens


def test_bokeh_tokens():
    assert "bokeh" in bokeh_tokens()
    assert "anamorphic" in bokeh_tokens(shape="anamorphic")
