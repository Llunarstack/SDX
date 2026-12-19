"""Genesis wave 592: dof_tokens."""

from __future__ import annotations

from utils.prompt.dof_tokens import dof_tokens


def test_dof_tokens():
    assert "bokeh" in dof_tokens()
    assert "deep focus" in dof_tokens(style="deep")
