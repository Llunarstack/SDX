"""Genesis wave 148: project layer-name diff."""

from __future__ import annotations

from types import SimpleNamespace

from utils.world.project_diff import ProjectDiff, diff_projects


def test_diff_projects_layer_names():
    a = SimpleNamespace(layers=[SimpleNamespace(name="bg"), SimpleNamespace(name="hero")])
    b = SimpleNamespace(layers=[SimpleNamespace(name="bg"), SimpleNamespace(name="fx")])
    d = diff_projects(a, b)
    assert d.only_a == ["hero"]
    assert d.only_b == ["fx"]
    assert ProjectDiff().empty
    assert not d.empty
    d2 = diff_projects(a, a, hashes_a={"bg": "1", "hero": "2"}, hashes_b={"bg": "9", "hero": "2"})
    assert d2.changed == ["bg"]
