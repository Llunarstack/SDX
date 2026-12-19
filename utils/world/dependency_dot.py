"""Export LayerStack dependency edges as Graphviz DOT for debugging dirty flags."""

from __future__ import annotations

from utils.world.schema import LayerStack


def layer_deps_dot(stack: LayerStack) -> str:
    lines = ["digraph layers {", "  rankdir=LR;"]
    for L in stack.layers:
        label = L.name or L.id
        lines.append(f'  "{L.id}" [label="{label}\\nz={L.z_index}"];')
    for L in stack.layers:
        for dep in L.deps:
            lines.append(f'  "{L.id}" -> "{dep}";')
    lines.append("}")
    return "\n".join(lines) + "\n"
