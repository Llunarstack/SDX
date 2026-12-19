"""Typed SDX Flow: a small DAG over existing sample stages.

The engine plans and runs CPU stages (intent, style DNA, local retrieval, prompt compose)
without a checkpoint. The generate stage calls ``sample.py`` only when a checkpoint file
exists. It never downloads weights and never claims a generated image when sampling cannot run.
Retries are bounded.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.world.atomic_write import atomic_write_text

FLOW_SCHEMA = "sdx.flow.v1"
_REPO = Path(__file__).resolve().parents[2]
_SAMPLE = _REPO / "sample.py"


@dataclass
class FlowNode:
    id: str
    kind: str
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"
    attempts: int = 0
    output: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "depends_on": list(self.depends_on),
            "status": self.status,
            "attempts": self.attempts,
            "output": dict(self.output),
            "error": self.error,
        }


@dataclass
class FlowRun:
    prompt: str
    nodes: list[FlowNode]
    retries: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FLOW_SCHEMA,
            "prompt": self.prompt,
            "retries": int(self.retries),
            "nodes": [n.to_dict() for n in self.nodes],
            "notes": [
                "generate stays needs-weights until a local checkpoint file is supplied",
                "this runner executes existing SDX stages; it is not a learned planner",
            ],
        }


def plan_flow(prompt: str, *, retries: int = 1) -> FlowRun:
    """Build the default image flow. Later nodes wait on earlier ones."""
    nodes = [
        FlowNode("intent", "intent"),
        FlowNode("style", "style", ["intent"]),
        FlowNode("retrieve", "retrieve", ["intent"]),
        FlowNode("compose", "compose", ["style", "retrieve"]),
        FlowNode("generate", "generate", ["compose"]),
        FlowNode("critique", "critique", ["generate"]),
    ]
    return FlowRun(prompt=(prompt or "").strip(), nodes=nodes, retries=max(0, int(retries)))


def _ready(node: FlowNode, done: dict[str, FlowNode]) -> bool:
    return all(done[dep].status in {"ok", "skipped", "needs-weights"} for dep in node.depends_on)


def _run_intent(run: FlowRun, negative: str) -> dict[str, Any]:
    from utils.prompt.creative_intent import apply_intent_graph, build_intent_graph, intent_questions

    graph = build_intent_graph(run.prompt, negative_prompt=negative)
    prompt, neg = apply_intent_graph(run.prompt, negative, graph)
    return {
        "graph": graph.to_dict(),
        "prompt": prompt,
        "negative_prompt": neg,
        "questions": intent_questions(graph),
    }


def _run_style(style_dna: str, prompt: str) -> dict[str, Any]:
    if not style_dna:
        return {"prompt": prompt, "skipped": True}
    from utils.prompt.style_dna import attributes_to_prompt_hints, load_sdxstyle

    hints = attributes_to_prompt_hints(load_sdxstyle(style_dna))
    applied = f"{prompt}, {hints}" if hints and hints.lower() not in prompt.lower() else prompt
    return {"prompt": applied, "hints": hints}


def _run_retrieve(rag_jsonl: str, prompt: str, top_k: int) -> dict[str, Any]:
    if not rag_jsonl:
        return {"prompt": prompt, "facts": [], "skipped": True}
    from utils.prompt.rag import retrieve_facts_for_query_local

    facts = retrieve_facts_for_query_local(prompt, rag_jsonl, top_k=top_k)
    return {"prompt": prompt, "facts": facts}


def _compose(nodes: dict[str, FlowNode]) -> dict[str, Any]:
    prompt = str(nodes["style"].output.get("prompt") or nodes["intent"].output.get("prompt") or "")
    facts = [str(f) for f in (nodes["retrieve"].output.get("facts") or []) if str(f).strip()]
    if facts:
        prompt = f"{prompt}, {', '.join(facts[:4])}"
    return {
        "prompt": prompt,
        "negative_prompt": str(nodes["intent"].output.get("negative_prompt") or ""),
        "facts": facts,
    }


def _generate(ckpt: str, out: Path, prompt: str, negative: str, seed: int) -> dict[str, Any]:
    ckpt_path = Path(ckpt) if ckpt else None
    if ckpt_path is None or not ckpt_path.is_file():
        return {"status": "needs-weights", "reason": "no local checkpoint file; sampling was not started"}
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(_SAMPLE),
        "--ckpt",
        str(ckpt_path),
        "--prompt",
        prompt,
        "--negative-prompt",
        negative,
        "--out",
        str(out),
        "--seed",
        str(int(seed)),
        "--apply-intent",
    ]
    proc = subprocess.run(cmd, cwd=str(_REPO), check=False, capture_output=True, text=True)
    if proc.returncode != 0 or not out.is_file():
        err = (proc.stderr or proc.stdout or "sample.py failed").strip()
        raise RuntimeError(err[-2000:])
    return {"status": "ok", "image": str(out)}


def _critique(image: str) -> dict[str, Any]:
    if not image or not Path(image).is_file():
        return {"status": "skipped", "reason": "no image to critique"}
    from PIL import Image

    from utils.generation.immune import scan_rgb

    report = scan_rgb(Image.open(image))
    return {"status": "ok", "intervene": bool(report.intervene), "report": report.to_dict()}


def run_flow(
    prompt: str,
    *,
    out_dir: str | Path,
    negative: str = "",
    style_dna: str = "",
    rag_jsonl: str = "",
    ckpt: str = "",
    seed: int = 42,
    retries: int = 1,
    rag_top_k: int = 4,
) -> FlowRun:
    """Execute the default flow. Each node retries at most ``retries`` extra times."""
    run = plan_flow(prompt, retries=retries)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done: dict[str, FlowNode] = {}
    image_path = out / "flow.png"
    budget = 1 + run.retries
    for node in run.nodes:
        if not _ready(node, done):
            node.status = "blocked"
            node.error = "dependency did not finish"
            done[node.id] = node
            continue
        last_error = ""
        for attempt in range(1, budget + 1):
            node.attempts = attempt
            try:
                if node.kind == "intent":
                    node.output = _run_intent(run, negative)
                elif node.kind == "style":
                    base = str(done["intent"].output.get("prompt") or run.prompt)
                    node.output = _run_style(style_dna, base)
                elif node.kind == "retrieve":
                    base = str(done["intent"].output.get("prompt") or run.prompt)
                    node.output = _run_retrieve(rag_jsonl, base, rag_top_k)
                elif node.kind == "compose":
                    node.output = _compose(done)
                elif node.kind == "generate":
                    composed = done["compose"].output
                    node.output = _generate(
                        ckpt,
                        image_path,
                        str(composed.get("prompt") or run.prompt),
                        str(composed.get("negative_prompt") or negative),
                        seed,
                    )
                elif node.kind == "critique":
                    gen = done["generate"].output
                    node.output = _critique(str(gen.get("image") or ""))
                else:
                    raise ValueError(f"unknown flow stage {node.kind}")
                reported = str(node.output.get("status") or "")
                if reported in {"needs-weights", "skipped"}:
                    node.status = reported
                elif node.output.get("skipped"):
                    node.status = "skipped"
                else:
                    node.status = "ok"
                last_error = ""
                break
            except Exception as exc:
                last_error = str(exc)
                node.error = last_error
        if last_error:
            node.status = "failed"
        done[node.id] = node
    atomic_write_text(out / "flow.json", json.dumps(run.to_dict(), indent=2, ensure_ascii=False))
    return run
