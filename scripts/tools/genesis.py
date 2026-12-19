#!/usr/bin/env python3
"""SDX Genesis utilities (CPU-friendly).

python -m scripts.tools genesis typography --image IMG --out OUT --text-layer "CAFE@40,40,64"
python -m scripts.tools genesis layers --image IMG --objects DIR/objects.json --out project.sdx
python -m scripts.tools genesis blender --out DIR [--width 512] [--height 512]
python -m scripts.tools genesis proof --prompt "exactly three red apples on a table"
python -m scripts.tools genesis ora --project project.sdx --out out.ora
python -m scripts.tools genesis counterfactual --out DIR
python -m scripts.tools genesis route "add exact text to the sign"
python -m scripts.tools genesis style-dna --image IMG --out style.sdxstyle
python -m scripts.tools genesis immune --image IMG
python -m scripts.tools genesis events
python -m scripts.tools genesis project-info project.sdx
python -m scripts.tools genesis psd --project project.sdx --out out.psd
python -m scripts.tools genesis council --image IMG [--intent TEXT]
python -m scripts.tools genesis film-dna --image IMG --out film.sdxfilm
python -m scripts.tools genesis material-dna --image IMG --out mat.sdxmat
python -m scripts.tools genesis export-pack --project project.sdx --out DIR --stem name
python -m scripts.tools genesis attention --image IMG --out heat.png
python -m scripts.tools genesis storyboard --objective "TEXT"
python -m scripts.tools genesis dna-bundle --image IMG --out bundle.sdxdna [--prompt TEXT]
python -m scripts.tools genesis lighting-dna --image IMG --out light.sdxlight
python -m scripts.tools genesis aspects --image IMG --out DIR [--scale 0.25]
python -m scripts.tools genesis negatives [--categories anatomy,text]
python -m scripts.tools genesis edges --image IMG --out edges.png
python -m scripts.tools genesis polish --image IMG --out OUT
python -m scripts.tools genesis beats --premise TEXT [--title TITLE]
python -m scripts.tools genesis capabilities
python -m scripts.tools genesis look --image IMG --out OUT --name cinema
python -m scripts.tools genesis checklist project.sdx
python -m scripts.tools genesis batch-look --name sepia --out DIR IMG [IMG ...]
python -m scripts.tools genesis audio-smoke [--steps N]
python -m scripts.tools genesis audio-sample [--steps N]
python -m scripts.tools genesis continuity --frames DIR
python -m scripts.tools genesis scene-cuts --frames DIR [--thresh F]
python -m scripts.tools genesis scene-edit --out DIR [--frames 12]
python -m scripts.tools genesis counterfactual-event --out DIR [--ball red] [--set restitution=0.8]
python -m scripts.tools genesis lab make --out DIR [--n 40000]
python -m scripts.tools genesis lab train --data DIR --cond entity|caption --out RUN.pt [--steps 6000] [--seed 0]
python -m scripts.tools genesis lab eval --runs RUN.pt [RUN.pt ...] --out DIR [--worlds 256] [--noise-seeds 3]
python -m scripts.tools genesis flow --prompt TEXT --out DIR [--style-dna FILE] [--rag-jsonl FILE] [--ckpt FILE]
python -m scripts.tools genesis project-undo project.sdx
python -m scripts.tools genesis backends
python -m scripts.tools genesis kernelforge [--cuda]
python -m scripts.tools genesis genome MANIFEST.jsonl
python -m scripts.tools genesis nexus project.sdx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _typography(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.typography import (
        composite_text_layers,
        load_text_layout,
        parse_text_layer_spec,
        verify_text_with_ocr,
    )

    p = argparse.ArgumentParser(description="Composite deterministic text layers onto an image.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--text-layer", action="append", default=[], metavar="TEXT@x,y,size[,font]")
    p.add_argument("--text-layout", default="")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)
    specs = [parse_text_layer_spec(s) for s in args.text_layer]
    if args.text_layout:
        specs.extend(load_text_layout(args.text_layout))
    if not specs:
        p.error("give --text-layer and/or --text-layout")
    img = Image.open(args.image).convert("RGB")
    composed, _, meta = composite_text_layers(img, specs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    composed.save(args.out, format="PNG")
    print(json.dumps(meta, indent=2))
    if args.verify:
        expected = " ".join(s.text for s in specs)
        print(json.dumps(verify_text_with_ocr(composed, expected), indent=2))
    print(f"Wrote {args.out}")
    return 0


def _layers(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.layers import export_layer_stack, layers_from_objectspace, stack_summary

    p = argparse.ArgumentParser(description="Build Neural Layer Engine v0 stack from ObjectSpace.")
    p.add_argument("--image", required=True)
    p.add_argument("--objects", required=True, help="objects.json from scripts.tools objects")
    p.add_argument("--out", required=True, help=".sdx project directory")
    p.add_argument("--prompt", default="")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    img = Image.open(args.image).convert("RGB")
    stack, layer_images, world = layers_from_objectspace(img, args.objects)
    path = export_layer_stack(
        args.out,
        stack,
        layer_images,
        world=world,
        rgb=img,
        prompt=args.prompt,
        seed=args.seed,
    )
    print(stack_summary(stack))
    print(f"Wrote {path / 'project.json'}")
    return 0


def _blender(argv: list[str]) -> int:
    from utils.tools.blender_adapter import render_control_passes

    p = argparse.ArgumentParser(description="Render Blender (or synthetic) control passes.")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--blender-bin", default="")
    p.add_argument("--no-synthetic", action="store_true", help="Fail if Blender is missing")
    args = p.parse_args(argv)
    result = render_control_passes(
        args.out,
        width=args.width,
        height=args.height,
        blender_bin=args.blender_bin or None,
        synthetic_fallback=not args.no_synthetic,
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "message": result.message,
                "passes": {k: str(v) for k, v in result.passes.items()},
                "control_argv": result.control_argv(),
            },
            indent=2,
        )
    )
    return 0 if result.passes else 1


def _project_info(argv: list[str]) -> int:
    from utils.world import load_project

    p = argparse.ArgumentParser(description="Print .sdx project.json summary.")
    p.add_argument("project")
    args = p.parse_args(argv)
    proj = load_project(args.project)
    print(json.dumps(proj.to_dict(), indent=2))
    return 0


def _proof(argv: list[str]) -> int:
    from utils.world.compiler import evaluate_proof, world_from_prompt

    p = argparse.ArgumentParser(description="Compile Visual Proof checklist from a prompt (Blueprint planners).")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="")
    p.add_argument("--out", default="", help="Optional JSON path")
    args = p.parse_args(argv)
    world, proof = world_from_prompt(args.prompt, negative=args.negative)
    evaluate_proof(proof)
    doc = {"world": world.to_dict(), "proof": proof.to_dict()}
    text = json.dumps(doc, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


def _ora(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.export_ora import write_ora
    from utils.world import load_project

    p = argparse.ArgumentParser(description="Export a .sdx project to OpenRaster (.ora).")
    p.add_argument("--project", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    proj = load_project(args.project)
    if proj.layers is None or proj.root is None:
        p.error("project has no layers")
    layer_images = {}
    for L in proj.layers.layers:
        if L.rgba_ref and (proj.root / L.rgba_ref).is_file():
            layer_images[L.id] = Image.open(proj.root / L.rgba_ref)
    rgb = None
    if (proj.root / proj.rgb_ref).is_file():
        rgb = Image.open(proj.root / proj.rgb_ref)
    path = write_ora(args.out, proj.layers, layer_images, merged=rgb, meta={"prompt": proj.prompt})
    print(f"Wrote {path}")
    return 0


def _counterfactual(argv: list[str]) -> int:
    from data.counterfactual import synthesize_curriculum

    p = argparse.ArgumentParser(description="Write synthetic counterfactual visual curriculum pairs.")
    p.add_argument("--out", required=True)
    p.add_argument("--n-per-change", type=int, default=2)
    args = p.parse_args(argv)
    pairs = synthesize_curriculum(args.out, n_per_change=args.n_per_change)
    print(f"Wrote {len(pairs)} pairs under {args.out}")
    return 0


def _route(argv: list[str]) -> int:
    from utils.tools.hve import route_request

    p = argparse.ArgumentParser(description="Hybrid Visual Engine: route an intent to a tool.")
    p.add_argument("intent", nargs="+")
    args = p.parse_args(argv)
    print(json.dumps(route_request(" ".join(args.intent)).to_dict(), indent=2))
    return 0


def _regen(argv: list[str]) -> int:
    from utils.generation.layers import layer_regen_command

    p = argparse.ArgumentParser(description="Print sample.py argv to regen one ObjectSpace object.")
    p.add_argument("--objects", required=True)
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--dry-run", action="store_true", default=True)
    args = p.parse_args(argv)
    cmd = layer_regen_command(args.objects, args.id, prompt=args.prompt, ckpt=args.ckpt, out_path=args.out or None)
    print(json.dumps(cmd, indent=2))
    return 0


def _style_dna(argv: list[str]) -> int:
    from utils.prompt.style_dna import attributes_to_prompt_hints, extract_style_dna, save_sdxstyle

    p = argparse.ArgumentParser(description="Extract factorized Style DNA heuristics from an image.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--name", default="extracted")
    args = p.parse_args(argv)
    dna = extract_style_dna(args.image, name=args.name)
    print(json.dumps(dna.to_dict(), indent=2))
    print("hints:", attributes_to_prompt_hints(dna))
    if args.out:
        path = save_sdxstyle(args.out, dna)
        print(f"Wrote {path}")
    return 0


def _immune(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.immune import scan_rgb

    p = argparse.ArgumentParser(description="Scan an image for likely generation defects.")
    p.add_argument("--image", required=True)
    args = p.parse_args(argv)
    report = scan_rgb(Image.open(args.image))
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if not report.intervene else 1


def _events(argv: list[str]) -> int:
    from utils.world.event_graph import example_glass_drop

    p = argparse.ArgumentParser(description="Print the canonical glass-drop multimodal event graph.")
    p.parse_args(argv)
    g = example_glass_drop()
    tl = g.to_timeline()
    print(
        json.dumps(
            {"graph": g.to_dict(), "break_frame": tl.frame("break_0"), "break_sample": tl.sample("break_0")}, indent=2
        )
    )
    return 0


def _mistakes(argv: list[str]) -> int:
    from data.mistake_bank import synthesize_bank

    p = argparse.ArgumentParser(description="Write synthetic mistake-first defect bank.")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    ex = synthesize_bank(args.out)
    print(f"Wrote {len(ex)} examples under {args.out}")
    return 0


def _intent(argv: list[str]) -> int:
    from utils.prompt.creative_intent import build_intent_graph, plan_intention

    p = argparse.ArgumentParser(description="Heuristic artistic intention / emotional DNA plan.")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="", help="Negative prompt recorded as a hard restriction on the v1 graph.")
    p.add_argument("--graph", action="store_true", help="Emit sdx.creative_intent.v1 instead of the v0 sketch.")
    args = p.parse_args(argv)
    payload = (
        build_intent_graph(args.prompt, negative_prompt=args.negative).to_dict()
        if args.graph
        else plan_intention(args.prompt).to_dict()
    )
    print(json.dumps(payload, indent=2))
    return 0


def _curriculum(argv: list[str]) -> int:
    from training.curriculum import curriculum_manifest

    p = argparse.ArgumentParser(description="Print visual textbook curriculum manifest.")
    p.parse_args(argv)
    print(json.dumps(curriculum_manifest(), indent=2))
    return 0


def _psd(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.export_psd import write_psd
    from utils.world.project import load_project

    p = argparse.ArgumentParser(description="Export .sdx layer stack to minimal PSD.")
    p.add_argument("--project", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    proj = load_project(args.project)
    if proj.layers is None or not proj.layers.layers:
        print("project has no layer stack", file=sys.stderr)
        return 1
    stack = proj.layers
    root = Path(args.project)
    layer_images = {}
    for L in stack.layers:
        ref = L.rgba_ref or f"layers/{L.id}.png"
        ip = root / ref
        if ip.is_file():
            layer_images[L.id] = Image.open(ip)
    path = write_psd(args.out, stack, layer_images)
    print(f"Wrote {path}")
    return 0


def _council(argv: list[str]) -> int:
    from PIL import Image
    from utils.agentic.creative_council import convene

    p = argparse.ArgumentParser(description="Heuristic creative council critique.")
    p.add_argument("--image", required=True)
    p.add_argument("--intent", default="")
    args = p.parse_args(argv)
    report = convene(Image.open(args.image), intent=args.intent or None)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _film_dna(argv: list[str]) -> int:
    from PIL import Image
    from utils.prompt.film_dna import extract_film_dna, save_film_dna

    p = argparse.ArgumentParser(description="Extract film/camera DNA.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    dna = extract_film_dna(Image.open(args.image))
    save_film_dna(dna, args.out)
    print(json.dumps(dna.to_dict(), indent=2))
    return 0


def _material_dna(argv: list[str]) -> int:
    from PIL import Image
    from utils.prompt.material_dna import extract_material_dna, save_material_dna

    p = argparse.ArgumentParser(description="Extract material DNA.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    dna = extract_material_dna(Image.open(args.image))
    save_material_dna(dna, args.out)
    print(json.dumps(dna.to_dict(), indent=2))
    return 0


def _export_pack(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.batch_export import export_pack
    from utils.world.project import load_project

    p = argparse.ArgumentParser(description="Batch export PNG/ORA/PSD from .sdx layers.")
    p.add_argument("--project", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stem", default="export")
    args = p.parse_args(argv)
    proj = load_project(args.project)
    if proj.layers is None:
        print("project has no layer stack", file=sys.stderr)
        return 1
    stack = proj.layers
    root = Path(args.project)
    layer_images = {}
    for L in stack.layers:
        ref = L.rgba_ref or f"layers/{L.id}.png"
        ip = root / ref
        if ip.is_file():
            layer_images[L.id] = Image.open(ip)
    report = export_pack(args.out, args.stem, stack, layer_images)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if not report.errors else 1


def _attention(argv: list[str]) -> int:
    from PIL import Image
    from utils.quality.attention_map import attention_heatmap, focal_balance_score

    p = argparse.ArgumentParser(description="Composition attention heatmap.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    heat = attention_heatmap(Image.open(args.image))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    heat.save(args.out)
    print(json.dumps(focal_balance_score(heat), indent=2))
    print(f"Wrote {args.out}")
    return 0


def _storyboard(argv: list[str]) -> int:
    from pipelines.video.shot_list import plan_shot_list
    from pipelines.video.storyboard_bridge import shots_to_timeline

    p = argparse.ArgumentParser(description="Plan shot list and bridge to Timeline.")
    p.add_argument("--objective", required=True)
    p.add_argument("--title", default="untitled")
    args = p.parse_args(argv)
    sl = plan_shot_list(args.objective, title=args.title)
    tl, report = shots_to_timeline(sl)
    print(json.dumps({"shot_list": sl.to_dict(), "timeline": tl.to_dict(), "bridge": report.to_dict()}, indent=2))
    return 0


def _dna_bundle(argv: list[str]) -> int:
    from PIL import Image
    from utils.prompt.dna_bundle import extract_bundle, save_bundle

    p = argparse.ArgumentParser(description="Extract bundled Style/Film/Material/Lighting/Emotion DNA.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", default="")
    args = p.parse_args(argv)
    bundle = extract_bundle(Image.open(args.image), prompt=args.prompt)
    save_bundle(bundle, args.out)
    print(json.dumps(bundle.to_dict(), indent=2))
    return 0


def _lighting_dna(argv: list[str]) -> int:
    from PIL import Image
    from utils.prompt.lighting_dna import extract_lighting_dna, save_lighting_dna

    p = argparse.ArgumentParser(description="Extract lighting DNA.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    dna = extract_lighting_dna(Image.open(args.image))
    save_lighting_dna(dna, args.out)
    print(json.dumps(dna.to_dict(), indent=2))
    return 0


def _aspects(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.aspect_pack import export_aspects

    p = argparse.ArgumentParser(description="Smart-crop into common aspect ratios.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stem", default="aspect")
    p.add_argument("--scale", type=float, default=0.25)
    args = p.parse_args(argv)
    report = export_aspects(Image.open(args.image), args.out, stem=args.stem, scale=args.scale)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _negatives(argv: list[str]) -> int:
    from utils.prompt.negative_bank import NegativeBank

    p = argparse.ArgumentParser(description="Compose negative prompt from bank categories.")
    p.add_argument("--categories", default="", help="Comma-separated; default=all")
    args = p.parse_args(argv)
    bank = NegativeBank()
    cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    print(bank.compose(*cats) if cats else bank.compose())
    return 0


def _edges(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.edge_detect import edge_detect

    p = argparse.ArgumentParser(description="Edge map (Pillow FIND_EDGES, a Laplacian) for control conditioning.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--invert", action="store_true")
    args = p.parse_args(argv)
    out = edge_detect(Image.open(args.image), invert=args.invert)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"Wrote {args.out}")
    return 0


def _polish(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.finish_chain import default_polish_chain, run_chain

    p = argparse.ArgumentParser(description="CPU polish chain (local contrast + unsharp).")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out, report = run_chain(Image.open(args.image), default_polish_chain())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(json.dumps(report.to_dict(), indent=2))
    print(f"Wrote {args.out}")
    return 0


def _beats(argv: list[str]) -> int:
    from utils.world.beat_sheet import beats_to_intent, beats_to_shot_list, default_three_act

    p = argparse.ArgumentParser(description="Three-act beat sheet → shots + creative intent.")
    p.add_argument("--premise", required=True)
    p.add_argument("--title", default="untitled")
    args = p.parse_args(argv)
    sheet = default_three_act(args.title, args.premise)
    sl = beats_to_shot_list(sheet)
    payload = beats_to_intent(sheet)
    payload["shot_list"] = sl.to_dict()
    print(json.dumps(payload, indent=2))
    return 0


def _capabilities(argv: list[str]) -> int:
    from utils.world.capability_matrix import matrix
    from utils.world.capability_scan import scan_modules
    from utils.world.idea_index import index_report

    p = argparse.ArgumentParser(description="Print Genesis capability matrix JSON.")
    p.add_argument("--modules", action="store_true", help="Also list scanned Genesis module paths")
    p.add_argument("--scan", action="store_true", help="Include filesystem module counts by root")
    args = p.parse_args(argv)
    payload = matrix()
    if args.modules:
        payload["modules"] = index_report()
    if args.scan:
        payload["scan"] = scan_modules()
    print(json.dumps(payload, indent=2))
    return 0


def _look(argv: list[str]) -> int:
    from PIL import Image
    from utils.generation.look_stack import apply_look, list_looks

    p = argparse.ArgumentParser(description="Apply a named CPU look preset.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True, help=f"one of {list_looks()}")
    args = p.parse_args(argv)
    out = apply_look(Image.open(args.image), args.name)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"Wrote {args.out}")
    return 0


def _checklist(argv: list[str]) -> int:
    from utils.world.export_checklist import check_project

    p = argparse.ArgumentParser(description="Pre-export checklist for a .sdx project.")
    p.add_argument("project")
    args = p.parse_args(argv)
    report = check_project(args.project)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


def _batch_look(argv: list[str]) -> int:
    from utils.generation.batch_look import batch_look
    from utils.generation.look_stack import list_looks

    p = argparse.ArgumentParser(description="Apply a look preset to many images.")
    p.add_argument("--name", required=True, help=f"one of {list_looks()}")
    p.add_argument("--out", required=True)
    p.add_argument("images", nargs="+")
    args = p.parse_args(argv)
    written = batch_look(args.images, args.out, name=args.name)
    print(json.dumps([str(p) for p in written], indent=2))
    return 0


def _audio_smoke(argv: list[str]) -> int:
    from training.audio_dit_hooks import smoke_train

    p = argparse.ArgumentParser(description="CPU smoke train for AudioDiT (untrained scaffold).")
    p.add_argument("--steps", type=int, default=3)
    args = p.parse_args(argv)
    report = smoke_train(steps=args.steps)
    print(json.dumps(report, indent=2))
    return 0


def _audio_sample(argv: list[str]) -> int:
    from training.audio_cfg_sample import smoke_cfg_sample
    from training.audio_dit_sample import smoke_sample

    p = argparse.ArgumentParser(description="CPU Euler sample from untrained AudioDiT.")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", action="store_true", help="Use CFG+cosine schedule smoke path")
    args = p.parse_args(argv)
    if args.cfg:
        print(json.dumps(smoke_cfg_sample(), indent=2))
    else:
        print(json.dumps(smoke_sample(steps=args.steps), indent=2))
    return 0


def _continuity(argv: list[str]) -> int:
    from PIL import Image
    from pipelines.video.frame_continuity import audit_sequence

    p = argparse.ArgumentParser(description="Audit consecutive frames for continuity jumps.")
    p.add_argument("--frames", required=True, help="Directory of frame images (sorted by name)")
    args = p.parse_args(argv)
    root = Path(args.frames)
    paths = sorted([p for p in root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(paths) < 2:
        print(json.dumps({"hits": [], "error": "need >=2 frames"}, indent=2))
        return 1
    frames = [Image.open(p) for p in paths]
    hits = audit_sequence(frames)
    print(json.dumps({"frames": [p.name for p in paths], "hits": [h.to_dict() for h in hits]}, indent=2))
    return 0


def _scene_cuts(argv: list[str]) -> int:
    from PIL import Image
    from pipelines.video.scene_cut import detect_cuts

    p = argparse.ArgumentParser(description="Detect hard cuts in a frame directory.")
    p.add_argument("--frames", required=True)
    p.add_argument("--thresh", type=float, default=35.0)
    p.add_argument("--video", default="", help="Optional video path; PySceneDetect cuts are added when installed")
    args = p.parse_args(argv)
    root = Path(args.frames)
    paths = sorted([p for p in root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    frames = [Image.open(p) for p in paths]
    cuts = detect_cuts(frames, thresh=args.thresh)
    payload = {"frames": [p.name for p in paths], "cuts": [c.to_dict() for c in cuts]}
    if args.video:
        try:
            from scenedetect import ContentDetector, detect

            scenes = detect(args.video, ContentDetector())
            payload["pyscenedetect"] = [[s[0].get_frames(), s[1].get_frames()] for s in scenes]
        except Exception as exc:
            payload["pyscenedetect_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(payload, indent=2))
    return 0


def _scene_edit(argv: list[str]) -> int:
    from pipelines.scene_edit import animate, build, demo_path, demo_world
    from pipelines.video.controls import _write_wav
    from pipelines.video.frame_continuity import audit_sequence

    p = argparse.ArgumentParser(
        description="Challenge B: move one sphere through a scene; re-render only what depends on it; "
        "commit each frame only if image, geometry and audio checks pass."
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, default=12)
    args = p.parse_args(argv)
    if args.frames < 1:
        p.error("--frames must be at least 1")
    scene = build(demo_world())
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    scene.composite().save(args.out / "before.png")
    _write_wav(args.out / "before.wav", scene.mix().T, sr=scene.camera.sample_rate)
    frames, reports = animate(scene, "red", demo_path(args.frames))
    for i, frame in enumerate(frames):
        frame.save(args.out / "frames" / f"frame_{i:03d}.png")
    scene.composite().save(args.out / "after.png")
    _write_wav(args.out / "after.wav", scene.mix().T, sr=scene.camera.sample_rate)
    summary = {
        "committed": sum(r.ok for r in reports),
        "frames": args.frames,
        "rendered_per_move": sorted({len(r.rendered) for r in reports}),
        "full_render_nodes": reports[-1].full_nodes,
        "failed_checks": [[i, k] for i, r in enumerate(reports) for k, c in r.checks.items() if not c["ok"]],
        "continuity_hits": [h.to_dict() for h in audit_sequence(frames)] if len(frames) > 1 else [],
        "out": str(args.out),
    }
    report = {**summary, "moves": [r.checks for r in reports]}
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["committed"] == args.frames else 1


def _counterfactual_event(argv: list[str]) -> int:
    from fractions import Fraction

    from pipelines.counterfactual_event import CAUSES, demo_world, intervene
    from pipelines.video.controls import _write_wav

    p = argparse.ArgumentParser(
        description="Challenge F: drop two balls, change one cause of one ball, and commit the counterfactual "
        "only if everything it changed lies in that cause's future and nothing else moved."
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ball", default="red", help="red (wood, left) or blue (steel, right, dropped later)")
    p.add_argument("--set", default="restitution=0.8", metavar="CAUSE=VALUE", help=f"one of: {', '.join(CAUSES)}")
    args = p.parse_args(argv)
    name, _, raw = args.set.partition("=")
    try:
        value = raw if name == "material" else Fraction(raw) if name == "release" else float(raw)
        report = intervene(demo_world(), args.ball, **{name: value})
    except (KeyError, ValueError, ZeroDivisionError) as err:
        p.error(f"--ball {args.ball} --set {args.set}: {err}")
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, clip in (("factual", report.factual), ("counterfactual", report.counterfactual)):
        rgb = [frame.convert("RGB") for frame in clip.frames]
        ms = round(1000 / clip.timeline.fps)
        rgb[0].save(args.out / f"{tag}.gif", save_all=True, append_images=rgb[1:], duration=ms, loop=0)
        _write_wav(args.out / f"{tag}.wav", clip.mix().T, sr=clip.camera.sample_rate)
    checks = report.checks
    summary = {
        "status": report.transaction.status,
        "edit": {args.ball: {name: raw}},
        "failed_checks": [k for k, c in checks.items() if not c["ok"]],
        "changed_events": len(checks["other_events_unchanged"]["changed"]),
        "first_changed_frame": checks["frames_causal"]["first_changed_frame"],
        "first_changed_sample": checks["mix_causal"]["first_changed_sample"],
        "pixels_changed_outside_footprint": checks["rest_of_scene_unchanged"]["pixels_changed_outside_footprint"],
        "out": str(args.out),
    }
    timelines = {
        "factual": report.factual.timeline.to_dict(),
        "counterfactual": report.counterfactual.timeline.to_dict(),
    }
    full = {**summary, "transaction": report.transaction.to_dict(), "timelines": timelines}
    (args.out / "report.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if report.ok else 1


def _lab(argv: list[str]) -> int:
    import time

    import numpy as np
    from PIL import Image
    from pipelines import genesis_lab as lab

    p = argparse.ArgumentParser(
        prog="genesis lab",
        description="Genesis toy experiment (docs/genesis/GENESIS_POC.md): does conditioning on persistent entity "
        "tokens beat the same facts as a flat caption at preserving, editing and re-viewing a scene?",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="render the training set to OUT/train.npz")
    mk.add_argument("--out", required=True, type=Path)
    mk.add_argument("--n", type=int, default=40_000)
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--workers", type=int, default=4)
    tr = sub.add_parser("train", help="train one conditioning on DATA/train.npz")
    tr.add_argument("--data", required=True, type=Path)
    tr.add_argument("--cond", required=True, choices=lab.CONDITIONINGS)
    tr.add_argument("--out", required=True, type=Path, help="checkpoint path")
    tr.add_argument("--steps", type=int, default=6000)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--width", type=int, default=256)
    tr.add_argument("--depth", type=int, default=8)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--max-minutes", type=float, default=25.0)
    ev = sub.add_parser("eval", help="score checkpoints on held-out paired interventions")
    ev.add_argument("--runs", required=True, nargs="+", type=Path)
    ev.add_argument("--out", required=True, type=Path, help="report directory")
    ev.add_argument("--worlds", type=int, default=256)
    ev.add_argument("--noise-seeds", type=int, default=3)
    ev.add_argument("--steps", type=int, default=32)
    ev.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    if args.cmd == "make":
        if args.n < 1 or args.workers < 1:
            p.error("--n and --workers must be at least 1")
        start = time.perf_counter()
        arrays = lab.make_train(args.n, args.seed, workers=args.workers)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(args.out / "train.npz", **arrays)
        took = round(time.perf_counter() - start, 1)
        print(json.dumps({"scenes": args.n, "seed": args.seed, "seconds": took, "out": str(args.out / "train.npz")}))
        return 0

    if args.cmd == "train":
        try:
            summary = lab.train(
                args.data,
                args.cond,
                args.out,
                steps=args.steps,
                batch=args.batch,
                lr=args.lr,
                seed=args.seed,
                width=args.width,
                depth=args.depth,
                device=args.device,
                max_minutes=args.max_minutes,
            )
        except ValueError as err:
            p.error(str(err))
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k != "loss_curve"} | {"last_loss": summary["loss_curve"][-1:]}
            )
        )
        return 0 if summary["steps_done"] == args.steps else 1

    if min(args.worlds, args.noise_seeds, args.steps) < 1:
        p.error("--worlds, --noise-seeds and --steps must be at least 1")
    items = lab.eval_set(args.worlds)
    empty = lab.empty_floor_psnr(items)
    runs, by_mode, samples = [], {m: [] for m in lab.CONDITIONINGS}, {}
    for path in args.runs:
        model, summary = lab.load(path, args.device)
        stats, images = lab.evaluate(model, items, noise_seeds=args.noise_seeds, steps=args.steps, device=args.device)
        mode = summary["config"]["mode"]
        runs.append(
            {"run": str(path), "train": {k: v for k, v in summary.items() if k != "loss_curve"}, "metrics": stats}
        )
        by_mode[mode].append({k: v["mean"] for k, v in stats.items()})
        samples.setdefault(mode, images)  # first run of each conditioning
    spread = {
        mode: {
            k: {f: float(fn([m[k] for m in ms])) for f, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))}
            for k in ms[0]
        }
        for mode, ms in by_mode.items()
        if ms
    }
    report = {"worlds": args.worlds, "noise_seeds": args.noise_seeds, "sampler_steps": args.steps, "by_mode": spread}
    if all(by_mode.values()):
        report["verdict"] = lab.verdict(by_mode, empty)
    report["runs"] = runs
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []  # per world: ground truth (base, color, move, view), then each conditioning's samples
    for w in range(min(6, len(items))):
        rows.append(np.concatenate([items[w][c][2].image for c in lab.CONDITIONS], 1))
        rows += [np.concatenate(list(imgs[w]), 1) for imgs in samples.values()]
    Image.fromarray(np.concatenate(rows, 0)).save(args.out / "samples.png")
    print(json.dumps(report.get("verdict", {"note": "verdict needs at least one run of each conditioning"}), indent=2))
    return 0


def _flow(argv: list[str]) -> int:
    from utils.world.workflow import run_flow

    p = argparse.ArgumentParser(
        description="Run the typed SDX Flow over intent, style, retrieval and optional sampling."
    )
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--style-dna", default="")
    p.add_argument("--rag-jsonl", default="")
    p.add_argument("--ckpt", default="", help="Local checkpoint. Omit to stop at needs-weights without sampling.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retries", type=int, default=1)
    args = p.parse_args(argv)
    run = run_flow(
        args.prompt,
        out_dir=args.out,
        negative=args.negative,
        style_dna=args.style_dna,
        rag_jsonl=args.rag_jsonl,
        ckpt=args.ckpt,
        seed=args.seed,
        retries=args.retries,
    )
    print(json.dumps(run.to_dict(), indent=2))
    failed = [n.id for n in run.nodes if n.status in {"failed", "blocked"}]
    return 1 if failed else 0


def _project_undo(argv: list[str]) -> int:
    from utils.world.project import load_project, undo_project

    p = argparse.ArgumentParser(description="Restore the latest .sdx history snapshot.")
    p.add_argument("project")
    args = p.parse_args(argv)
    root = undo_project(args.project)
    proj = load_project(root)
    print(json.dumps({"root": str(root), "prompt": proj.prompt, "seed": proj.seed}, indent=2))
    return 0


def _backends(argv: list[str]) -> int:
    from utils.accel.fluxcore import backend_report

    argparse.ArgumentParser(description="Print FluxCore backend availability.").parse_args(argv)
    print(json.dumps(backend_report(), indent=2))
    return 0


def _kernelforge(argv: list[str]) -> int:
    from utils.accel.kernelforge import verify_kernels

    p = argparse.ArgumentParser(description="Check optional kernels against the Torch/NumPy reference.")
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args(argv)
    print(json.dumps(verify_kernels(cuda=bool(args.cuda)), indent=2))
    return 0


def _memflow(argv: list[str]) -> int:
    from utils.accel.memflow import memory_report

    argparse.ArgumentParser(description="Print the current PyTorch memory snapshot.").parse_args(argv)
    print(json.dumps(memory_report(), indent=2))
    return 0


def _ecocompute(argv: list[str]) -> int:
    from utils.accel.ecocompute import energy_snapshot

    argparse.ArgumentParser(description="Print one NVML power and utilization sample.").parse_args(argv)
    print(json.dumps(energy_snapshot(), indent=2))
    return 0


def _genome(argv: list[str]) -> int:
    from data.datagenome import caption_genome

    p = argparse.ArgumentParser(description="Count caption tokens in a JSONL manifest.")
    p.add_argument("jsonl", type=Path)
    args = p.parse_args(argv)
    print(json.dumps(caption_genome(args.jsonl), indent=2))
    return 0


def _hardmine(argv: list[str]) -> int:
    from data.hardmine import rank_hard_examples

    p = argparse.ArgumentParser(description="Rank manifest rows by missing captions or low weight.")
    p.add_argument("jsonl", type=Path)
    p.add_argument("--limit", type=int, default=20)
    args = p.parse_args(argv)
    print(json.dumps(rank_hard_examples(args.jsonl, limit=args.limit), indent=2))
    return 0


def _latent_store(argv: list[str]) -> int:
    from data.latentstore import store_array

    p = argparse.ArgumentParser(description="Write optional Zarr/LMDB/Zstandard/LZ4 copies of an array file.")
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(store_array(args.src, args.out), indent=2))
    return 0


def _nexus(argv: list[str]) -> int:
    from utils.world.nexus import nexus_document

    p = argparse.ArgumentParser(description="Print the shared Nexus view of a .sdx project.")
    p.add_argument("project")
    args = p.parse_args(argv)
    print(json.dumps(nexus_document(args.project), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    dispatch = {
        "typography": _typography,
        "layers": _layers,
        "blender": _blender,
        "project-info": _project_info,
        "project_info": _project_info,
        "proof": _proof,
        "ora": _ora,
        "counterfactual": _counterfactual,
        "route": _route,
        "regen": _regen,
        "style-dna": _style_dna,
        "style_dna": _style_dna,
        "immune": _immune,
        "events": _events,
        "mistakes": _mistakes,
        "intent": _intent,
        "curriculum": _curriculum,
        "psd": _psd,
        "council": _council,
        "film-dna": _film_dna,
        "film_dna": _film_dna,
        "material-dna": _material_dna,
        "material_dna": _material_dna,
        "export-pack": _export_pack,
        "export_pack": _export_pack,
        "attention": _attention,
        "storyboard": _storyboard,
        "dna-bundle": _dna_bundle,
        "dna_bundle": _dna_bundle,
        "lighting-dna": _lighting_dna,
        "lighting_dna": _lighting_dna,
        "aspects": _aspects,
        "negatives": _negatives,
        "edges": _edges,
        "polish": _polish,
        "beats": _beats,
        "capabilities": _capabilities,
        "look": _look,
        "checklist": _checklist,
        "batch-look": _batch_look,
        "batch_look": _batch_look,
        "audio-smoke": _audio_smoke,
        "audio_smoke": _audio_smoke,
        "audio-sample": _audio_sample,
        "audio_sample": _audio_sample,
        "continuity": _continuity,
        "scene-cuts": _scene_cuts,
        "scene_cuts": _scene_cuts,
        "scene-edit": _scene_edit,
        "scene_edit": _scene_edit,
        "counterfactual-event": _counterfactual_event,
        "counterfactual_event": _counterfactual_event,
        "lab": _lab,
        "flow": _flow,
        "project-undo": _project_undo,
        "project_undo": _project_undo,
        "backends": _backends,
        "kernelforge": _kernelforge,
        "memflow": _memflow,
        "ecocompute": _ecocompute,
        "genome": _genome,
        "hardmine": _hardmine,
        "latent-store": _latent_store,
        "latent_store": _latent_store,
        "nexus": _nexus,
    }
    if cmd not in dispatch:
        print(f"unknown genesis subcommand: {cmd}", file=sys.stderr)
        return 2
    return dispatch[cmd](rest)


if __name__ == "__main__":
    raise SystemExit(main())
