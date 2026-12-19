# Missing capability analysis

Date: 2026-12-19. Labels follow [README.md](README.md).

## Blocks every learned-quality claim

| Gap | Status | Why it matters |
|---|---|---|
| Trained SDX image checkpoint | missing | Sample/train paths exist; quality is unmeasured |
| Trained VideoDiT / AudioDiT | needs-weights | Architectures and trainers exist |
| Audio latent codec | missing | STFT tokens do not scale to long music |
| Genesis lab recorded result | experimental | Protocol written; run not recorded |

## Product subsystems that are only partly real

| Directive name | Current reality |
|---|---|
| Director | PromptStack + v0 intention sketch; collaborative modes missing |
| RAG | Optional prompt enrichment; not iterative multimodal research |
| Synapse | LoRA + reference tokens + ControlNet code; no adapter synthesis |
| Flow | Typed CPU runner exists (`utils/world/workflow.py`); generate still needs a local checkpoint |
| Oracle | Quality loop and some critics; not a full specialist suite |
| Canvas | `.sdx` v0 + layers/typography; no non-destructive editor UI |
| Muse | Lexical emotion heuristic |
| Geometry | Research multiview + Blender adapter |
| Arena | Tests and local benches; no frontier eval numbers |

## Explicitly not missing

WorldIR schemas, deterministic typography, scene-edit / counterfactual harnesses, DiT train/sample
CLIs, LoRA plumbing, regional boxes, and the child-safety scrape gate.

## Redundant

~1,321 unreachable helper modules. See [audit/wave_triage.md](audit/wave_triage.md).
