# Creative intelligence audit

Date: 2026-12-19. Reconciled against the current tree after the read-only creative-intelligence audit. No learned capability is `validated`.

## What is wired

| Surface | Path | Status | Notes |
|---|---|---|---|
| PromptStack / Blueprint / Style Genome | `utils/prompt/stack.py`, `blueprint.py`, `style.py` | unvalidated | Heuristic prompt and layout pipeline. Blueprint can emit JSON questions. A normal `sample.py` run does not stop to ask them. |
| Creative RAG | `utils/prompt/rag.py`, `sample_prompt.py` `--creative-rag` | partial | `--creative-rag` loads `--agentic-facts-json` and `--local-rag-jsonl` facts, passes them into `CreativeRAGOptimizer.optimize`, and appends `negative_additions` to `--negative-prompt` (`sample_prompt.py` 1022-1094). Assertion: `tests/test_sample.py::test_creative_rag_passes_facts_and_keeps_negative_additions`. `pretrained/Qwen3-14B` and `pretrained/moondream3-preview` are tokenizer/config scaffolds without weight blobs, so local Qwen/Moondream synthesis stays off. |
| Regional / ControlNet | `utils/generation/regional.py`, `models/conditioning.py` | needs-weights | Code path exists. No SDX control checkpoint ships. |
| LoRA | `models/lora.py` | unvalidated | Standard adapters. Dynamic adapter synthesis is missing. |
| Quality loop / critics | `utils/agentic/quality_loop.py`, `utils/quality/` | unvalidated | Bounded repair exists for some image critics. Not a full specialist suite. |
| Intention sketch v0 | `utils/prompt/creative_intent.py` `plan_intention` | partial | Lexical emotion/device heuristic. Default CLI: `python -m scripts.tools genesis intent`. |
| Creative Intent Graph v1 | `utils/prompt/creative_intent.py` `build_intent_graph` | partial | Typed heuristic sidecar: prompt, v0 emotion, lexical slot cues, negatives, unresolved names (`creative_intent.py` 165-214). CLI: `genesis intent --graph` (`genesis.py` 295-308) and `sample.py --write-intent` via `atomic_write_text` (`sample_run.py` 1773-1784). The sidecar is written before prompt composition. Generation still uses the prompt text. |
| `.sdx` project v0 | `utils/world/project.py` | unvalidated | Folder + `project.json`, written with `atomic_write_text`. Canvas undo is still missing. |
| Comfy export | `sample.py --export-comfy-workflow` | unvalidated | Writes a Comfy-style JSON of current args. Does not execute Comfy graphs. |
| Interview / perfect-gen | `utils/agentic/interview.py`, `scripts.tools agentic` | unvalidated | Sample applies taste only (`sample_prompt.py` 817-825). Interview questions stay on the agentic planner path. |
| Style DNA | `utils/prompt/style_dna.py`, `genesis style-dna` | partial | Heuristic extract on the Genesis CLI. Sample does not read `.sdxstyle`. |

## Earlier read-only claims that are now stale

- Sample `--creative-rag` skipped `facts=` and dropped `negative_additions`.
- `creative_intent.py` was only the v0 keyword sketch, and sample never imported it.
- `genesis intent` had no `--graph` flag.
- A versioned intent schema was entirely absent. `sdx.creative_intent.v1` now exists as the heuristic sidecar above.

## Still true

- The v1 graph is a keyword/heuristic sketch with typed slots. It does not ask questions, persist into `.sdx`, or condition the DiT.
- Creative RAG is still a single enrichment pass. `CreativeRAGEngine.enrich` does not call `retrieve_facts_for_query_local`.
- Intelligent questioning with information-gain stopping is missing. Blueprint questions and agentic interview exist off the default sample path.
- Interview is still off the default sample path. Style DNA is consumed by `sample.py --style-dna`. Flow runs from `genesis flow`.
- Typed Flow executes intent, style, retrieval, compose, optional generate, and critique. Generate stays `needs-weights` without a local checkpoint. Comfy JSON export still does not execute Comfy graphs.
- Dynamic adapter synthesis, Pose Studio, and a 3D scene editor remain missing.

## Wiring rule

`sample.py` already consumes PromptStack, optional RAG, regional boxes, ControlNet-style controls, and
the quality loop. New creative features should enter through those paths or through `scripts.tools genesis`,
not through a new unreachable helper.
