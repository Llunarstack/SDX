# SDX v15 Genesis — Phase 0 Repository Audit

Branch audited: `release/v15` (docs/pyproject still brand **v14**).
Honesty rule: feature names are not evidence of working systems.

Status codes:

| Code | Meaning |
|------|---------|
| **I+T** | Implemented with meaningful unit/integration tests |
| **I-U** | Implemented code path; not trained / no shipped weights |
| **Exp** | Experimental, optional, or partial wiring |
| **Scaffold** | Flag, stub, docs reference, or incomplete hook |
| **Missing** | Not present as a real subsystem |
| **Blocked** | Needs external tool or pretrained weights |

## Image stack (reuse)

| Area | Paths | Status | Notes |
|------|-------|--------|-------|
| DiT + flow matching train/sample | `train.py`, `sample.py`, `models/dit*.py`, `diffusion/` | I+T | No trained checkpoint ships in-tree |
| Style Genome | `utils/prompt/style.py` | I+T | Inference-time style invention |
| PromptStack | `utils/prompt/stack.py` | I+T | Staged prompt pipeline |
| Blueprint | `utils/prompt/blueprint.py` | I+T | Editable scene plan → prompt + boxes |
| ObjectSpace | `utils/generation/objectspace.py` | I+T | Masks + MDM inpaint; detector weights optional |
| Regional / ControlNet | `utils/generation/regional.py`, `models/conditioning.py` | I+T | Box layouts + control images |
| Critics / OCR / natural | `utils/quality/*`, `--natural`, `--ocr-fix` | I+T | TCIS hybrid loop is tool-level |
| 100 `--ideas` | `utils/ideas/` | I+T | Unvalidated on a trained SDX ckpt |
| Readiness / DPO / GRPO / LoRA | `training/`, `utils/training/preference.py`, `models/lora.py` | I+T | |
| Concept mastery / RSI | `scripts/tools/mastery.py`, `superior.py` | I+T | |
| Frontier image planning | `frontier/` | I+T | |

## Video / audio / 3D

| Area | Paths | Status | Notes |
|------|-------|--------|-------|
| Video scene / studio / VIDEOMAX | `pipelines/video/` | I+T | Orchestration strong |
| VideoDiT neural path | `models/video_dit.py`, `pipelines/video/neural_sample.py` | I-U / Exp | Needs weights + video VAE story |
| Audio Genome | `data/audio_audit.py` | I+T | Data gate only |
| Audio codec bench | `utils/audio/codec_bench.py` | I+T | Gate before training |
| Audio generator | `models/audio_dit.py` + `training/audio_dit_hooks.py` | I-U | Forward + smoke train; no shipped weights |
| Spatial / multiview | `frontier/multiview.py` | Exp | Unit-tested research; weak product CLI |

## Genesis proposals vs reality (pre Phase 1)

| Proposal | Pre-Phase-1 status | Action in Image Spine |
|----------|-------------------|------------------------|
| Visual Compiler / WorldIR | **I+T** `utils/world/` + Blueprint bridge | Discrete proof I+T; soft diff compiler Exp in `diff_compiler.py` |
| Neural Layer Engine | **I+T** `utils/generation/layers.py` v0 | Shadow deps are stubs (dirty flags only) |
| Deterministic typography | **I+T** `utils/generation/typography.py` | FreeType/Pillow; OCR verify hook |
| Blender / 3D pose conditioning | **I+T** / Blocked | `utils/tools/blender_adapter.py`; synthetic if no Blender |
| Editable `.sdx` project | **I+T** `utils/world/project.py` v0 | ORA + minimal PSD writers landed |
| Generation transactions | **I+T** `utils/world/transactions.py` | |
| `--genesis-ops` | **I+T** `utils/generation/genesis_ops.py` | Real dispatcher + cond marker |
| `native/rust/sdx-genesis-ops` | Scaffold (tree listing only) | Do not claim; Python ops first |
| Counterfactual learning | **I+T** `data/counterfactual.py` | Synthetic families; not trained causal model |
| Visual backtracking | **I+T** `utils/generation/backtrack.py` | Latent region rewind helpers |
| Self-evolving curriculum | Partial (mastery) + `training/curriculum.py` | Reuse mastery; textbook manifest I+T |
| NWOS multimodal OS | **I+T** `utils/world/nwos.py` | Session handles scaffold; not a full OS |
| Style DNA marketplace | Partial (Style Genome) | Reuse Style Genome |
| Creative Intelligence / Muse | Partial (frontier, art direction) | Deferred |

## Gaps that block “world intelligence” claims

1. No trained multimodal checkpoints in this checkout.
2. No shared persistent world state across image/video/audio/3D before Phase 1 contracts.
3. Neural video e2e and audio generation are not product-ready.
4. Marketing-shaped stubs (`genesis_ops` flag, missing Rust crate) must not be described as working systems.

## Dead-code measurement (2026-12-18)

AST scan of every `.py` outside `.venv`: is each untracked (new) module imported by any non-test file?
"Imported" is an upper bound on wired, because the importer can itself be reachable only from tests.

| Time (EST) | New modules | Imported by non-test code | Only by their own tests |
|------------|-------------|---------------------------|-------------------------|
| 18:40 | 300 | 89 | 207 (69%) |
| 18:58 | 644 | 146 | 490 (76%) |

A wave that adds one helper and one test raises the test-only share without adding a capability.
Wire a module into a product path or an integration challenge (such as `pipelines/scene_edit.py`)
before listing it as implemented.

## Name collisions (2026-12-18)

Full suite on the snapshot (`146ae93`) plus the `apply_vignette` alias: 2,689 passed, 20 failed,
14 collection errors (`pytest -m "not cuda"`, 136 s). Every Genesis failure has one cause: a later wave
wrote `utils/<area>/<name>.py` over an earlier wave's module of the same name, with a different API.
The files were untracked, so git has no copy of the earlier versions.

| What changed | Tests | Examples |
|--------------|-------|----------|
| Function gone (13 names in 10 modules) | 14 collection errors | `edge_detect.sobel_edges`, `noise_white.white_noise`, `clamp.clamp_int`, `border.add_matte`, `env_flags.flag` |
| Keyword no longer accepted (11 functions) | 15 | `sine_tone(hz=)` x5, `envelope_follower(sr=)` x2, `vibrato(rate_hz=)`, `limiter_simple(threshold=)`, `auto_levels(low_pct=)` |
| Channel order flipped | 3 | `mono_to_stereo`, `stereo_width`, `ensure_stereo` |

`test_internal_imports` failed on the same lost names, and `genesis edges` could not run. `focus_peaking`,
`sharpen_edges`, `noise_pink` and `noise_brown` did not import; `sidechain`, `contrast_stretch`, `chorus` and
`flanger` raised when called. No other non-test code imports these eight.

Stereo layout was a contradiction, not a rename: about 30 Genesis stereo helpers put channels first, `(2, n)`,
and five put them last, `(n, 2)`. Two functions named `pan_mono` (`utils/audio/stereo.py` and
`utils/audio/pan_mono.py`) returned opposite layouts.

**Fixed 2026-12-18 in `af1dffa`: 2,723 passed, 0 failed.**

- Old tests and callers use the current function (`edge_detect`, `noise_white`, `env_bool`, ...) or the module
  the lost name moved to (`clamp_int`, `remove_dc`, `letterbox`, `smootherstep`). Where nothing replaces a
  lost function (`ordered_dither`, `Clock`, `measure_prompt`), the test checks the module's current API.
- Calls use the new argument names. `sidechain` keeps seconds and converts them to the per-sample
  coefficients `envelope_follower` now takes; `chorus` and `flanger` convert ms to the seconds `vibrato`
  takes; `contrast_stretch` wraps `auto_contrast`, since `auto_levels` no longer takes percentiles.
- The five channels-last helpers use `(2, n)` ([CONTRACTS.md](CONTRACTS.md#audio-arrays)). Four constant-power
  pan functions remain (`stereo.pan_mono`, `pan_mono.pan_mono`, `pan_stereo`, `mono_to_stereo_pan`), a
  consolidation candidate.
- `edge_detect` was described as Sobel; Pillow's FIND_EDGES is a 3x3 Laplacian. The docstrings and CLI help say so.

A generator must check that `utils/<area>/<name>.py` is free before writing it.
`tests/test_internal_imports.py` catches a lost name; a changed signature fails only in a test that calls it.
The `chorus` and `flanger` breaks were hidden behind the `sine_tone` failure in their own tests.
`test_internal_imports.py::test_internal_calls_pass_accepted_arguments` now checks every call to an imported
repo function against the argument names and positional count it accepts. At `146ae93` it reports 28 bad
arguments: 21 in 13 tests and 7 in `chorus`, `flanger`, `sidechain` and `contrast_stretch`. After the fix it
reports none.

Older, separate failure, fixed: `test_image.py::test_wd_screen_drops_youth_rows` had failed since `92c48a0`
(2026-12-06). `tag_manifest` drops a row whose image is missing (fail closed); the test now expects that.

CI lint at `146ae93` failed `ruff format --check` (43 files from the snapshot) and `ruff check` (9 autofixable).
`69036c7` fixes both with the formatter and autofix only.

## Challenge F (2026-12-18)

`pipelines/counterfactual_event.py` is the §54 counterfactual event, built from the impact fixture's modes,
the Challenge B renderer, the timeline and transactions (I+T, deterministic). Seeded bugs are caught and
rolled back: rings a sample late, video a frame early or late, sprites drawn at the wrong height, an
unseeded backdrop, an edit that reaches the other ball. Video a frame late passed until contact times were
measured from the sprites. Video and stems still come from one timeline, so the checks test the renderer and
the synth against it; a learned generator would be judged by the same measurements.

Measured on the demo (restitution 0.6 to 0.8): contacts seen within 0.26 ms of the impact events, heard
onsets within 0.3 ms of the seen contacts, restitution heard in the ring strengths 0.6 and 0.8, no pixel
changed outside the edited ball's footprint. `pipelines/impact.py` and `data/impact_sync.py` have no tests;
`ring` now adds to the buffer instead of overwriting it, byte-identical for the one-impact fixture (six drops).

## Baseline for measurement

- Image quality / prompt adherence: `python -m scripts.tools bench ablate` + `examples/bench_pack_v1.json`
- Training readiness: `python -m scripts.tools readiness check`
- CPU smoke: `pytest tests/ -q` (no GPU required for typography/layer/schema tests)
