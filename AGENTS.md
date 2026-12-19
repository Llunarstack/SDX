# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Gemini and others) working in this repository.
Human-oriented guides live in [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/CODEBASE.md](docs/CODEBASE.md).

## Commands

Run everything from the repo root. On the Windows dev box the interpreter is `.venv\Scripts\python.exe`
(`./.venv/Scripts/python.exe` in Git Bash, where bare `python` is not on PATH).

| Task | Command |
|---|---|
| Full CPU suite (~2,800 tests, 2–4 min) | `python -m pytest -q -m "not cuda" -p no:cacheprovider` |
| One file / one test | `python -m pytest tests/test_sampling.py -q` / `python -m pytest "tests/test_sampling.py::test_name" -q` |
| Format + lint (CI pins ruff 0.17.4) | `python -m ruff format --check .` and `python -m ruff check .` |
| Import smoke / doc links (CI gates) | `python -m scripts.tools smoke_imports` / `python -m scripts.tools verify_doc_links` |
| Type check (CI: errors only, curated file list) | see the basedpyright step in `.github/workflows/ci.yml` |
| Rust kernels (CI builds them so parity tests run) | `cargo build --release --lib --manifest-path native/rust/Cargo.toml` |
| Tool dispatcher | `python -m scripts.tools <cmd>` (index: `scripts/tools/README.md`) |

Pytest output is block-buffered: a background run's log stays empty until the end, which does not mean it hung.

## Architecture in one screen

- **Entry points:** `train.py` (parser in `training/cli.py`, loop in `training/loop.py`), `sample.py`
  (the `utils/generation/sample_*.py` modules), `inference.py`, and `python -m scripts.tools <cmd>` for everything
  else. Nothing in `scripts/` is imported by `train.py` at import time.
- **Core packages:** `config/` (TrainConfig, presets), `data/` (JSONL manifests → tensors), `diffusion/`
  (schedules, `GaussianDiffusion`, flow matching, solvers), `models/` (DiT variants, attention, ControlNet-style
  conditioning, LoRA, VideoDiT, AudioDiT), `utils/` (checkpoints, text encoders, prompt stack, quality critics,
  agentic loop, world state). `vit_quality/` is a separate scorer, not the generator.
- **Genesis world layer:** `utils/world/` holds the shared contracts (entity IDs, transactions, timeline, `.sdx`
  project). Read `docs/genesis/CONTRACTS.md` before touching cross-modal code. `pipelines/scene_edit.py` and
  `pipelines/counterfactual_event.py` are deterministic integration harnesses, not learned models.
- **Other modalities:** video in `pipelines/video/` + `models/video_dit.py`; audio in `pipelines/audio/` +
  `models/audio_dit.py` (untrained); 3D research in `frontier/multiview.py`.
- **Not runtime code:** `external/` holds reference clones and is never imported. `pretrained/` holds downloaded
  encoders (`setup/download.py`). No trained SDX checkpoint is in the tree; training runs on RunPod (`runpod/`).

## Rules that are easy to get wrong

1. **CRLF.** Tracked files are CRLF (`core.autocrlf=true`). Edit in place; if a script writes a file, keep CRLF
   (`*.sh` and `runpod/**` are LF). A one-line fix must not show up as a whole-file diff.
2. **Child-safety gate.** `scripts/scrape.py` routes every post through `utils/safety/minor_guard.py` before
   download. It is a legal requirement: never add a bypass, and route any new source through it.
3. **No disconnected helpers.** About 1,100 small helper modules in `utils/{generation,world,audio,prompt,agentic}`
   were generated in batches, most imported only by their own tests (`docs/v15/module_wiring.json`). Search for
   an existing helper before writing one. Check that `utils/<area>/<name>.py` is free before creating it (an
   earlier generator silently overwrote modules). New code must be reachable from an entry point or a documented
   integration harness.
4. **Honest status.** Use the status vocabulary in `docs/v15/README.md`. With no trained checkpoints, no learned
   capability is `validated`. Never claim SDX beats another system without a reproducible evaluation.
5. **Contracts.** Audio arrays are channels-first `(2, n)`. Time, units and IDs follow `docs/genesis/CONTRACTS.md`.
6. **Loading files.** Use safetensors or `torch.load(..., weights_only=True)` for anything read from disk; never
   unpickle user- or download-supplied data. Write checkpoints and manifests atomically.
7. **Errors.** No broad `except` that swallows errors on training, checkpoint, data or sampling paths. Retries
   and loops are bounded.
8. **Docs explain intent.** Module docstrings say why the code exists and when to use it. Comment only
   non-obvious lines.
9. **Commits.** Keep AI tools off the contributor list: no `Co-authored-by` or `Made-with` trailers for AI tools
   (`CONTRIBUTING.md` §9; `scripts/tools/dev/commit-msg` strips them).
10. **One heavy job at a time.** The dev box (RTX 5060 Ti 16 GB, 32 GB RAM) was overloaded by stacked pytest and
    Python processes before. Don't run parallel test suites or GPU jobs.

## Program state

The V15 program's journal, capability inventory and audits are in `docs/v15/` (start with `PROGRESS.md`).
