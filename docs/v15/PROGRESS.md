# SDX V15 progress journal

The resume point for the V15 master directive. Read this file first after an interruption or a context reset.
Status words follow the capability vocabulary in [README.md](README.md).

## Current state

- **Phase:** A inventory is written. C (checkpoint integrity) and a first D slice (Creative Intent Graph v1) have landed. Sampler length, regional batch, polyak config, AudioDiT meta, and Creative RAG fact/negative wiring were fixed after the audit. Helper-wave generation is stopped.
- **Working tree:** the v15 source release was committed on `release/v15` after the user asked for `main`, the source, and the v15 release page.
- **This pass:** Windows-native language and optional-library wiring, excluding ISPC and Mojo. Triton LayerNorm / SiLU / GELU / RoPE joined the existing RMSNorm and `q_sample` kernels. `sdx_cuda` was built with nvcc. Julia, Fortran, Slang, HLSL, C, and C# have runnable checks. No training and no weight downloads.
- **Blockers:** no trained SDX checkpoint, so no learned capability is `validated`. Genesis lab results are still unrecorded. Helper modules are not deleted (D3).

## Baseline (2026-12-19)

| Item | Value |
|---|---|
| Baseline HEAD | `a300add` on `release/v15` (merge of the audio Round 2 branch). The v15.0.0 source release is the later commit on that branch. |
| Pre-existing uncommitted work | 36 modified + 7 untracked files from earlier sessions. Preserved as-is. Snapshot: `.git/sdx-v15-baseline/` (`tracked.patch`, `untracked.tgz`, `untracked.txt`, `HEAD`), so the V15 diff can always be separated from it |
| Tests | `pytest -q -m "not cuda" -p no:cacheprovider`: **2,812 passed, 3 deselected, 0 failed**, 261 s wall. This ran alongside 11 agents; the last uncontended run (on `146ae93`) was 2,723 passed in 136 s |
| Slowest tests | `test_internal_imports::test_internal_from_imports_resolve` 25.4 s; `test_model::test_every_model_family_trains_on_16_channel_latents[DiT-P/2-Text]` 14.9 s; `test_prompt::test_vit_quality_import_does_not_load_sibling_modules` 13.4 s |
| `ruff check` | 2 × I001 (unsorted imports): `scripts/tools/enhanced.py:28`, `training/audio_checkpoint.py:3` |
| `ruff format --check` | would reformat `diffusion/gaussian_diffusion.py`, `frontier/multiview.py` |
| Lint note | All four lint issues are in the pre-existing uncommitted files. CI fails on them until they are fixed (formatter/autofix only) |
| Python | 3.13.0, `.venv\Scripts\python.exe` |

## Decisions

- **D1 No silent git changes.** No commit, push, branch switch, stash or reset without the user's explicit approval (directive §31). The baseline snapshot keeps the earlier sessions' work recoverable.
- **D2 Build on the Genesis pass.** `docs/genesis/` (AUDIT, HISTORY, INVENTORY, CONTRACTS, WORLD, ROADMAP, GENESIS_POC) already covers part of Phase A. V15 extends it; program-level documents live in `docs/v15/`.
- **D3 Consolidate before expanding.** An earlier generator added about 1,100 helper modules in `utils/{generation,world,audio,prompt,agentic}` with 869 `tests/test_genesis_wave*.py` files. Its own measurement found ~76% of them imported only by their own tests. They are measured and proposed for consolidation; nothing is deleted without approval.
- **D4 Resource policy.** The PC (RTX 5060 Ti 16 GB, 32 GB RAM) was overloaded before by stacked Python jobs. Agents do static or read-only work; only the orchestrator runs the full suite; no GPU benchmark runs alongside other Python jobs.

## Wave 1: audit and research agents (started 2026-12-19)

| Agent | Scope | Output |
|---|---|---|
| audit-image-core | models/, diffusion/, sampling path, math check | `audit/image_core.md` |
| audit-academy | train.py, training/, data/, preference optimization, scraper safety gate | `audit/academy.md` |
| audit-modalities | audio, video, 3D, Genesis world core, cross-modal contracts | `audit/modalities.md` |
| audit-creative | PromptStack, Style Genome, regional/ControlNet, RAG, agentic, critics, CLI surface | `audit/creative_intelligence.md` |
| audit-wave-triage | module wiring graph, duplicate clusters, consolidation proposal | `audit/wave_triage.md`, `module_wiring.json` |
| audit-guardian | security, reliability, dependencies, licensing, CI | `audit/guardian.md` |
| velocity | performance infrastructure, native code, sm_120 compatibility | `audit/velocity.md` |
| research-frontier-image-video | frontier image/video systems | `research/frontier_image_video.md` |
| research-frontier-audio-3d | frontier audio/3D systems | `research/frontier_audio_3d.md` |
| research-workflows | ≥50 community workflow graphs | `research/workflows.md`, `research/workflows.json` |
| research-benchmarks | evaluation methodology and licenses | `research/benchmarks.md` |

Audit agents also write capability fragments to `docs/v15/_work/inventory_*.json`. These are merged into `capabilities.json`, and `_work/` is deleted after the merge.

## Log

- **2026-12-19** Baseline recorded (above). Wave 1 dispatched. The plugin search found no uninstalled plugin better than the installed skills for the core work; Research Desk (citation checking) was offered to the user.
- **2026-12-19** Entry-point reachability written to `module_wiring.json` (1,321 unreachable helpers in six areas). `docs/v15/_work` excluded from ruff. Product lint issues from the baseline (`gaussian_diffusion.py`, `multiview.py`, unsorted imports) fixed.
- **2026-12-19** AudioDiT loads/saves already used `weights_only=True` / atomic writes; 30 related tests passed earlier in the session.
- **2026-12-19** DiT checkpoints now store plain config dicts and list-form NumPy RNG. `load_checkpoint_file` tries `weights_only=True` and hydrates dict configs. Targeted tests: resume, e2e, alpha, new weights_only tests passed.
- **2026-12-19** Capability inventory, audit notes, workflow catalog (98 graphs), ADRs, missing/roadmap/security/licensing docs written under `docs/v15/`. Genesis INVENTORY now points at the V15 labels.
- **2026-12-19** Creative Intent Graph v1 added on the existing `creative_intent.py` module and wired to `genesis intent --graph` and `sample.py --write-intent`. `tests/test_creative_intent.py`: 5 passed.
- **2026-12-19** Full CPU suite after the checkpoint and intent work: `pytest -q -m "not cuda" -p no:cacheprovider` → 2,819 passed, 3 deselected, 213 s. Ruff, doc links, and import smoke were clean.
- **2026-12-19** Verified audit bugs fixed in existing modules: AYS/`snr_uniform` schedules now return the requested step count; DDIM indices start at `T-1`; regional CFG no longer collapses `--num>1` onto the first latent; `polyak.pt` stores a plain config dict; AudioDiT `load_audio_dit` returns training `args` so the keep-wav warning can see `--frame-noise`; `--creative-rag` passes agentic and local RAG facts and merges `negative_additions`. Dual-stage and preview latents use the model channel count. The RAE bridge no longer treats channel count 4 as the only DiT width. Native `sdx_it_finalize_path` fills gaps the same way; the C++ library is not built in this checkout, and Python ignores a native result whose length is wrong.
- **2026-12-19** Full CPU suite after those fixes: `pytest -q -m "not cuda" -p no:cacheprovider` → **2,842 passed, 3 deselected, 5 warnings, 143 s**. `ruff format --check .`, `ruff check .`, `smoke_imports`, and `verify_doc_links` passed.
- **2026-12-19** Creative-intelligence audit notes that predate the intent graph are stale on three points: `sdx.creative_intent.v1` exists, `--write-intent` writes it, and product `weights_only=False` is only the legacy checkpoint fallback. Still true: the intent sidecar does not condition the DiT, Flow/Muse/Arena are missing, and helper deletion needs approval. `.sdx` `project.json` and the intent sidecar now use `atomic_write_text`. Targeted tests: 7 passed.
- **2026-12-19** Image-core audit leftovers fixed: config-only `pretrained/` folders no longer shadow hub ids; RAE bridge load keeps the checkpoint DiT channel count; `inference.py --verify` uses that count; unknown `model_name` raises; missing control encoders warn. No weights were downloaded and no training run was started. Full CPU suite: **2,846 passed, 3 deselected, 5 warnings, 146 s**.
- **2026-12-19** Testing/CI audit follow-up: `write_run_manifest` uses `atomic_write_text`; requested genesis post-ops (`apply_after_save` and related flags) no longer swallow errors; CI push includes `release/v15` and pytest uses `-m "not cuda"`. [`module_wiring.json`](module_wiring.json) and [`capabilities.json`](capabilities.json) are on disk (the read-only audit was stale on missing files). Full CPU suite after those changes: **2,846 passed, 3 deselected, 5 warnings, 180 s** (~913 test files; ~869 are `test_genesis_wave*`). Learned quality is still `needs-weights`. No helper deletion, no CI wiring gate script yet.
- **2026-12-19** Language/library pass: custom Triton RMSNorm and `q_sample` wired into DiT norms and `GaussianDiffusion.q_sample`, with Torch fallback. Optional extras `imagehash`, `soundfile`, `polars`, `nvidia-ml-py`, and `xxhash` are in `requirements-perf.txt` and on real call sites. `sdx_cpu` and Rust rebuilt here. `sdx_cuda` failed to configure (no VS 18 CUDA toolset). CUDA parity tests for the Triton kernels passed on the RTX 5060 Ti. Full CPU suite: **2,867 passed, 5 deselected, 5 warnings, 183 s**. No speedup claimed. No training and no weight downloads.
- **2026-12-19** Continued the language pass without ISPC. Triton LayerNorm, SiLU, exact GELU and rotate-half RoPE are on the DiT path with Torch fallback. `sdx_cuda.dll` built with nvcc for `sm_120` and loaded. Julia and Fortran cosine scripts match the NumPy IDDPM schedule. Rust `sdx_cosine_beta_schedule_f64` previously used `s = 0.01` while the Python fallback used `0.008`; Rust now uses `0.008`. SlangPy add/alpha-over ran on D3D12. Optional packages in `requirements-perf.txt` have call sites or research CLIs. FluxCore, KernelForge, MemFlow, EcoCompute, DataGenome, HardMine, LatentStore and Nexus are genesis commands, not placeholder packages. Targeted CPU tests: 406 passed. CUDA Triton tests: 3 passed. Full CPU suite: **2,878 passed, 6 deselected, 5 warnings, 159 s**. Ruff, import smoke, doc links, and the wiring gate passed. No speedup claimed.
- **2026-12-19** v15.0.0 source release prepared: README rewritten, `pyproject.toml` set to 15.0.0, changelog notes added. No trained checkpoint ships. `docs/v15/_work/` stays out of the release. Learned quality remains `needs-weights`.
- **2026-12-19** GitHub Actions failed `tests/test_accel.py::test_latentstore_roundtrip` because CI installs only `requirements.txt`. LatentStore copies stay optional. The test now accepts the fallback report when Zarr, LMDB, Zstandard, and LZ4 are absent, and checks a round-trip when those packages are installed.
