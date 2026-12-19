# Academy audit: training, data, evaluation gates

Date: 2026-12-19. Reconciled against the current working tree after the read-only Academy audit.
Status vocabulary: [README.md](../README.md). No SDX checkpoint ships, so no learned capability is
`validated`.

This pass verified stale claims by reading code. It did not re-run the full CPU suite, launch GPU
training, implement an image screen at download, or add a DPO image gate.

## Stale claims (already landed; do not redo)

| Earlier audit claim | Current tree |
|---|---|
| `polyak.pt` stores a pickled `TrainConfig` (`"config": cfg`) | `train.py` writes `"config": to_plain_dict(cfg)` for the main checkpoint (`_checkpoint_dict`, line 305) and for `polyak.pt` (line 1043). Same helper as the main save. |
| CI push triggers omit `release/v15` | `.github/workflows/ci.yml` push branches are `main`, `master`, `release/v15`. |
| CI pytest runs CUDA tests by default | Pytest step is `python -m pytest tests/ -q --tb=short -m "not cuda"`. |
| `write_run_manifest` uses non-atomic writes | `training/loop.py` `write_run_manifest` writes `config.train.json` and `run_manifest.json` via `atomic_write_text` (fsync + replace). `train.py` still wraps the call in a broad `except` and continues on failure (lines 176–180). |
| Genesis post-ops always swallow errors | When genesis-related save flags are set, `sample_run.py` calls `apply_after_save` without a broad `except`; failures surface to the user. Look / immune scan still print `skipped` on error. |

Those items are working-tree changes on `release/v15`. They are not a reason to relabel learned training as `validated`.

[`module_wiring.json`](../module_wiring.json) and [`capabilities.json`](../capabilities.json) exist on disk; an earlier read-only testing audit reported them missing.

## Training objectives: implemented vs claimed

`train.py` trains a text-conditioned DiT with VP diffusion, rectified flow, or masked MDM. `main` requires CUDA (`train.py` 105–108). CPU tests exercise helpers, not `train.py` `main`.

| Objective | Implemented | Status |
|---|---|---|
| VP DiT training | Yes. Default path in `training/loop.py` `diffusion_step_loss` (126–174) | `unvalidated` (math tests exist; no weights) |
| Rectified-flow training | Yes. `--flow-matching-training` (`training/cli.py` 525), default off | `unvalidated` / `needs-weights` |
| MDM | Yes. Default `mdm_mask_ratio` 0 | `experimental` |
| LoRA / DoRA | Yes | `unvalidated` / `needs-weights` |
| Caption / AR / timestep / difficulty curricula | Flags on `train.py`; default off (`tests/test_training.py` `test_experimental_training_features_default_off`) | `unvalidated` |
| Visual textbook / counterfactual / mistake bank | Manifests and synthesizers (`training/curriculum.py`, `data/counterfactual.py`) | `infrastructure-only` |
| Diffusion-DPO | Separate CLI (`scripts/tools/trainers.py` `_dpo_main`) | `needs-weights`. Loss math unit-tested (`tests/test_diffusion.py`). Trainer loop almost untested (`tests/test_tools.py` checks the command alias). |
| GRPO family | Separate CLI (`_flow_grpo_main`) | `needs-weights`. Weighting unit-tested; online loop `unvalidated`. |
| Distillation | Separate CLI | `needs-weights` |
| Hard-case mining | Bench / mine-pairs / quality-loop plumbing | `unvalidated`. Not wired into `train.py` loss. |

README still claims “resumable bit-exact checkpoints” (`README.md`). CHANGELOG still claims “readiness-gated, bit-exact resume”. Those claims overstate production `train.py` resume. See Checkpoint integrity.

Preference tools are infrastructure until a trained policy and a held-out eval set exist. No large training run was launched.

## Checkpoint integrity

Main DiT save (`train.py` `_checkpoint_dict`) stores model, EMA, optimizer, GradScaler, steps, epoch, batch-in-epoch, RNG, a plain config dict, argv, and val counters. Writes use `atomic_torch_save`. The final unsaved step is flushed.

`--save-polyak N` keeps a running weight average and writes `polyak.pt` every `ckpt_every`. The payload is weights, step, and a plain config dict. Polyak is an export, not a resume fixture (no optimizer / scaler / RNG).

Resume stores trainer state via `training/loop.py` `trainer_state` (858–870). Cosine LR is recomputed from `steps` on the step-based path (`train.py` 657–666); there is no `torch.optim.lr_scheduler` object. Epoch-based training does not apply that cosine.

RNG restore happens immediately before the first step (`train.py` 633–636). Rank > 0 DDP reseeds instead of restoring rank-0 state.

Dataset position uses `ResumableSampler.skip` and `resume_position` (`train.py` 467–469, `training/loop.py` 891–895). Position is derived from the current `steps_per_epoch`. Resume with a different batch size, world size, or dataset length silently desynchronizes.

**Bit-exact resume is `partial`.** `test_resume_matches_uninterrupted_run` (`tests/test_training.py` 663–670) matches a tiny CPU helper loop (`TensorDataset`, default `num_workers` 0, no crops). The readiness CPU rig uses `steps_per_epoch=1` and does not exercise the production DataLoader (`training/readiness.py` 505–554). `tests/test_e2e.py` trains helpers on CPU because `train.py` `main` is CUDA-only. Production `train.py` resume on GPU, DDP, or workers is unvalidated.

Remaining checkpoint gaps:

1. DDP resume is not bit-exact. Only rank 0 saves. Other ranks reseed (`train.py` 635–636).
2. Worker RNG is not checkpointed. Default `num_workers` is auto (`config/train_config.py` 15, 316). `crop_mode=random` and foveated crops draw `random.random()` in `__getitem__` (`data/t2i_dataset.py` 269, 564). Defaults keep `crop_mode=center` and `foveated_train_prob=0`.
3. `grad_accum_steps > 1` mid-window: `steps` increments every microbatch (`train.py` 942); the optimizer steps only on accum boundaries. Default accum is 1.
4. `--resume` does not check that CLI hyperparameters match the checkpoint. Readiness hashes config for long runs (`training/readiness.py` 109–131).
5. RAE bridge / text-encoder fusion load failures are warnings; training continues with fresh aux weights (`train.py` 291–298).
6. New files aim at `weights_only=True`. `load_checkpoint_file` still falls back to unrestricted unpickle for legacy files that pickle `TrainConfig` or a NumPy RNG tuple (`utils/modeling/checkpoints.py` 32–45).
7. DPO / GRPO / distill saves use non-atomic `torch.save` (`scripts/tools/trainers.py` 277–278, 653). No optimizer, scaler, or RNG.
8. Video resume restores model / EMA / opt / step, then `manual_seed(seed+step)` (`scripts/tools/trainers.py` 1269–1278). Video files were not edited in this pass.
9. Audio resume restores model / EMA / opt / step only (`pipelines/audio/audio_dit.py` 231–236). Shuffle DataLoader has no skip.

Atomic last-checkpoint writes remain `validated` by `test_atomic_save_keeps_previous_checkpoint_when_write_crashes`. New-checkpoint `weights_only=True` load is tested (`test_new_checkpoint_loads_weights_only`). Those tests do not prove production resume.

## Safety-gate integrity

`utils/safety/minor_guard.py` reads no CLI args, env vars, config, or presets. `scripts/scrape.py` `build_parser` has no skip-safety flag. `--ratings all` still says “Blocklist always enforced” (1310–1312). `PolicyTier.OFF` still refuses minor content (`tests/test_minor_guard.py` 263–269).

**Scrape path (before download).** Untagged posts fail closed (`scripts/scrape.py` 754–761). Each tag is exact-blocklist, three substrings, and `reasons(tag, training=True)` (101–110). `_accept` runs before `_fetch_one` (882–888). Query negation is e621-only (1020–1022). Danbooru skips it (2-tag limit, 969–978). rule34.xxx and rule34.xyz pass user tags through (1066–1072, 1221–1222). Per-post `_accept` is the real gate. Tests cover variant tags and untagged rejection (`tests/test_minor_guard.py` 287–302).

**No CLI bypass. Tag gate still runs before download.** After the bytes arrive, `_screen_paths` calls `require_training_image_allowed` before the manifest keeps the file. Sexual posts fail closed when local CLIP weights are absent. This path does not download weights. Live recall is still unmeasured.

**Image layer on generation (separate from scrape).** `require_image_allowed` (`utils/safety/minor_guard.py` 756–797) is a CLIP ViT-L/14 age check. Recall is unmeasured; no minor images were used for calibration (546–552). CLIP “teen” is not counted as minor. Without CLIP weights, sexual conditioning is refused; sexual outputs warn and continue (780–791; `tests/test_image.py` 93–101). Keyword filters are bypassable by the module’s own admission (24–27). Status of the image check: `needs-weights`. Status of the legal gate as a complete CSAM control: `partial`. Tag/text wiring is tested.

**DPO and GRPO now call the training image age check.** `PreferenceImageDataset` screens win/lose files. GRPO screens each decoded rollout before the reward. Sexual images fail closed when CLIP weights are absent. Distill pair collection is still text-filtered only.

Other call sites that do run the image gate: training preview samples (`training/loop.py` 1076), sampling finals (`utils/generation/sample_run.py` 1544, 1840), conditioning (`utils/generation/sample_core.py` 1643). Wildcards expand before `require_allowed` (`utils/generation/sample_prompt.py` 594, 642). Later artist/corpus mutation is expected to be rechecked by `encode_text` → `require_encodable`. `sample_prompt.py` was not edited in this pass.

## Test pyramid

Static file counts (2026-12-19):

| Bucket | Files | `def test_` (approx.) |
|---|---:|---:|
| `tests/test_genesis_wave*.py` | 869 | 897 |
| Other `test_genesis*` | 4 | 32 |
| Product `test_*.py` | 41 | 1,538 |
| Total | 914 | 2,467 |

Measured CPU suite (same day, after manifest + genesis-ops changes): `pytest -q -m "not cuda" -p no:cacheprovider`
→ **2,846 passed, 3 deselected, 5 warnings, 180 s**. Parametrize in product files raises the collected
count above the static `def test_` sum. Wave files are most of the test files; typical wave tests smoke
disconnected helpers. [`capabilities.json`](../capabilities.json) marks helper waves `redundant`.
[`module_wiring.json`](../module_wiring.json) lists 1,321 unreachable helpers in six areas.

| Layer | What exists | Assessment |
|---|---|---|
| Unit | Diffusion, model, training math, data, scrape parsers, `minor_guard`, sampling | Strong on CPU math and parsers |
| Integration | Dataset drop, scrape `_accept`, trainer aliases, video/audio CLI resume, readiness CPU | Present, narrow |
| E2E | `tests/test_e2e.py` tiny DiT helpers + `sample.py`; `train.py` CUDA `main` untested | `partial` |
| Property | No Hypothesis `@given` | `missing` |
| GPU | 3 `@pytest.mark.cuda` tests in `tests/test_diffusion.py` | Almost none |
| DPO / GRPO trainers | Alias + loss unit tests | Trainer loops `unvalidated` |

`slow` is declared in `pyproject.toml` and unused. Genesis-wave volume does not test Academy product paths. `polyak.pt` config serialization has no dedicated regression test.

## CI gates and gaps

Workflow: `.github/workflows/ci.yml`. Triggers: push to `main` / `master` / `release/v15`, all PRs, `workflow_dispatch`. One job, Ubuntu, Python 3.13.

| Gate | Where |
|---|---|
| ruff format + check (0.17.4) | lint step |
| basedpyright, 7 files, errors only | curated list; `train.py`, `training/loop.py`, `minor_guard.py`, `checkpoints.py` are not in it |
| `smoke_imports` | yes |
| `verify_doc_links` | yes |
| Rust kernels build + test | yes |
| pytest `tests/` with `-m "not cuda"` | yes |

Remaining CI gaps:

- No GPU job: `train.py` `main` never runs in CI.
- No Windows job, while the documented dev box is Windows.
- No mypy in CI (`pyproject.toml` has a `[tool.mypy]` table unused by the workflow).
- Pytest does not fail if CLIP weights are absent; the image layer warns for outputs.
- No DPO / GRPO trainer smoke, no `train.py --resume` on the real entry point.
- basedpyright uses `|| true` then JSON `errorCount`; warnings never fail CI.

## Capability table

| Capability | Path | Status | Evidence |
|---|---|---|---|
| VP DiT training loop | `train.py`, `training/loop.py` | `unvalidated` | Wired; CUDA required; no shipped ckpt |
| Flow-matching training | `training/cli.py`, `training/loop.py` | `unvalidated` | Default off; math tests in `tests/test_training.py` |
| MDM training | `training/loop.py` | `experimental` | Default off |
| LoRA training | `train.py` | `unvalidated` | `needs-weights` for quality |
| Readiness gate | `training/readiness.py` | `unvalidated` | CPU tiny-rig tests; skippable (`training/cli.py` 877–878) |
| `train.py` checkpoint / resume | `train.py`, `training/loop.py` | `partial` | Opt / scaler / RNG / position saved; DDP / workers / config-mismatch gaps |
| `polyak.pt` plain config | `train.py` 1043 | `unvalidated` | Same `to_plain_dict` as the main checkpoint; no dedicated test |
| Atomic checkpoint write | `utils/modeling/checkpoints.py` `atomic_torch_save` | `validated` | `tests/test_training.py` crash-during-write test |
| Atomic run manifest | `training/loop.py` `write_run_manifest` | `unvalidated` | Uses `atomic_write_text`; existing test checks contents, not crash atomicity. `train.py` swallows write failure. |
| Bit-exact resume claim | README / CHANGELOG | `partial` | Helper test only |
| `weights_only` checkpoint load | `utils/modeling/checkpoints.py` | `partial` | Pickle fallback for old files |
| Diffusion-DPO trainer | `scripts/tools/trainers.py` | `needs-weights` | Loss tested; loop untested; no resume; no image age check |
| Flow-GRPO trainer | `scripts/tools/trainers.py` | `needs-weights` | Weighting unit-tested; rollout images not age-checked |
| Hard-case mining | `scripts/tools/bench.py`, quality loop | `unvalidated` | Not in `train.py` |
| Caption / AR / timestep / difficulty curriculum | `train.py` flags | `unvalidated` | Default off |
| Visual textbook curriculum | `training/curriculum.py` | `infrastructure-only` | Does not train |
| Counterfactual / mistake bank | `data/counterfactual.py`, `data/mistake_bank.py` | `experimental` | Genesis CLI / wave tests |
| Dataset minor-row drop | `data/t2i_dataset.py` | `partial` | Text tests exist (`test_dataset_drops_minor_rows`); pixels are not screened |
| Scrape tag / text gate | `scripts/scrape.py` | `partial` | No disable flag; no image screen; tag tests exist |
| Image age check | `utils/safety/minor_guard.py` `require_image_allowed` | `needs-weights` | Fake CLIP in tests; live recall unmeasured |
| Generation text gate | `sample_run.py`, `encoders.py` | `unvalidated` | Call sites exist; `tests/test_minor_guard.py` covers the text guard |
| DPO / GRPO image safety | trainers, `preference.py` | `unvalidated` | Training image age check is wired; live recall needs local CLIP weights |
| Video trainer resume | `scripts/tools/trainers.py` | `partial` | Opt + step; RNG reseeded |
| Audio trainer resume | `pipelines/audio/audio_dit.py` | `partial` | No RNG / data skip |
| CI lint / test | `.github/workflows/ci.yml` | `partial` | CPU Ubuntu; `release/v15` push; `-m "not cuda"` |
| Trained SDX product | — | `missing` | No checkpoint in tree |

## Remaining gaps

- Production `train.py` resume is still `partial`. Do not treat README “bit-exact” as true outside the helper test.
- Scrape has no CLI bypass. Image screening now runs after download and before the manifest row.
- Distill pair collection still skips the image age check. DPO and GRPO call `require_training_image_allowed`.
- DPO / GRPO / distill checkpoints are not resumable trainers and are not atomically written.
- `train.py` still swallows run-manifest write failures and RAE / fusion load failures.
- CI remains CPU Ubuntu only. `train.py` `main` is untested there.
- No trained SDX checkpoint, so learned training quality stays `needs-weights`.
