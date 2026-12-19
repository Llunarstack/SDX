# SDX Genesis historical audit

**Reference revision** [`d06e8ca`](https://github.com/Llunarstack/sdx/tree/d06e8cab95c3b57e7dbf16c07cc9a406394fedfe) on `release/v15`, inspected on 2026-12-18. All findings below describe that committed snapshot or the explicitly named revision. The working tree already contained draft Genesis files outside that commit. See the [working tree audit](AUDIT.md) for current work.

The most useful starting points are the v12 scene compiler, the v13 video, audio and geometry code consolidated in v14, and the object, prompt and data utilities added on `release/v15`. The main integration gap is that the subsystems disagree on object IDs, space and time. A new standalone renderer for each modality would leave that gap open.

## What was checked

Git exposed 40 local branches, 16 remote heads and 14 release tags. The remote heads matched the corresponding tracking refs. `origin/HEAD` aliases `origin/main`. There were 319 distinct commits reachable from those branches and tags, 208 in the ancestry of the reference revision. The [GitHub releases](https://github.com/Llunarstack/sdx/releases) API returned 14 published releases, one per tag, each with zero uploaded release assets. No `.pt`, `.pth`, `.ckpt` or `.safetensors` files were tracked at the reference revision.

The review compared tree listings, diffs from merge bases, package version history, dependencies, release descriptions and selected function bodies. It covered every named branch and release visible here. Historical binaries, deleted remote branches, other worktrees' private edits and external model stores were outside the review. Historical tests were **not rerun**. File counts below measure tree entries and Python test files under `tests/` named `test_*.py`. Consolidation and test file moves strongly affect these counts.

## Source releases

Commit IDs in this table are the published tags' **peeled commits**. The package column comes from that tree's `pyproject.toml`. Path names in the evidence column refer to that release.

| Tag or branch | Commit | Package | Files | Test files | Implementation evidence |
|---|---|---|---:|---:|---|
| v0.1.0 | `12dfc58` | 0.1.0 | 271 | 32 | DiT training, T5 and VAE encoding in `train.py`. The optional `get_rule_loss` was still a placeholder. |
| v0.2.0 | `11869e4` | 0.2.0 | 432 | 71 | `diffusion/flow_matching.py` learns noise minus data velocity. Separate DPO and KD trainers appeared. |
| v3 | `c91b63b` | 0.2.0 | 501 | 17 | `scripts/tools/ops/auto_improve_loop.py` invokes commands and selects a leaderboard row. Startup checks and sampling presets expanded. |
| v4 | `827f764` | 0.2.0 | 516 | 22 | `hybrid_dit_vit_generate.py` uses the best candidates' scores to budget extra iterations. The decision applies to a whole candidate. |
| v5.0.0 | `64e0eb8` | 5.0.0 | 559 | 32 | `vit_quality/rank.py` weights quality and adherence. `manifest_gate.py` checks captions and images. |
| v6.0.0 | `a197049` | 6.0.0 | 598 | 53 | `BookVisualMemory` merges page-specific entity overrides into prompts. Native array helpers and sampling utilities expanded. |
| v7.0.0 | `68983f4` | 7.0.0 | 618 | 57 | `examples/run_baseline_eval.py`, prompt records and run artifact paths support repeatable comparisons. |
| v8.0.0 | `3cfe6be` | 8.0.0 | 753 | 86 | Style Genome compares catalog overlap. `research/agi_image/` stores scene triples, story beats and counterfactual prompt branches as data structures. |
| v9.0.0 | `5810819` | 9.0.0 | 896 | 116 | `train_flow_grpo.py`, agent planning and Superior curation, preference and evaluation scripts expanded the feedback loop. |
| v10.0.0 | `08962e9` | 9.0.0 | 1006 | 122 | `advanced_innovations/agentic/explainable_quality_scoring.py` defines per-dimension MLPs. Historical quality percentages lack a reproducible comparison in this audit. |
| v11.0.0 | `9d9b766` | 11.0.0 | 1112 | 125 | `frontier/layout/coordinate_bind.py` serializes prompt boxes. `ContradictionScanner` checks text patterns. |
| v12.0.0 | `262291a` | 12.0.0 | 1386 | 139 | `pipelines/video/scene_graph.py` parses, validates and compiles entities and shots. `PreserveEditPlanner` edits prompt phrases. |
| v13.0.0 | `40fef8d` | 13.0.0 | 1515 | 196 | VideoDiT blocks, VIDEOMAX option planning, director events, procedural audio, multiview field fitting, mesh export and rigging. |
| v14.0.0 | `5333e4f` | 14.0.0 | 329 | 25 | Consolidated many modules. `training/readiness.py` tests a small training path. `utils/quality/natural.py` measures candidate fixes and `utils/ideas/` includes native kernel dispatch. |
| release/v15 | `d06e8ca` | 14.0.0 | 349 | 32 | Adds Blueprint, ObjectSpace, concept weighting, audio audit and codec tests, text caching, preview and rewind, and staged training scripts across 18 commits since v14. |

The [changelog](../CHANGELOG.md) uses “v1” as a retrospective label. No separate v1 or v2 tag was advertised. Other package transitions include `0.0.0` at `3a67dfb` and the untagged sequence `7ed8c93` (7.0.0), `5e3bdb1` (7.1.0), `74eb0da` (7.2.0), then `68983f4` (back to 7.0.0). Tag and package identifiers diverge in several rows. Pin the Git commit for experiments.

### Local tag divergence

Three local tags resolve to different commits than the public refs. Both sides have the same complete tree in each case. The other eleven tag targets agreed. No refs were changed.

| Tag | Local commit | Published commit | Shared tree |
|---|---|---|---|
| v11.0.0 | `382fd75` | `9d9b766` | `274e4db` |
| v12.0.0 | `7a4f2e0` | `262291a` | `3174e1d` |
| v13.0.0 | `c009434` | `40fef8d` | `b7e4787` |

## Branch review

Local and remote `main` point to v14. Both `consolidate-and-image-features` heads (`0444112`) have the v14 tree. Both `release/v15` heads point to the audit revision. The local `feat/runpod-readiness-scraper-lora` (`1061e6a`) has the v13 tree, despite divergent ancestry. Its remote counterpart (`25aea2a`) is an earlier ancestor of the audit revision.

Five local `claude/` branches are ancestors of `d06e8ca`. These are `audio-codec-bench-fd9b0f` (`cf01e35`), `audio-genome-4aedc4` (`75ba864`), `blueprint-consult-5f218e` (`92f3e6e`), `concept-mastery-01559f` (`2f9db8d`) and `objectspace-v1-fa6465` (`14dd70c`).

The following local tips have commits outside the reference ancestry. Some changes overlap code already in the reference tree. Review individual diffs and tests before porting.

| Local branch | Tip | Findings and integration risks |
|---|---|---|
| `claude/audio-dit-stft-0964bc` | `14e797f` | Three commits add a complex STFT representation, AudioDiT, waveform data loader, spectral and velocity objectives, retrieval, artifacts and tests. WAV tensors are B × C × samples. No trained generator is established. Check caption padding, provenance, split isolation and synthetic fallback. |
| `claude/video-real-trainer-3c8879` | `c7ea57d` | Four commits add clip windows, context sidecars, resume, a decreasing timestep grid, image anchoring and metrics. The checkpoint loader still suppresses loading errors. Reconcile shared `scripts/tools/trainers.py` with the audio work. |
| `claude/image-dispersive-cfm-081908` | `8ade801` | Five commits change objectives, attention, training, sampling and evaluation. `DispersiveCapture` collects pooled block activations. Measure against the same baseline before adoption. |
| `fix/image-generation-audit` | `d57f62e` | Rounds canvas bounds to valid strides, checks override multiples and normalizes extensionless output paths. Review against current save behavior. |
| `fix/video-spatial-correctness` | `7931ce0` | Checks missing and incompatible weights, preserves frame zero and handles antipodal interpolation. Overlaps the video trainer work. |
| `fix/training-ci-baseline` and `perf/training-accumulation` | `007753d` | Same commit. Control tensor dtype handling already appears in `training/loop.py` at the audit revision. |
| `fix/ruff-release-docs` | `246f440` | Only formats an older release file, since consolidated. |
| `wip/main-2026-11-19` | `949d48e` | Generation domains and pretrained configuration. Of 57 touched paths, 39 no longer exist under the same names. Compare behavior before reusing snippets. |

The remaining 22 local and 12 remote Dependabot branches each contain one dependency or workflow commit beyond the merge base. All diffs touched only CI, requirements or package metadata. Local and remote candidates cover checkout, setup-python, Accelerate, Datasets, Diffusers, Hugging Face Hub, orjson, timm, Torch, Transformers, Triton and triton-windows. One local candidate also covers xFormers. The local Hub branch ending in `1.16.1` proposes `1.17.0` in its tip. These candidates establish no runtime compatibility by themselves.

## Integration findings at the reference revision

- **Image and identity.** `utils/prompt/blueprint.py` checks normalized boxes. `utils/generation/objectspace.py` stores integer pixel boxes, enumeration IDs and binary masks. Persist the correspondence explicitly and avoid treating the next detection order as stable identity. `--genesis-ops` reached a Boolean conditioning flag only. The Rust directory listed in `PROJECT_STRUCTURE.md` had no tracked implementation.
- **World and timing.** `frontier/layout.WorldBible` stores character and location records. `pipelines/video/studio.WorldBible` stores artistic and environmental descriptions, including string locations. `scene.MasterTimeline`, `controls.DirectorTimeline` and `controls.AudioPlan` use floating-point seconds. `frontier_compiler.apply_causal_ripples` matches story prompts to effects. Keep shot, sound and world projections distinct, derive timing from one exact clock and link identities explicitly.
- **Video correctness.** `scripts/tools/trainers._video_main` reuses a single batch and random context. `diffusion/flow_matching.py` defines noise at time one, data at zero and trains with discrete indices. `pipelines/video/neural_sample.sample_video_latents` starts at noise but advances from zero to one with floating inputs. `load_video_dit` silently accepts missing or incompatible weights. Validate direction, timestep scale, frame preservation and weight failures before any quality comparison. `latents_to_frames_placeholder` produces a preview without a video decoder.
- **Audio.** The video controls synthesize a stereo bed with tones and noise. Dialogue is a buzz and the ambience seed depends on process-specific Python string hashing. The codec bench expects C × samples and measures reconstruction. Neither outcome demonstrates intelligible speech or learned sound generation.
- **Geometry.** `frontier/multiview.py` already has SDF fitting, marching tetrahedra, mesh validation, OBJ writing, skinning and rendering helpers. The missing evidence is a validated, trained asset generation workflow. Use the existing validators before adding more mesh code.
- **Dependencies.** The declared Python minimum rose from 3.8 to 3.10 at v8 and to 3.11 at v14. Requirements added platform-specific Triton at v0.2 and raised Diffusers from 0.25 to 0.37 at v13. The audit revision's `uv.lock` records the optional demo environment. Its package metadata omits core ML dependencies, while CI separately installs `requirements.txt`. Record the actual installed versions for performance comparisons. `scripts/` is excluded from wheel discovery, so use the source checkout for `python -m scripts.tools`.
- **Migration.** Some paths in [DEPRECATIONS.md](../DEPRECATIONS.md) predate consolidation. Use `config/prompts.py`, `config/styles.py` and `config/presets.py` for the respective defaults, and `pipelines/video/scene.py` and `studio.py` for the scene and studio code. Confirm research claims in [RESEARCH.md](../RESEARCH.md) against implementations and the [release evidence requirements](../MODEL_LINES_AND_RELEASES.md).

## Reproduction

From a source checkout with these refs, run the following read-only PowerShell commands. Local-only branches and historical local tag aliases may be absent in a new clone.

```powershell
git rev-list --count --branches --remotes --tags
git ls-remote --heads --tags origin
gh api repos/Llunarstack/sdx/releases --paginate --jq '.[] | [.tag_name, (.assets | length)] | @tsv'
git log --all -G '^version =' -p -- pyproject.toml
foreach ($ref in @((git tag --sort=v:refname)) + @('d06e8ca')) {
    $paths = @(git ls-tree -r --name-only $ref)
    $tests = @($paths | Where-Object { $_ -match '^tests/(.*/)?test_[^/]*\.py$' })
    $sha = git rev-parse --short "$ref^{commit}"
    "$ref $sha $($paths.Count) files $($tests.Count) test files"
}
git diff --exit-code 382fd75 9d9b766
git diff --exit-code 7a4f2e0 262291a
git diff --exit-code c009434 40fef8d
git for-each-ref --format='%(refname) %(symref)' refs/heads refs/remotes |
    Where-Object { $_ -notmatch '/HEAD ' } |
    ForEach-Object {
        $branch = $_.Trim()
        $branch
        git rev-list --left-right --count "d06e8ca...$branch"
        git diff --stat "d06e8ca...$branch"
    }
git show d06e8ca:pipelines/video/neural_sample.py
git show d06e8ca:diffusion/flow_matching.py
```
