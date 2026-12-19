# Genesis world integration

## Starting point

The baseline is `d06e8ca` on `release/v15`. A local `git archive` contains 349 paths,
including 218 Python sources (151,195 lines). The worktree already had an in-progress
v0 image project, layers, typography and Blender bridge. This integration builds
on those contracts. Compare the [image inventory](AUDIT.md) and [version history](HISTORY.md).

Static inventory used all tracked files, an AST parse of each Python source, import
edges including lazy imports, and a comparison of function ASTs spanning at least
12 lines. No exact repeats of those full function definitions were found. This
cannot detect equivalent algorithms. The audit of behavior focuses on the paths
below. Optional backends, external checkouts, historical binaries and remote
training were outside runtime coverage.

```mermaid
flowchart LR
  train.py --> training --> data
  training --> diffusion --> models
  sample.py --> sample_run --> sample_core --> models
  sample_run --> postprocess --> save
  scripts.tools --> pipelines --> frontier
  pipelines --> models
  pipelines --> utils
  utils --> diffusion
  frontier --> utils
  utils --> native
```

* The project specifies Python 3.11+, with runtime packages installed separately via
  `requirements.txt`. Torch, NumPy and Pillow dominate the code paths. Image sampling
  loads text and autoencoder weights separately. The tool dispatcher discovers main
  guards under `scripts/tools`. The packaged wheel excludes scripts. Work from a clone.
* The AST shows bidirectional package dependencies including training/data,
  pipelines/frontier, utils/scripts and utils/vit_quality. Some are local imports.
  Keep clocks, validation and serialization independent of the CLI and model loaders.
  Leave scene-specific projections in pipelines. Retain existing Rust kernels, the
  optional C++/CUDA bridge, Go manifest utilities and experimental Zig tools.
* `sample_core` carries a passive Genesis flag at HEAD. `sample_run` branches whole
  latents for a restricted best-of search. Neither trains a local rewind operator.
  Blueprint boxes, ControlNet stacks and ObjectSpace masks have different roles.
  The video studio layer descriptions are prompt routing, distinct from RGBA planes.
* `pipelines/video/scene.py` compiles shot and entity plans. `controls.py` provides
  float-based DirectorTimeline, AudioPlan, heuristic timing and a procedural bed
  including placeholder dialogue. The codec benchmark measures reconstruction.
  `frontier/multiview.py` has neural fields, rendering, OBJ export, mesh checks and
  rigging primitives. Reuse these boundaries without inferring trained capability.
* VideoDiT patch embedding flattened contiguous B,C,T,H,W as B*T,C,H,W, interleaving
  frames. Permanent slots also attended to future frames. The neural sampler used
  positive Euler steps and fractional indices against a velocity target of noise
  minus clean at integer indices. Missing or invalid supplied checkpoints silently
  fell through to random initialization. The video trainer and decoder require
  separate validation before making evidence claims about video quality.
* The existing 161 tests in test_video, test_audio_audit and test_codec_bench passed
  on CPU before corrections. A final-frame perturbation on a three-frame input
  changed the first causal frame in both models. A constant unit field returned
  noise plus one, two units from the analytic endpoint. These are regression targets.

## Shared interface decisions

Keep `SdxProjectV0` and `WorldState` as the single project and identity registry.
Attach an optional `sdx.timeline.v1` graph to the project. No implicit frame or
sample indexing from repeated floating-point addition. Each event has an id,
kind, optional object_id, after (predecessor ids), offset in rational seconds
and a JSON payload. Resolve onset as the latest predecessor onset plus offset,
or offset from zero. Reject negative offsets, dangling edges and cycles.
Use the first frame/sample at or after onset, counted from zero. Preserve exact
fractions on disk as strings. Layer deps are outgoing invalidations, e.g. a ball
lists its shadow. A timeline edge instead names earlier prerequisites.

The first integration target is challenge F, a dropped ball. A height edit must
move the collision, contact and impact sound while preserving identity, material,
geometry and fixed backdrop. Publish a verified branch separately. The original
is the rollback point. Procedural data supplies measured motion and sound for a
small synchrony experiment.
Built as `pipelines/counterfactual_event.py` (`genesis counterfactual-event`): height, restitution, material
or release edits, each verified against its causal cone, with the factual clip as the rollback point.

* `pipelines.impact.Drop(height_m: float, release: Fraction, material: str,
  fps: Fraction, sample_rate: int)` is a bounded generator configuration with
  defaults. Materials are wood and steel. The window is two seconds.
* `simulate(drop)` returns a clip with `timeline`, `heights` (T float, metres of
  clearance sampled at frame starts) and `audio` (N float mono, linear, [-1,1]).
  The contact event is `impact`. Training inputs exclude labels, ids and timestamps.
  Counterfactual families must stay in a single split.
* Model inputs remain B,C,T,H,W for video, with B,T,N,D tokens internally.
  Sampling integrates from noise to clean. Existing preview decoding remains a proxy.
