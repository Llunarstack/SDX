# SDX Genesis proof of concept: entity tokens vs a flat caption (toy scale)

The V15 roadmap treats an image as one rendered observation of a persistent, editable world. This experiment
tests the first falsifiable piece of that idea at toy scale. Does a generator conditioned on **persistent entity
tokens** preserve a scene, carry out a one-object edit with its physical consequence (the shadow), and render a
new viewpoint more reliably than the same generator conditioned on **the same facts as a flat caption**?

Status of this file: the sections up to "Results" were written **before any model was trained** and are not
edited afterwards. Results, the verdict and the analysis are appended below them.

Code: [`pipelines/genesis_lab.py`](../../pipelines/genesis_lab.py) (scenes, conditionings, training, metrics,
verdict); CLI `python -m scripts.tools genesis lab make|train|eval`; tests `tests/test_genesis_lab.py`.

## Setup

**Scenes.** 2-6 spheres (7-colour palette, distinct within a scene; radius 0.3-0.5 m; centre within 1.4 m of
the orbit axis) rest on a floor under one fixed directional light. The camera sits on a five-view orbit (-40,
-20, 0, 20, 40 degrees about the vertical axis through the scene centre). Rendering is done at 64x64 RGB by the
deterministic `pipelines/scene_edit.py` renderer: shaded spheres, soft floor shadows, layer stack and
painter's order. Two adaptations, both outside that file. First, the frame is rendered 160 rows tall and cut to the
64 rows below the horizon. This is the same pinhole with its sensor shifted, so the floor fills the frame. Second,
each shadow is drawn displaced along the fixed light. The light is fixed in the world, so the shadow direction in
the image turns with the camera. A valid scene keeps spheres clear of each other, keeps every sphere and shadow
in frame, and shows at least half of each sphere's disc (16 px minimum). Each scene is a pure function of its seed.

**Interventions** (ground truth, rendered from the same world): `color` recolours one sphere to an unused palette
colour; `move` relocates one sphere at least 0.6 m along the floor; `view` moves the camera to another orbit view.
Training uses unpaired single renders; the paired sets are only used for evaluation, on 256 held-out worlds
(eval seed 1; training seed 0; disjoint seed streams).

**Two conditionings: same facts, same backbone, same compute.**

| | entity | caption (baseline) |
|---|---|---|
| tokens | 1 camera + 6 sphere slots (absent slots get a learned "absent" vector) | 1 camera + 6 x 3 attribute words (colour, radius, position) |
| per token | all of one sphere's facts: albedo, radius, world centre (x, y, z) | one attribute of one sphere |
| binding | structural: one token per object | implied only by sequence position, as a caption binds words |
| identity | learned slot embedding (persistent id) | learned word-position embedding |
| value projections | 63 x W | 27 x W + 9 x W + 27 x W = 63 x W |
| mixer, backbone | 2-layer pre-norm transformer, then `DiT_Text` cross-attention | identical |

Every scalar is scaled to about [-1, 1] and expanded with 4-octave Fourier features. The camera token carries cos
and sin of the orbit angle. Positions are world-frame, so projecting the scene into the view is the model's job in
both arms.

*Why this baseline.* A conventional text-to-image DiT sees a caption: a sequence of word tokens, contextualised by
an encoder, read through cross-attention. The fairest version of that here has the same facts with no structure:
one token per attribute, ordered as a caption, a learned position per word, and the same encoder and backbone. The
only difference left between the two arms is whether the facts arrive **grouped by entity**. A single
concatenated vector (class-conditional style) would also carry the facts, but it changes the conditioning path
and the token count, which would confound the comparison.

**Backbone and training (identical for both arms).** `DiT_Text` on pixels: 64x64x3, patch 4 (256 tokens), width
256, depth 8, 4 heads, no autoencoder, no conditioning dropout and no guidance. The target is a point mass given
the scene. Rectified flow (`diffusion.flow_matching`: x_s = (1-s) x0 + s eps, v = eps - x0, SD3 logit-normal s).
AdamW at lr 3e-4, warm-up then cosine to 0.1x, batch 128, grad-clip 1, bf16 autocast, 40,000 training scenes. For
a given seed both arms draw **identical batches, noise and flow times** from one generator. The step count is the
same for every run; it is set from a throughput probe so one run takes at most about 8 minutes, and recorded below.
A run that hits its wall-clock cap is flagged as not compute-matched.

**Sampling.** Euler ODE, 32 steps, from noise (s = 1) to image (s = 0). **All four images of a world (base and
three edits) are generated from the same noise**, so any difference between them is caused by the conditioning
change. Noise is drawn on the CPU from fixed seeds, so every model sees the same noise.

**Seeds and spread.** Three training seeds per arm (fewer only if the GPU budget forces it; recorded below), three
noise seeds per evaluation, and 256 worlds. Each metric is reported per run as mean +- std over noise seeds, and per
arm as mean and min-max over training seeds.

## Measurements (all from pixels)

A colour segmenter labels pixels by chromaticity, which shading does not change. A pixel takes palette colour c
when it is within 0.1 of c and nearer to c than to the floor behind it. A colour is detected from 6 px up. The
shadow detector marks floor that is at least 20% darker than the empty background and at least one pixel away from
any sphere pixel, so anti-aliased rims are not counted. The tests check both readers against the renderer's own
masks. On ground truth, every metric below scores perfectly; on an empty floor, every metric fails.

| metric | definition |
|---|---|
| `leak` (edit locality) | mean over `color` and `move` edits of the mean absolute pixel change (0-255) between the generated base and the generated edit, **outside** the edited sphere's before and after footprints (sphere and shadow support, alpha > 0, dilated 1 px). Ground truth: exactly 0. |
| `edit_success` | the edited sphere's colour is detected within 3 px of its true centroid in the edited image. For recolours, the old colour must also be gone. |
| `move_shadow_iou` (shadow consistency) | pooled IoU (summed intersections over summed unions) of detected shadow pixels, generated vs ground truth, in the window around the moved sphere's old and new footprints. This tests whether the old shadow disappears and the new one appears in the right place. |
| `psnr_view`, `centre_err_view`, `miss_view` (viewpoint) | for the new-view image: PSNR against the ground-truth render; mean distance (px) between generated and true centroids of each colour detected in both; fraction of truly visible spheres not detected. |
| `count_acc` (counting) | fraction of generated images (all four conditions) whose set of detected colours equals the ground truth's. |
| descriptive only | PSNR per condition, whole-image `shadow_iou`, `centre_err_*`, `miss_*` per condition, `leak_color`/`leak_move`, loss curves, parameter counts, seconds per run. |

## Acceptance criteria (pre-registered)

**Learnability gate.** An arm passes when every one of its runs has `count_acc >= 0.3` and base PSNR at least
3 dB above the empty-floor PSNR on the same worlds. If neither arm passes, every criterion is INCONCLUSIVE.

A **comparison** passes only when *every* entity run beats *every* caption run, so their ranges do not overlap.
A **bar** is an absolute level that the mean entity run must reach.

| criterion | comparisons (entity must win) | bars (entity mean) |
|---|---|---|
| C1 edit locality | `leak` lower | `leak <= 2.0` and `edit_success >= 0.8` |
| C2 shadow consistency | `move_shadow_iou` higher | `move_shadow_iou >= 0.5` |
| C3 viewpoint | `psnr_view` higher **and** `centre_err_view` lower | `centre_err_view <= 2.0 px` and `miss_view <= 0.1` |
| C4 counting | `count_acc` higher | `count_acc >= 0.8` |

Per criterion: **GO** means entity wins every comparison and meets every bar. **PROMISING** means it wins every
comparison but misses a bar. **NO-GO** means it does not win. **INCONCLUSIVE** means the gate failed for both arms.
NaN fails every test. This rule is implemented once, in `genesis_lab.verdict`, and printed by `genesis lab eval`.

**Overall decision.**
* Scale up (more complex scenes, held-out views, 128 px, then natural data) only if no criterion is NO-GO and
  at least two are GO.
* If any criterion is NO-GO but another is GO or PROMISING, find out why at toy scale before spending money.
* If all are NO-GO, the entity tokenisation brings no advantage here; redesign before scaling.
* If all are INCONCLUSIVE, estimate the next budget from the loss curves and the gate gap.

**Budget.** At most 1 hour of GPU in total for this round (throughput probe, all training runs, evaluation), and
under 30 minutes per job, on one RTX 5060 Ti 16 GB shared through a lock.

**Known limitations.**
* The shadow is the renderer's soft round blob displaced along the light, not an exactly elongated sphere shadow,
  and shadows fall only on the floor.
* The projection is weak perspective. The palette is discrete. There are only five discrete views and no
  held-out angles, so this round does not test generalisation to new viewpoints.
* Training is pixel-space and lasts minutes.
* A GO here means "worth a larger experiment", not "better on natural images".

## Results

Not run yet at the time the sections above were written.
