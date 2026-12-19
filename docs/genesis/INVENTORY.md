# Genesis subsystem inventory (living)

V15 status labels live in [`docs/v15/capabilities.json`](../v15/capabilities.json) and
[`docs/v15/README.md`](../v15/README.md). Many rows below marked I+T are helper modules whose only
importers are their own tests. An I+T helper is not a product capability. Prefer the V15 inventory
for program status.

Status: **I+T** implemented+tested · **I-U** implemented-untrained · **Exp** experimental · **Missing**

| Subsystem | Path | Status |
|-----------|------|--------|
| WorldIR / schemas | `utils/world/schema.py` | I+T |
| Transactions | `utils/world/transactions.py` | I+T |
| `.sdx` project | `utils/world/project.py` | I+T |
| Timeline | `utils/world/timeline.py` | I+T |
| Visual compiler / proof | `utils/world/compiler.py` | I+T |
| Proof detectors | `utils/world/proof_detectors.py` | I+T |
| Thought tokens | `utils/world/thought_tokens.py` | I+T |
| Event graph | `utils/world/event_graph.py` | I+T |
| Offscreen causes | `utils/world/offscreen.py` | I+T |
| Geometry programs | `utils/world/geometry_ops.py` | I+T |
| Provenance graph | `utils/world/provenance.py` | I+T |
| Typography | `utils/generation/typography.py` | I+T |
| Layers + shadows | `utils/generation/layers.py` | I+T |
| Genesis ops | `utils/generation/genesis_ops.py` | I+T |
| Adaptive denoise | `utils/generation/adaptive_denoise.py` | I+T |
| Backtracking | `utils/generation/backtrack.py` | I+T |
| Immune scan | `utils/generation/immune.py` | I+T |
| Object DNA | `utils/generation/object_dna.py` | I+T |
| Conservation | `utils/generation/conservation.py` | I+T |
| Constraints | `utils/generation/constraints.py` | I+T |
| Multi-hypothesis | `utils/generation/multi_hypothesis.py` | I+T |
| Instruction set | `utils/generation/instruction_set.py` | I+T |
| Semantic compute | `utils/generation/semantic_compute.py` | I+T |
| Brushstrokes | `utils/generation/brushstrokes.py` | I+T |
| Responsive aspect | `utils/generation/responsive.py` | I+T |
| ORA export | `utils/generation/export_ora.py` | I+T |
| Blender adapter | `utils/tools/blender_adapter.py` | I+T / Blocked |
| HVE router | `utils/tools/hve.py` | I+T |
| Style DNA | `utils/prompt/style_dna.py` | I+T |
| Motion DNA | `utils/prompt/motion_dna.py` | I+T |
| Creative intent | `utils/prompt/creative_intent.py` | I+T |
| Acoustic DNA | `utils/audio/acoustic_dna.py` | I+T |
| Counterfactuals | `data/counterfactual.py` | I+T |
| Editable scene (§54 B) | `pipelines/scene_edit.py` | I+T (deterministic) |
| Counterfactual event (§54 F) | `pipelines/counterfactual_event.py` | I+T (deterministic) |
| Mistake bank | `data/mistake_bank.py` | I+T |
| Curriculum | `training/curriculum.py` | I+T |
| Video temporal memory | `pipelines/video/temporal_memory.py` | I+T |
| AudioDiT | `models/audio_dit.py` | I-U |
| Negative research memory | `utils/research/negative_memory.py` | I+T |
| Shot list planner | `pipelines/video/shot_list.py` | I+T |
| Phoneme sync heuristic | `utils/audio/phoneme_sync.py` | I+T |
| LOD chooser | `frontier/lod.py` | I+T |
| Asset library | `utils/world/asset_memory.py` | I+T |
| Decision version control | `utils/world/version_control.py` | I+T |
| Exact product mode | `utils/generation/product_mode.py` | I+T |
| Environment / season aging | `utils/world/environment.py` | I+T |
| Infinite canvas | `utils/generation/infinite_canvas.py` | I+T |
| Relight helpers | `utils/generation/relight.py` | I+T |
| Visual search-replace | `utils/generation/search_replace.py` | I+T |
| ArtBench rubric | `utils/quality/artbench.py` | I+T |
| PSD writer (minimal) | `utils/generation/export_psd.py` | I+T |
| Photopea adapter | `utils/tools/photopea_adapter.py` | Blocked |
| Differentiable visual compiler | `utils/world/diff_compiler.py` | Exp / I-U |
| AudioDiT training hooks | `training/audio_dit_hooks.py` | I-U |
| Creative council | `utils/agentic/creative_council.py` | I+T |
| Material DNA | `utils/prompt/material_dna.py` | I+T |
| Film / camera DNA | `utils/prompt/film_dna.py` | I+T |
| Storyboard→Timeline | `pipelines/video/storyboard_bridge.py` | I+T |
| Face lock helpers | `utils/generation/face_lock.py` | I+T |
| NWOS session | `utils/world/nwos.py` | I+T |
| Depth layer order | `utils/generation/depth_layers.py` | I+T |
| Color manage | `utils/generation/color_manage.py` | I+T |
| Batch export pack | `utils/generation/batch_export.py` | I+T |
| Attention heatmap | `utils/quality/attention_map.py` | I+T |
| Audio stem router | `utils/audio/stem_router.py` | I+T |
| Palette lock | `utils/generation/palette_lock.py` | I+T |
| Scene graph | `utils/world/scene_graph.py` | I+T |
| Seed ledger | `utils/world/seed_ledger.py` | I+T |
| Composition transfer | `utils/generation/composition_transfer.py` | I+T |
| Region memory | `utils/generation/region_memory.py` | I+T |
| Lighting DNA | `utils/prompt/lighting_dna.py` | I+T |
| Mask algebra | `utils/generation/mask_ops.py` | I+T |
| Tile seam consistency | `utils/generation/tile_consistency.py` | I+T |
| Emotion DNA | `utils/prompt/emotion_dna.py` | I+T |
| Contact sheet | `utils/generation/contact_sheet.py` | I+T |
| Constraint solver | `utils/world/constraint_solver.py` | I+T |
| Frame pack | `pipelines/video/frame_pack.py` | I+T |
| Opacity ramps | `utils/generation/opacity_ramp.py` | I+T |
| Krita adapter | `utils/tools/krita_adapter.py` | Blocked |
| DNA bundle | `utils/prompt/dna_bundle.py` | I+T |
| Layer diff | `utils/generation/layer_diff.py` | I+T |
| Object registry | `utils/world/object_registry.py` | I+T |
| Smart crop | `utils/generation/smart_crop.py` | I+T |
| Loudness helpers | `utils/audio/loudness.py` | I+T |
| Aspect pack | `utils/generation/aspect_pack.py` | I+T |
| Negative bank | `utils/prompt/negative_bank.py` | I+T |
| Edge detect | `utils/generation/edge_detect.py` | I+T |
| Shot continuity | `utils/world/shot_continuity.py` | I+T |
| Histogram match | `utils/generation/histogram_match.py` | I+T |
| Grid layout | `utils/generation/grid_layout.py` | I+T |
| Chroma key | `utils/generation/chroma_key.py` | I+T |
| Beat sheet | `utils/world/beat_sheet.py` | I+T |
| Posterize / dither | `utils/generation/posterize.py` | I+T |
| Edit log | `utils/world/edit_log.py` | I+T |
| Vignette / grain / bleed | `utils/generation/vignette.py` + grain/bleed | I+T |
| Camera rig | `utils/prompt/camera_rig.py` | I+T |
| Watermark scan | `utils/generation/watermark_detect.py` | I+T |
| Safe area / text-safe | `utils/generation/safe_area.py` | I+T |
| Focus peaking | `utils/generation/focus_peaking.py` | I+T |
| Parallax preview | `utils/generation/parallax.py` | I+T |
| Prompt graph | `utils/world/prompt_graph.py` | I+T |
| Look stack / batch-look | `utils/generation/look_stack.py` | I+T |
| Job queue | `utils/world/job_queue.py` | I+T |
| Hash tree / atomic write | `utils/world/hash_tree.py` | I+T |
| Path sandbox / safe open | `utils/world/path_sandbox.py` | I+T |
| Audio spectrogram helpers | `training/audio_spectrogram.py` | I+T |
| Griffin–Lim invert | `training/audio_invert.py` | I+T |
| Mel filterbank | `training/audio_mel.py` | I+T |
| Frame continuity audit | `pipelines/video/frame_continuity.py` | I+T |
| Onset / silence helpers | `utils/audio/onset.py`, `utils/audio/silence.py` | I+T |
| Letterbox fit | `utils/generation/letterbox.py` | I+T |
| AudioDiT Euler sampler | `training/audio_dit_sample.py` | I-U |
| Block flow proxy | `pipelines/video/flow_proxy.py` | I+T |
| Shot timing / timecode | `utils/world/shot_timing.py` | I+T |
| Safe resize | `utils/generation/safe_resize.py` | I+T |
| DNA validate | `utils/prompt/dna_validate.py` | I+T |
| Matte crop | `utils/generation/matte_crop.py` | I+T |
| Project diff / layer hash | `utils/world/project_diff.py`, `utils/world/layer_hash.py` | I+T |
| Audio fade / mix / resample | `utils/audio/fade.py`, `mix.py`, `resample_linear.py` | I+T |
| Guidelines / dominant colors | `utils/generation/guidelines.py`, `dominant_colors.py` | I+T |
| Hold detect / flow proxy | `pipelines/video/hold_detect.py`, `flow_proxy.py` | I+T |
| Waveform dataset | `training/audio_dataset.py` | I+T |
| Capability scan | `utils/world/capability_scan.py` | I+T |
| Mask grow | `utils/generation/mask_grow.py` | I+T |
| AudioDiT CFG / log-spec | `training/audio_cfg.py`, `audio_log_spec.py` | I-U / I+T |
| Frame hash / seed noise | `pipelines/video/frame_hash.py`, `utils/generation/seed_noise.py` | I+T |
| BBox ops / RGB stats | `utils/generation/bbox_ops.py`, `rgb_stats.py` | I+T |
| Manifest IO / prompt budget | `utils/world/manifest_io.py`, `prompt_budget.py` | I+T |
| Negative merge / alpha stack | `utils/prompt/negative_merge.py`, `utils/generation/alpha_composite_stack.py` | I+T |
| Lab ΔE / poster grid / safe crop | `utils/generation/lab_convert.py`, `poster_grid.py`, `safe_crop.py` | I+T |
| AudioDiT checkpoint | `training/audio_checkpoint.py` | I-U |
| Scene cuts / JSONL / run lock | `pipelines/video/scene_cut.py`, `utils/world/jsonl_log.py`, `run_lock.py` | I+T |
| Fingerprint / weight parse | `utils/world/fingerprint.py`, `utils/prompt/weight_parse.py` | I+T |
| Trained audio/video products | — | Missing |
| Photopea live automation | — | Blocked (needs CDP bridge) |

`tests/test_genesis_wave*.py` covers many disconnected helpers. Passing those tests does not mean
the helper is wired into `sample.py` or `train.py`. Still missing: trained audio/video products.
Photopea CDP remains blocked. See [`docs/v15/audit/wave_triage.md`](../v15/audit/wave_triage.md).
