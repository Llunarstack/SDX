# Frontier audio and 3D generation: what transfers to SDX

Date: 2026-12-19. Author: research-frontier-audio-3d. Scope: audio and 3D systems, mapped onto SDX subsystems
(Audio, Geometry, Genesis, Motion, Oracle, Velocity). `docs/RESEARCH.md` has no audio or 3D section (only image/video
landscape), so nothing here repeats it. Baseline state comes from `docs/genesis/AUDIT.md`: `models/audio_dit.py`
(untrained, I-U), `utils/audio/codec_bench.py` and `data/audio_audit.py` (I+T gates), `frontier/multiview.py` (Exp).

Evidence labels: **[doc]** read on the cited page this session; **[mem]** from my background knowledge, not verified
this session (treat as a lead, re-check before relying on it); **[spec]** speculation. "16 GB" = one RTX 5060 Ti.
Nothing below says SDX beats anything; SDX has no trained audio or 3D weights.

## 0. SDX audio baseline that the decisions below must respect

- `AudioDiT` [repo]: flow-matching DiT, one token per complex-STFT frame, `2*C*F` real/imag values projected to model
  width, exact `istft` decode (no vocoder), ~41M params at 24 kHz / n_fft 1024, multi-resolution STFT loss.
- Consequence [spec, from n_fft/4 hop convention in `mr_stft_loss`; actual hop not verified]: roughly 94 tokens/s, each
  token ~1026 raw values for mono. That is **uncompressed**: no learned latent, so 4 minutes of audio is ~22k tokens of
  1k-dim vectors. Every system below that scales (ACE-Step, Stable Audio, MMAudio) first compresses to a latent
  (21.5 Hz or lower) and diffuses there.

## 1. Audio systems

| System | Documented capability (URL) | Architecture | Strengths / weaknesses (source) | License / weights | Transferable to SDX | 16 GB |
|---|---|---|---|---|---|---|
| **ACE-Step v1** | Up to 4 min of music in ~20 s on A100; voice cloning, lyric editing, remix, lyric2vocal, singing2accompaniment; LoRA training released [doc: github.com/ace-step/ACE-Step; arxiv.org/abs/2506.00045] | Diffusion with Sana DCAE latent, lightweight linear transformer, MERT + m-hubert representation alignment (REPA) at train time [doc] | RTF 34x on 4090, 12.8x on 3090 at 27 steps; README says VRAM cut to 8 GB with offload [doc]. ControlNet training code and singing2accompaniment ControlNet still unchecked on roadmap [doc]. v1.5 announced 2026.01.28 [doc], v1.5 project page returned 404 so I could not read its claims | Apache-2.0 [doc] | Audio: REPA from frozen SSL encoder; linear attention for long sequences; retake/repaint style edits as a product contract; LoRA per style | Inference yes (8 GB claimed). Full training no (needs cluster) |
| **MusicGen** | Text/melody-conditioned music, mono and stereo [doc: arxiv.org/abs/2306.05284] | Single-stage transformer LM over EnCodec 32 kHz, 4 codebooks at 50 Hz, delay interleaving: 50 AR steps/s [doc: HF model card] | Simple, controllable; AR steps scale with length | Code MIT, **weights CC-BY-NC 4.0 (noncommercial)** [doc] | Audio: delay-pattern interleaving if SDX ever does a discrete LM; melody (chroma) conditioning | small 300M fits; irrelevant unless discrete route chosen |
| **Stable Audio Open 1.0** | Up to 47 s stereo 44.1 kHz from text; sounds and music [doc: HF card, arxiv.org/abs/2407.14358] | VAE 156M (Snake, 64-ch latent at 21.5 Hz) + T5-base + DiT ~1.06B; timing conditioning for variable length; DPM-Solver++ 100 steps, CFG 7 [doc] | Best FDopenl3 on AudioCaps among compared; weaker on music than SOTA; cannot do speech or singing; "and/then" prompts drop events; ~7,300 h CC data with Audible Magic screening [doc]. DiT ~5.9 GB, decode up to ~14.5 GB without chunking [doc] | Stability AI Community License; commercial use must go through stability.ai/license [doc]. Gated download | Audio: seconds-start/seconds-total timing conditioning (variable length with silence padding); CC-only data provenance recipe (PANNs music filter + fingerprint screening) for SDX's data audit | Inference yes (chunked decode). Training the VAE: 32 A100 for 183 h, no |
| **Stable Audio Open Small** | 11 s stereo 44.1 kHz, 0.5B params, Arm on-device apps [doc: HF card] | Latent DiT + autoencoder + T5; paired paper on adversarial post-training is only named, not read [doc] | Short clips only | Stability Community License [doc] | Velocity: few-step distillation target for SDX sampler (named, mechanism unverified) | Yes |
| **AudioLDM 2** | One framework for speech, music, SFX [doc: arxiv.org/abs/2308.05734] | "Language of audio" = AudioMAE features; GPT-2 predicts LOA from text, latent diffusion decodes [doc, abstract] | Unifies tasks; license not checked | not checked | Audio: SSL feature as intermediate "plan" token between text and signal | Not assessed |
| **MMAudio (video-to-audio)** | Video+text to synchronized audio; 8 s in 1.2-2.0 s on H100 [doc: arxiv.org/abs/2412.15322, github] | Flow matching; joint training on audio-visual + audio-text data; sync module from Synchformer 24 fps features injected per-token via adaLN; 157M / 621M / 1.03B variants [doc] | Beats open baselines on VGGSound metrics (authors' claim); speech from video is unintelligible mumble; weak on concepts outside VGGSound's 310 classes; diminishing returns with scale [doc] | Code MIT, **checkpoints CC-BY-NC 4.0** [doc] | Motion + Audio: frame-aligned adaLN sync conditioning; joint training with cheap text-audio data; sync metric (DeSync) as Oracle critic | 157M-1B inference yes (H100 timings only; GPU memory not reported) |
| **HunyuanVideo-Foley** | Text+video to Foley, ~100k h curated multimodal dataset [doc: arxiv.org/abs/2508.16930, abstract only] | Multimodal DiT, dual-stream audio-video joint attention + text cross-attention, representation alignment to SSL audio features [doc] | SOTA claims are authors' own, no metrics in abstract | Tencent Hunyuan community license; EU/UK/South Korea excluded and Replicate says research/non-commercial [search snippet only, license text not read] | Same as MMAudio; REPA appears in both ACE-Step and this one: convergent technique | Not assessed |
| **F5-TTS** | Zero-shot TTS, non-autoregressive, no duration model or phoneme alignment [doc: arxiv.org/abs/2410.06885, github] | Flow matching DiT, text padded with filler tokens to speech length, ConvNeXt text refiner, sway-sampling schedule [doc abstract; sway sampling named in abstract, details not read] | Fluent and fast; weights trained on Emilia (in-the-wild) | Code MIT, **weights CC-BY-NC** because of Emilia [doc] | Audio: filler-padding alignment-free text conditioning; infilling by masked conditioning (same trick as AudioDiT's "frames at t=0 are given audio") | Yes (small model) |
| **XTTS-v2** | Voice cloning from ~6 s clip, multilingual [doc: HF card] | Not on the page [undisclosed in page read; GPT-style AR + HiFiGAN decoder is my recollection, **[mem]**] | | Coqui Public Model License (CPML) [doc]; CPML is noncommercial **[mem]**, company defunct **[mem]** | Little; treat as legacy | Yes |
| **Suno (v5)** | Song generation; Studio, stems claimed by third parties. Official help page returned 404, so **no first-party capability facts read** | **Undisclosed.** [spec] Likely hierarchical/AR + diffusion hybrid; no evidence | Max length claims conflict across sources (4 vs 8 min) | Closed, API-less web product; commercial terms not read | Product pattern only: stems export, section editing, "persona/voice" objects as persistent assets (Genesis) | n/a |
| **Udio** | Blog index lists Styles (2025-03-31), Sessions (2025-06-26), Voices (2025-09-11); Warner (2025-11-19) and UMG (2025-10-29) partnerships [doc: udio.com/blog, titles only] | **Undisclosed** | Details of each feature not read | Closed; label deals signal licensed-training direction [doc, titles only] | Genesis: licensed-provenance metadata on every generated asset | n/a |
| **ElevenLabs** | TTS v3/v4/Flash/Multilingual, Eleven Music v2/v2.5, SFX v3 with looping, Scribe STT with diarization; median latencies 100-165 ms for Turbo/Flash/conversational [doc: elevenlabs.io/docs/overview/models] | **Undisclosed** | Latency figures exclude network [doc] | Closed API | Audio: SFX loop-aware generation as a first-class option; separate model tiers by latency (Velocity) | n/a |

### Codecs and representations

| Codec | Facts [doc] | License | Role for SDX |
|---|---|---|---|
| **EnCodec** (arxiv.org/abs/2210.13438) | Streaming encoder-decoder, RVQ, multiscale spectrogram discriminator, **loss balancer** (weight = fraction of gradient); transformer entropy coding saves up to 40% | Code MIT; audiocraft **weights CC-BY-NC 4.0** [doc: audiocraft README] | Steal the loss balancer; do not ship its weights commercially |
| **DAC** (arxiv.org/abs/2306.06546) | 44.1 kHz at 8 kbps (~90x), universal speech/music/environment, improved RVQGAN | Code and weights MIT [doc: github] | Best-licensed neural-codec benchmark candidate for `codec_bench` |
| **Mimi** (arxiv.org/abs/2410.00037 HTML v2) | 24 kHz, 12.5 Hz, ~1.1 kbps, 8 quantizers x 2048 entries, WavLM distillation into a split plain-VQ + 7-level RVQ, 80 ms streaming | Weights CC-BY 4.0, code MIT/Apache [doc: github.com/kyutai-labs/moshi]. Speech-trained, music suitability unverified | Split semantic/acoustic quantizer idea; adversarial-only loss gives better subjective but worse objective scores (so judge with listening tests, not just SNR) |
| **WavTokenizer** (arxiv.org/abs/2408.16532) | One codebook, 40 or 75 tokens/s at 24 kHz; large checkpoints trained on up to 80k h incl. music | MIT [doc: github] | Candidate if SDX wants a single-stream discrete LM; quality must go through `codec_bench` |
| **X-Codec** (arxiv.org/abs/2408.17175) | Adds semantic reconstruction (semantic encoder features) to RVQ to cut WER in audio LMs [abstract] | not checked | Evidence that acoustic-only codecs lose semantics; supports semantic regularization |
| **Stable Audio VAE** | 64-ch continuous latent at 21.5 Hz, Snake activations, no tanh on decoder (tanh added harmonic distortion) [doc] | Community License | Continuous latent reference design |
| **ACE-Step DCAE** | Sana deep-compression AE applied to mel/audio latents [doc abstract; exact input rep not read] | Apache-2.0 | Reference for aggressive compression + linear attention |

## 2. 3D systems

| System | Documented capability | Architecture | Strengths / weaknesses | License / weights | Transferable to SDX | 16 GB |
|---|---|---|---|---|---|---|
| **TRELLIS** (arxiv.org/abs/2412.01506, github.com/microsoft/TRELLIS) | Text/image to 3D, decodes to radiance fields, Gaussians or meshes [doc] | Unified Structured LATent (SLAT) on sparse voxels; two rectified-flow transformers (sparse structure, then latents); separate Gaussian/RF/mesh decoders with released checkpoints [doc] | One latent, several output formats | MIT [doc: repo] | Geometry/Genesis: **one latent, many decoders**; two-stage coarse occupancy then detail | Inference: repo VRAM figure not read; **[mem]** ~16 GB class |
| **TRELLIS.2** (arxiv.org/abs/2512.14692, github.com/microsoft/TRELLIS.2) | Image-to-3D, 4B params, 512/1024/1536 cubed resolutions, PBR attributes (base color, roughness, metallic, opacity); H100 times ~3 s / ~17 s / ~60 s; training code released [doc] | "Field-free" sparse voxel **O-Voxel** for open surfaces, non-manifold and internal geometry; SC-VAE with high spatial compression; flow matching [doc] | Handles non-watertight geometry (unlike SDF/iso-surface). **README requires >= 24 GB VRAM, verified only on A100/H100** [doc] | MIT, but depends on nvdiffrast and nvdiffrec under their own licenses [doc] | Geometry: field-free sparse voxel as the representation instead of SDF; PBR channels as latent attributes | **No at stated spec** (24 GB min). Lower resolution or quantized may fit [spec] |
| **Hunyuan3D 2.0 / 2.1 / 2mini** (arxiv.org/abs/2501.12202, github.com/Tencent-Hunyuan/Hunyuan3D-2) | Two stages: shape (Hunyuan3D-DiT, flow-based DiT) then texture (Hunyuan3D-Paint); 2.1 adds PBR texture model (1.3B), shape DiT 3.0B; 2mini 0.6B and Turbo/Fast (FlashVDM) variants; Blender addon via API server; **6 GB VRAM shape, 16 GB shape+texture** [doc] | Flow-matching DiT on a shape VAE latent, multi-view-diffusion texture painter [doc, paper abstract not re-read for VAE details] | Shape-then-paint lets texture be applied to handmade meshes [doc]. No speed numbers on page for FlashVDM | **Tencent Hunyuan Community License: excludes EU, UK, South Korea; >1M MAU needs separate license; may not use outputs to improve any other AI model** [doc: LICENSE page] | Geometry: decouple shape from texture; texture-for-existing-mesh = editable-asset contract; low-VRAM 0.6B shape model | Yes, borderline: 16 GB for shape+texture, 6 GB shape only |
| **Tripo** | API: auto rig with weight painting for 7 creature types, GLB/FBX/OBJ/STL in, rigged GLB/FBX out, ~30 s, bone naming incl. Mixamo/Unity/Unreal/VRM in v3.0 [doc: developers.tripo3d.com/en/models/rig]. Generation features not read first-party | **Undisclosed** | Rig-type check endpoint is free [doc] | Closed API; commercial/free-tier terms contradictory in secondary sources (unverified) | Motion: rig-check-before-rig as Oracle precondition; skeleton-naming targets | n/a |
| **Meshy** | Rigging API: biped or quadruped only, GLB input <= 380k triangles, face toward +Z, `height_meters`, nine skeleton templates, optional finger bones, walk/run animations returned; v1 API sunsets 2027-03-15 [doc: docs.meshy.ai/api/rigging-and-animation] | **Undisclosed** | Documented hard limits (no bas-relief, no untextured meshes) | Closed API | Motion: explicit input-validation contract (orientation, tri budget, body type) | n/a |
| **3D Gaussian Splatting** (arxiv.org/abs/2308.04079) | >= 30 fps at 1080p novel-view synthesis [doc] | Anisotropic 3D Gaussians, interleaved optimization and density control, visibility-aware rasterizer [doc] | Training suggests 24 GB for paper quality, ~8 GB estimated with limited densification (author-unconfirmed) [doc] | **Inria/MPII license: noncommercial research only; commercial needs prior consent** [doc: LICENSE.md] | Geometry: splats as cheap view-dependent preview layer. Avoid the reference rasterizer for commercial use; re-implement or use permissive forks [spec] | Yes (small scenes) |
| **NeRF** (arxiv.org/abs/2003.08934) | View synthesis via MLP radiance field | Volume rendering | Slow; surfaces not explicit | n/a | Background only; `frontier/multiview.py` tri-plane is already a NeRF-family field | Yes |
| **NeuS** (arxiv.org/abs/2106.10689) | Surface reconstruction by volume-rendering an SDF, no masks needed [doc] | Unbiased SDF-based weight function in volume rendering [doc] | Better thin structures and occlusion than DVR/IDR per authors | not checked | Geometry: SDF-in-volume-rendering loss for clean surface extraction from SDX's tri-plane fit | Yes |
| **nvdiffrast** (github.com/NVlabs/nvdiffrast) | Differentiable rasterization primitives | CUDA/OpenGL rasterizer | Used by TRELLIS.2 for rendering [doc] | **NVIDIA Source Code License (1-Way Commercial): research/evaluation use only for most users** [doc: LICENSE.txt] | Geometry/Oracle: render-and-compare losses. **Do not adopt for shipped code**; use PyTorch3D, Kaolin or a plain-PyTorch rasterizer (licenses not checked) | Yes |
| **MeshGPT** (arxiv.org/abs/2311.15475) | Triangle meshes as token sequences, compact artist-like topology [doc] | Graph-conv VQ vocabulary of triangle embeddings + decoder-only transformer [doc] | Official weights/code status not checked | not checked | Geometry: triangle-as-token with learned vocabulary | Small models yes |
| **MeshAnything / V2** (arxiv.org/abs/2406.10163, github.com/buaacyw/MeshAnything) | Converts dense meshes to artist-like meshes; **<= 800 faces (V2: 1600)**, ~7 GB VRAM, ~30 s on A6000 [doc] | VQ-VAE + shape-conditioned decoder-only transformer [doc abstract] | Needs sharp input shape; poor on weak feed-forward outputs [doc] | **S-Lab License 1.0: noncommercial only** [doc] | Geometry: retopology as generation; face-budget is the binding constraint | Yes |
| **BPT** (arxiv.org/abs/2411.07025) | Meshes beyond 8k faces [doc] | Blocked and Patchified Tokenization: block-wise indexing + patch aggregation, ~75% shorter sequences [doc] | License not checked | not checked | Geometry: tokenization compression is what moves the face budget from 800 to 8k+ | Training no, inference unverified |
| **UniRig** (arxiv.org/abs/2504.12451, github.com/VAST-AI-Research/UniRig) | Skeleton + skinning for diverse models; FBX/GLB out; Rig-XL ~14k models [doc] | Autoregressive transformer with **Skeleton Tree Tokenization**, bone-point cross-attention for skin weights [doc] | Bad skeleton ruins skinning; released checkpoint is on Articulation-XL2.0, not full Rig-XL; skin training >= 60 GB [doc] | MIT [doc] | Motion: skeleton-as-tree tokens (valid topology by construction); skin from bone-point attention | Inference >= 8 GB yes. Training no |
| **MagicArticulate** (arxiv.org/abs/2502.12135) | Static model to articulation-ready; Articulation-XL benchmark >33k models [doc, abstract] | Autoregressive skeleton generation + functional-diffusion skinning (**[mem]**, abstract cut off before that point) | License not checked | not checked | Motion: benchmark data; skeleton ordering | Not assessed |
| **RigNet** (arxiv.org/abs/2005.00559) | Neural rigging, skeleton + skinning from a mesh [doc, title/abstract] | GNN-based (**[mem]**) | Older; license not checked | not checked | Motion: baseline for comparing UniRig-style methods | Yes (small) |
| **CAD-Recode** (arxiv.org/abs/2412.14042, github.com/filaPro/cad-recode) | Point cloud to **CadQuery Python code** that rebuilds a CAD model; Qwen2-1.5B base with extra projector layer [doc] | Sketch-extrude sequence as Python code, pretrained-LLM exposure to Python helps | Dataset on HF; repo license not stated on page | Not stated [doc] | Geometry + Genesis: procedural/parametric entities stored as *code*, so edits are exact and diffs are text. SDX already has the Blender adapter as an executor | 1.5B yes |

## 3. The 15 most valuable techniques (value vs cost), with training status

Ranked: cost is single-GPU engineering plus data/compute. "Inference-only" = no SDX weights needed.

| # | Technique | Subsystem | Training? | Why / source |
|---|---|---|---|---|
| 1 | **Render-and-compare Oracle for 3D** (render candidate from N views, compare with reference/depth, flag drift) using a permissively-licensed rasterizer | Oracle, Geometry | Inference-only | Tri-plane fit already has multiview; avoids nvdiffrast license; cheap. [spec on exact rasterizer choice] |
| 2 | **Rig validity contracts** before any rig call: orientation, face budget, body type, rig-check (Tripo free rig-check, Meshy +Z / 380k / biped-quadruped limits) | Motion, Oracle | Inference-only | Documented hard limits [doc]; zero training; prevents silent bad rigs |
| 3 | **Procedural/CAD-as-code entities** stored in Genesis as executable scripts (CadQuery/Blender) with parameters | Genesis, Geometry | Inference-only (use a code LLM); training only if reverse-engineering from point clouds | CAD-Recode [doc]; edits stay exact, diffs are text, fits transaction/timeline model |
| 4 | **Codec decision gate**: run DAC, Mimi, WavTokenizer, Stable-Audio-style VAE and SDX's raw STFT through `codec_bench` on SDX's own audio before picking | Audio, Oracle | Inference-only (adapters from local weights) | Section 4 |
| 5 | **Timing/length conditioning + silence-padded variable length** (Stable Audio) | Audio | Needs-training (small change to AudioDiT conditioning) | [doc] one scalar conditioning, removes fixed-length limit |
| 6 | **Representation alignment (REPA) to a frozen SSL audio encoder** during training (ACE-Step: MERT, m-hubert; HunyuanVideo-Foley: SSL features) | Audio | Needs-training | Two independent systems claim faster convergence [doc]; one auxiliary loss, small code |
| 7 | **Frame-aligned sync conditioning via adaLN** from video features (MMAudio) + DeSync-style onset metric | Motion, Audio, Oracle | Needs-training for the generator; the sync metric is inference-only | [doc]; the metric alone gives Oracle a video-audio critic without any generator |
| 8 | **Retake/repaint/extend edit contract** on audio regions (ACE-Step UI tab) built on AudioDiT's existing masked-frames infilling | Audio, Genesis | Inference-only (given any trained model) | [doc] retake with variance control; infilling already in `flow_sample` |
| 9 | **One latent, many decoders** (TRELLIS SLAT to Gaussians/RF/mesh) for SDX 3D: a single entity latent with preview (splat) and export (mesh) heads | Geometry, Genesis | Needs-training for decoders | [doc]; lets Genesis store one thing and derive views |
| 10 | **Loss balancer** (EnCodec): each loss weight = fraction of total gradient | Audio, Velocity | Needs-training (drop-in for any multi-loss training incl. `mr_stft_loss` + adversarial) | [doc]; removes loss-scale tuning |
| 11 | **Shape/texture decoupling** (Hunyuan3D): texture an existing mesh | Geometry, Genesis | Needs-training for the painter; reuse is inference-only if a licensed painter exists (Hunyuan license excludes EU/UK/KR and model-improvement use) | [doc] |
| 12 | **Skeleton Tree Tokenization** for any SDX rig model: tokens that guarantee tree validity | Motion | Needs-training | [doc] UniRig; valid-by-construction beats post-hoc repair |
| 13 | **Compressive mesh tokenization** (BPT block/patch) when/if SDX trains an artist-mesh model | Geometry | Needs-training | [doc] ~75% shorter sequences; 800 to 8k+ faces |
| 14 | **Few-step distillation / Heun and interval CFG already in SDX; add guidance distillation** (Hunyuan3D Fast = guidance distillation halves DiT time; Turbo = step distillation) | Velocity | Needs-training (distillation) | [doc] named on Hunyuan3D page; mechanism for audio from SAO-Small is unverified |
| 15 | **Data provenance screening** (PANNs music filter + fingerprint service, CC-only) recorded per asset in Genesis | Genesis, Oracle | Inference-only | [doc] Stable Audio Open recipe; extends `data/audio_audit.py`; licensing is the main commercial risk of the open ecosystem (see section 6) |

### 3.1 Codec and representation decision before training an audio generator

1. **Do not train on raw complex STFT frames at ~1k dims/token for music-length audio.** Every scaling system compresses first
   (21.5 Hz continuous: Stable Audio [doc]; DCAE: ACE-Step [doc]; 12.5 Hz discrete: Mimi [doc]). Keep `AudioDiT` STFT as the
   lossless short-clip baseline (SFX, one-shots: 1 to 10 s, where cost is small) and as the invertibility reference.
2. **Gate, then choose.** Run `codec_bench` on SDX's real data with DAC (MIT weights, 44.1 kHz), a Stable-Audio-style
   VAE trained locally, and WavTokenizer; candidate must pass the per-failure-mode scores (band energy, transients,
   pre-echo, stereo, loudness, pitch), not one blended number. Mimi only if speech is a target.
3. **Continuous latent + flow matching is the better fit** for SDX's existing DiT/flow-matching stack than discrete LM
   codes [spec]: reuses `flow_sample`, Heun and interval CFG; avoids multi-codebook delay patterns.
4. **Trainable codec on 16 GB is a risk**: Stable Audio's VAE took 183 h on 32 A100 [doc]. Practical path: start from a
   permissively licensed pretrained codec (DAC MIT) or distill a smaller VAE from it, and measure first.
5. **License hygiene**: EnCodec/MusicGen/MMAudio/F5 weights are CC-BY-NC [doc]; do not make them a dependency of the
   commercial path. Train SDX weights on data with recorded provenance.
6. If a semantic hook is wanted, add a semantic-distillation or REPA loss (Mimi WavLM split-VQ; X-Codec; ACE-Step
   REPA) rather than a separate semantic stage.

## 4. Feasibility on 16 GB (summary)

| Task | Fits? | Basis |
|---|---|---|
| ACE-Step inference | Yes with offload (8 GB claimed) | [doc] README |
| Stable Audio Open inference | Yes, use chunked decode | [doc] 5.9 GB DiT, ~14.5 GB decode |
| MMAudio S/M/L inference | Likely; memory not reported | [doc] timings on H100 only |
| TRELLIS.2 inference | **No at stated spec (24 GB)** | [doc] |
| Hunyuan3D 2 shape / shape+texture | Yes (6 GB / 16 GB, borderline) | [doc] |
| MeshAnything / UniRig inference | Yes (~7 GB / >= 8 GB) | [doc] |
| UniRig skin training | No (>= 60 GB) | [doc] |
| Any codec or generator training from scratch at SOTA scale | No | SAO training figures [doc] |
| SDX-scale AudioDiT (~41M) and small codec experiments | Yes | repo |

## 5. Claims hygiene (could not verify, or conflicting)

| Claim as commonly repeated | Status |
|---|---|
| "Suno v5 makes up to 8-minute / 4-minute songs" | Sources conflict; first-party help pages returned 404; unverified |
| "Suno/Udio are diffusion (or AR) models" | Undisclosed by both; any architecture statement is speculation |
| "Suno exports 12 stems" | Third-party only; other sources name 4 (vocals, drums, bass, other); unverified |
| "Tripo free-tier outputs are CC BY 4.0 / paid is commercial" | Secondary sources only; Tripo's own terms not read |
| "Meshy free tier allows commercial use with attribution" | From a competitor blog and reviews; Meshy terms not read; Meshy rigging page says biped/quadruped only |
| "HunyuanVideo-Foley is research-only" vs "Tencent community license" | Search snippets conflict; license text not read |
| "ACE-Step v1.5 is much better" | v1.5 page 404; only the README news line seen |
| "ACE-Step beats Suno" / "SOTA lyric alignment" | Authors' claims in abstract; independent evaluation not found |
| "TRELLIS.2 runs on consumer GPUs" | README says >= 24 GB, tested on A100/H100 [doc] |
| "MMAudio is real-time" | 8 s clip in 1.2-2.0 s on H100 only [doc]; not measured on consumer GPUs here |
| "Stable Audio Open can do music as well as Suno" | Paper: weaker than SOTA on music, no vocals, no speech [doc] |
| "Mimi is a general audio codec" | Designed for speech dialogue [doc]; music quality unverified |
| "Open weights = free for commercial use" | False for MusicGen, EnCodec, MMAudio, F5-TTS (CC-BY-NC), MeshAnything (S-Lab noncommercial), 3DGS reference code (noncommercial), nvdiffrast (research use), XTTS (CPML); Hunyuan3D excludes EU/UK/KR |
| "TRELLIS 2B / 16 GB" figures for v1 | VRAM figure not read this session; do not quote |
| MagicArticulate "functional diffusion", RigNet "GNN", XTTS architecture, CPML noncommercial, Coqui defunct | [mem] only |
| Licenses of BPT, MeshGPT, MagicArticulate, RigNet, NeuS, DAC-derived forks, CAD-Recode | Not checked; do not assume permissive |
| Not covered at all | NeRF successors, generative-splat feed-forward models (LGM etc.), Hunyuan3D-Omni, PartCrafter-type part-level generators, Udio/Suno API terms, music LMs beyond MusicGen (e.g. YuE, DiffRhythm), ThinkSound license |

## Sources

Read successfully (page content retrieved this session):
- https://github.com/ace-step/ACE-Step
- https://arxiv.org/abs/2506.00045
- https://arxiv.org/abs/2306.05284
- https://huggingface.co/facebook/musicgen-small
- https://arxiv.org/abs/2407.14358
- https://arxiv.org/html/2407.14358
- https://huggingface.co/stabilityai/stable-audio-open-1.0
- https://huggingface.co/stabilityai/stable-audio-open-small
- https://arxiv.org/abs/2412.15322
- https://arxiv.org/html/2412.15322v2
- https://github.com/hkchengrex/MMAudio
- https://arxiv.org/abs/2410.06885
- https://github.com/SWivid/F5-TTS
- https://arxiv.org/abs/2410.00037
- https://arxiv.org/html/2410.00037v2
- https://github.com/kyutai-labs/moshi
- https://arxiv.org/abs/2408.16532
- https://github.com/jishengpeng/WavTokenizer
- https://arxiv.org/abs/2408.17175
- https://arxiv.org/abs/2306.06546
- https://github.com/descriptinc/descript-audio-codec
- https://arxiv.org/abs/2210.13438
- https://github.com/facebookresearch/audiocraft
- https://arxiv.org/abs/2308.05734
- https://huggingface.co/coqui/XTTS-v2
- https://arxiv.org/abs/2508.16930
- https://elevenlabs.io/docs/overview/models
- https://www.udio.com/blog
- https://arxiv.org/abs/2412.01506
- https://github.com/microsoft/TRELLIS
- https://arxiv.org/abs/2512.14692
- https://github.com/microsoft/TRELLIS.2
- https://arxiv.org/abs/2501.12202
- https://github.com/Tencent-Hunyuan/Hunyuan3D-2
- https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE
- https://arxiv.org/abs/2311.15475
- https://arxiv.org/abs/2406.10163
- https://github.com/buaacyw/MeshAnything
- https://github.com/buaacyw/MeshAnything/blob/main/LICENSE.txt
- https://arxiv.org/abs/2411.07025
- https://arxiv.org/abs/2504.12451
- https://github.com/VAST-AI-Research/UniRig
- https://arxiv.org/abs/2502.12135
- https://arxiv.org/abs/2005.00559
- https://arxiv.org/abs/2308.04079
- https://github.com/graphdeco-inria/gaussian-splatting
- https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md
- https://arxiv.org/abs/2106.10689
- https://arxiv.org/abs/2003.08934
- https://github.com/NVlabs/nvdiffrast
- https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt
- https://arxiv.org/abs/2412.14042
- https://github.com/filaPro/cad-recode
- https://developers.tripo3d.com/en/models/rig
- https://docs.meshy.ai/api/rigging-and-animation

Inaccessible (HTTP 404): https://suno.com/blog/v5, https://help.suno.com/en/articles/8105153-introducing-v5,
https://help.suno.com/en/articles/8105153, https://ace-step.github.io/ace-step-v1.5.github.io/.

Surfaced by web search only, pages not read (used only to flag conflicting claims in section 5): help.suno.com
v5 article snippets, tripo3d.ai About page and review blogs, Meshy pricing/license secondary sources, Hugging Face
HunyuanVideo-Foley NOTICE and Replicate listing.

SDX repo files read for baseline: docs/genesis/AUDIT.md, models/audio_dit.py (header and docstrings), grep of docs/RESEARCH.md headings.
