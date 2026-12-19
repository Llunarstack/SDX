# Frontier image and video generation: transferable ideas for SDX (as of 2026-12-19)

Scope: extends `docs/RESEARCH.md` (sections "Image generation landscape, architecture, and workflows (2026)" and "Modern diffusion & flow ideas (2024-2026)") and `docs/genesis/AUDIT.md`. It does not repeat them. SDX baseline assumed: DiT + flow matching (I+T, no shipped checkpoint), VideoDiT v2 (SDPA, QK-norm, temporal RoPE, checkpointing; I-U/Exp), AudioDiT (I-U), `layers.py` v0, deterministic typography, quality loop/critics, RAG, `--ideas`. No claim here says SDX beats anything.

Evidence tags: **[F]** = page was fetched and read; **[S]** = only a search-result summary was seen (treat as secondary); **[spec]** = my speculation, not documented. "Undisclosed" = the vendor publishes no architecture.

Subsystem key: Image, Motion, Synapse (adapters/reference conditioning), Oracle (critics), Velocity (performance), Director (intent/collaboration), RAG, Flow (workflows).
16 GB column assumes one RTX 5060 Ti (16 GB), bf16/fp8 weights, offload allowed. Fit statements marked [spec] are my arithmetic from parameter counts, not measurements.

---

## 0. Delta against the existing notes (what changed or was missing)

| Item in RESEARCH.md / AUDIT.md | Status found 2026-12 |
|---|---|
| "GPT Image 1.5" listed as frontier spatial/typography model | OpenAI's own model page says `gpt-image-1.5` was **shut down 2026-12-01**; replacements named "GPT-Image-2.6 Sunburst / Flare" [F]. Refresh the table; do not cite 1.5 as current. |
| "Midjourney v7" as artistic reference | Secondary sources report V8 Alpha (2026-03-17), V8.1 (2026-04-14), V8.2 with an instruction "Edit Model" (2026-07-24) [S]; Midjourney docs returned 403, so unverified. |
| "Qwen-Image-2512" | Superseded in news by Qwen-Image-2.0 (tech report arXiv 2605.10730, Qwen3-VL condition encoder + MMDiT, unified gen+edit; weight release not stated) [F]. Also missing from notes: **Qwen-Image-Layered** (RGBA layer decomposition, Apache-2.0), Edit-2509/2511 [F]. |
| "LTX family = unified image+video" | LTX-2 is a **joint audio-video** model (14B video + 5B audio streams, bidirectional cross-attention), with a revenue-gated licence [F][S]. |
| FLUX.2 mentioned by name only | Now documented: Mistral-3 24B VLM + rectified-flow transformer, retrained VAE, up to 10 reference images, 4 MP [F]. |
| "Seedream ... versatile commercial-style OSS" | Sources read (arXiv abstract, blog titles) describe Seedream 4.0/4.5 as a unified T2I+edit+multi-image system; I found **no open-weights statement**. Treat the "OSS" label in RESEARCH.md as unverified. |
| "No built-in DMD/consistency trainer" (RESEARCH.md §4) | Still true, and it is now the largest documented speed lever (see rCM, Decoupled-DMD, TurboDiffusion below). |
| Sora | OpenAI's system-card page carries a footnote: "As of April 26, 2026, the Sora product is no longer available" [F]. Weights never open. |
| Video/world models | Not covered in the image-focused sections: Veo 3.1, Kling-Omni, GWM-1, Genie 3, Seedance 2.0, Wan 2.2, HunyuanVideo 1.5 all added below. |

---

## 1. Image systems

| System | 1. Documented capabilities | 2. Architecture | 3. Strengths / weaknesses | 4. Licence / weights | 5. Transferable technique -> SDX subsystem | 6. 16 GB fit |
|---|---|---|---|---|---|---|
| **GPT Image (OpenAI)** | Image generation + edit endpoints, text+image in, image out; inpainting supported; 1.5 shut down 2026-12-01 [F] openai.com/api page. Launch post claims better edit preservation and denser text (self-reported) [S]. | Undisclosed. Speculation [spec]: autoregressive/natively multimodal LLM head (fal listing calls it "natively multimodal language model" [S]). | Strength (vendor claim): edit fidelity, text. Weakness: closed, versions retire within about a year, so pipelines pinned to a model ID break. | Closed API. | Treat model IDs as swappable behind a capability contract (Flow): pin by capability, record snapshot id in the `.sdx` provenance. Input-fidelity style knob (how strictly to preserve source pixels) as an explicit edit parameter -> Director/Image. | N/A (API) |
| **Nano Banana / Nano Banana Pro (Gemini 3 Pro Image)** | 2K/4K output; consistent likeness for up to 5 people; blends up to 14 inputs; Search grounding; text rendering and in-image translation preserving layout; camera/lighting/colour-grade control; SynthID on every output [F] blog.google. Vertex page (search summary) says thinking is always on and cannot be lowered [S]; launch date shown inconsistently (Nov 2025 vs May 2026) [S]. | Undisclosed. Speculation [spec]: Gemini decoder with image output heads; the visible "thinking" stage suggests plan-then-render. | Strength: reasoning-driven layout, grounding, multi-reference. Weakness: higher cost/latency than Flash Image (vendor says so) [F]; closed. | Closed API. | **Plan-before-render**: an explicit VLM/LLM reasoning pass that emits a structured scene plan (Blueprint) before denoising -> Director + Image. Grounding = retrieval at plan time -> RAG. Provenance watermark/credential -> Flow. | N/A |
| **Imagen (Google)** | Already in RESEARCH.md (glyph paths). No new primary source read. | Undisclosed. | - | Closed. | - | N/A |
| **Midjourney (V7 -> V8.x)** | Omni Reference (V7), style/moodboard references, V1 image-to-video (5 s clips, extendable) all reported by secondary sources only [S]; official docs 403 [F-failed]. | Undisclosed. | Strength: aesthetic breadth (reputation, not measured here). Weakness: no API-grade control; claims unverifiable here. | Closed. | Style-reference + personalization as a learned per-user embedding rather than a prompt string -> Synapse/Director (SDX Style Genome already approximates; the gap is a trained style encoder). | N/A |
| **FLUX.1 / Kontext** | Kontext: one model for generation and editing; character consistency across repeated edits; 3-5 s per 1024^2 image; KontextBench 1026 pairs over 5 tasks (local/global edit, character ref, style ref, text edit) [F-search summary of arXiv 2506.15742] [S]. | Documented: 12B rectified-flow transformer in latent space, trained with a **velocity-only target on a concatenated sequence of context-image tokens and instruction/target tokens** [S]. | Strength: simple, reproducible recipe; open dev weights. Weakness: dev weights non-commercial; identity drift over many edits is the documented problem it targets. | Kontext dev: open weights, non-commercial; Pro API-only [S]. | **In-context reference tokens**: concatenate reference latents into the sequence with distinct positional offsets, train a LoRA with ordinary flow loss -> Synapse. Cheapest documented route to editing + reference generation. KontextBench categories = ready-made Oracle eval taxonomy. | Needs a base DiT first; LoRA fine-tune of a ~1-2B SDX model plausible [spec]. FLUX.1 12B bf16 about 24 GB, needs fp8/offload [spec]. |
| **FLUX.2** | Multi-reference (up to 10 images), up to 4 MP, better typography and prompt adherence; combined generation+editing; [dev] 32B, [pro]/[flex] hosted, [klein] small Apache variant "coming soon" at launch [F] bfl.ai/blog/flux-2. | Documented: latent flow matching; **Mistral-3 24B VLM** supplies world knowledge, rectified-flow transformer handles spatial/material/composition; **latent space retrained from scratch** ("Learnability-Quality-Compression trilemma"), VAE Apache-2.0 [F]. | Strength: VLM as text encoder = world knowledge. Weakness: VLM encoder alone is 24B, which is a heavy memory cost. | dev: open weights, non-commercial, commercial licence via BFL [F]. klein 4B Apache-2.0, 9B non-commercial per a news summary [S]. | (a) **VLM-as-encoder** instead of T5: SDX can adopt a small VLM (Qwen-VL class, 3-8B) as frozen condition encoder -> Image. (b) VAE re-training around learnability (SDX has RAE/REPA already) -> Image. | 32B + 24B VLM: only with heavy quantization/offload [spec]; klein 4B plausible. |
| **Qwen-Image / Edit / Layered / 2.0** | 20B; strong CJK/English text; Edit (2025-08-18), Edit-2509 multi-image, Edit-2511, 2512, Layered (2025-12-19), 2.0 (2026-02-10, native 2K, typography) [F] github README. | Documented: 20B MMDiT, frozen **Qwen2.5-VL** condition encoder + VAE; **MSRoPE** positional encoding (arXiv 2508.02324) [S]; 2.0: Qwen3-VL encoder + MMDiT, parameters not stated [F]. | Strength: open Apache-2.0, text. Weakness: 20B is large; 2.0 weights unconfirmed. | Qwen-Image Apache-2.0 [F]; Layered Apache-2.0 per HF card [S]; 2.0 unknown. | Qwen-Image-Edit pattern: feed the source image to **both** the VLM encoder (semantics) and the VAE (appearance) -> Synapse. Community offload recipes (layer offload, FP8) are the Velocity reference [F]. | 20B bf16 about 40 GB [spec]; README cites community layer-offload to about 4 GB VRAM (slow) [F]. |
| **Qwen-Image-Layered** | Decomposes one RGB image into variable-count semantically separate **RGBA layers**; editing one layer leaves others untouched; CVPR 2026 [S]. | Documented: shared RGBA-VAE (RGB and RGBA in one latent space), **VLD-MMDiT** (variable layer count), multi-stage adaptation of a pretrained generator; text-to-multi-RGBA is weak [S] arXiv 2512.15603. | Strength: native editability. Weakness: reported limited T2-multi-layer quality. | Apache-2.0 [S]. | **Layer-native latent**: RGBA-capable VAE + layer-index positional axis. This is the principled upgrade for SDX `layers.py` v0 (currently dirty-flag stubs per AUDIT) -> Image/Flow. | Layered 20B-class: offload only [spec]. A small RGBA-VAE fine-tune is the feasible local piece. |
| **Recraft V3/V4** | V4 (2026-02, V4.1 2026-05 per third parties) outputs real editable **SVG**; prompts up to 10k chars; docs say style creation/prompt editing not yet in V4 [S] (Cloudflare, Prodia, Recraft docs listed by search). | Undisclosed. | Strength: vector/design output. Weakness: fewer edit tools in V4 (vendor docs). | Closed. | Vector-native output path: LLM/VLM emits SVG, deterministic rasteriser verifies -> SDX typography/`.sdx` project (Flow). Inference-only, no diffusion needed. | N/A |
| **Ideogram 3.0 / character** | Style References up to 10 images (docs), saved Character from one photo; text rendering positioned as a strength [S] docs.ideogram.ai. | Undisclosed. | Third-party text-accuracy percentages are unverified (see section 5). | Closed. | Reference-set style conditioning (N refs -> pooled style token) -> Synapse. | N/A |
| **Stable Diffusion 3 / 3.5, SDXL** | SD3 paper: rectified flow with biased noise sampling, MMDiT with separate image/text streams [S] arXiv 2403.03206. | Documented (MMDiT). | Largest ecosystem of adapters. 3.5 licence terms not verified here. | Not verified here. | Already reflected in RESEARCH.md (logit-normal timestep sampling). No new action. | SDXL/SD3-M fit comfortably [spec]. |
| **HiDream-I1** | 17B; Full (50+ steps), Dev (28), Fast (14) [S]. | Documented: dual-stream then single-stream DiT, both with **dynamic MoE** (arXiv 2505.22705) [S]. | Strength: sparse compute. Weakness: pipeline depends on Llama-3.1-8B encoder (Llama licence). | Transformer MIT; text encoders carry own licences [S]. | Sparse MoE FFN: raises capacity at constant active FLOPs, but needs from-scratch training -> low priority for 16 GB training. | 17B: offload only [spec]. |
| **Seedream 4.0/4.5, SeedEdit** | One framework for T2I, edit, multi-image composition (arXiv 2509.20427; 4.5 beats 4.0 per authors) [S]. | Paper exists; details not read. | - | No open-weights statement found. | Single-model "generate = edit = compose" training mix -> Image/Synapse (same lesson as Kontext). | N/A |
| **Z-Image / Z-Image-Turbo** | 6B; Turbo = 8 NFE, guidance 0; card says "fits comfortably within 16G VRAM consumer devices"; Base/Edit variants "to be released" [F]. | Documented: **S3-DiT** single stream (text, semantic, VAE tokens in one sequence); **Decoupled-DMD** distillation: CFG-augmentation is the distillation engine, distribution matching is only a regulariser (arXiv 2511.22699, 2511.13649) [F][S]. | Strength: size/speed. Weakness: Turbo lacks CFG-based controls (negative prompts). | Apache-2.0 [F]. | (a) Single-stream layout = SDX-scale proof that 6B suffices; (b) **Decoupled-DMD recipe** is the concrete few-step method to copy -> Velocity. | Fits 16 GB (card). |
| **ControlNet / IP-Adapter / LoRA / DoRA** | IP-Adapter: decoupled cross-attention over image tokens, composable with ControlNet/T2I-Adapter (arXiv 2308.06721) [S]. ControlNet: trainable encoder copy [S, secondary]. DoRA: magnitude/direction decomposition of LoRA [S, secondary]; the arXiv pages for ControlNet and DoRA were not directly read. | Documented (older). | ControlNet copies the encoder, so it adds notable compute (survey statement) [S]. | Varied. | Already in repo (`models/conditioning.py`, `models/lora.py`). Only new idea: in-context tokens (Kontext) replace most ControlNet/IP-Adapter needs for edit-style tasks with one mechanism -> Synapse. | LoRA/DoRA train on 16 GB [spec]. |
| **Few-step / one-step** | MeanFlow: learns **average velocity**; 1-NFE ImageNet-256 FID 3.43 from scratch, no distillation (arXiv 2505.13447) [S]. rCM: continuous-time consistency + score-distillation regulariser, validated to 14B video models, about 1-4 steps, "roughly matches DMD2 with better diversity" (author claim) [S]. Shortcut models: only seen as a baseline name [S]. | Documented. | MeanFlow evidence is ImageNet-scale, not T2I. rCM/TurboDiffusion claims are the authors'. | Code on GitHub (thu-ml/TurboDiffusion, NVlabs/rcm) [S]. | Distillation trainer for SDX flow model -> Velocity (needs-training). MeanFlow as optional objective -> Image (research). | Distilling a 1-2B model is feasible on 16 GB [spec]. |
| **Unified understanding + generation** | BAGEL: decoder-only, Mixture-of-Transformer experts (understanding vs generation), 7B active/14B total; emergent free-form editing, future-frame prediction, "world navigation" (arXiv 2505.14683) [S]. | Documented. | Authors' leaderboard claims are self-reported. | Open weights; licence not verified here. | MoT split (separate generation-expert weights sharing attention with understanding experts) is the clean way to attach a reasoning VLM to a DiT -> Director/Oracle. | 14B: offload only [spec]. |

---

## 2. Video and world-model systems

| System | 1. Documented capabilities | 2. Architecture | 3. Strengths / weaknesses | 4. Licence / weights | 5. Transferable technique -> SDX subsystem | 6. 16 GB fit |
|---|---|---|---|---|---|---|
| **Veo 3.1 (Google)** | Ingredients-to-Video (multi-reference), Frames-to-Video (first+last), Extend (continues from last second), audio across modes, Insert object; Remove "coming soon" [F] blog.google/veo-updates-flow. Search summary adds up to 3 reference images, 9:16, 1080p/4K upscaling [S]. | Undisclosed. | Strength: native audio + reference control. Weakness: extension chains the last second only (drift risk, [spec]); API/Flow feature parity differs [F]. | Closed. | **Frame-mask conditioning**: train VideoDiT with random first/last/anchor frame masks so first-last, extend and image-to-video are one inference mode -> Motion. Multi-reference "ingredients" = Kontext-style tokens in video -> Synapse. | N/A |
| **Kling / Kling-Omni (O1), 3.0** | Kling-Omni report (arXiv 2512.16776, 2025-12-18): text, reference images and video context into one multimodal representation; in-context generation, reasoning-based editing, instruction following [F]. Kling 3.0 reported 2026-02, 5-15 s [S]. | Undisclosed beyond "unified multimodal representation"; no parameters or weights disclosed [F]. | Vendor comparisons vs Veo 3.1 / Runway Aleph are internal and unverified [S]. | Closed. | One model for generate + edit + reference via a shared multimodal instruction prefix (same lesson as Kontext, in video) -> Director/Synapse. | N/A |
| **Runway Gen-4.5 / GWM-1** | GWM-1: autoregressive, frame-by-frame, real-time, built on Gen-4.5; Worlds / Avatars / Robotics variants; action conditioning (camera pose, events, robot pose, speech); 720p, up to 2 min [F] runway.com. Gen-4.5 native audio/multi-shot editing "coming soon" [F]. | Partly disclosed: AR on Gen-4.5; size, latency, fps, data undisclosed [F]. | Not listed: limitations, fps, latency [F]. | Closed (SDK on request). | **Action-conditioned AR video**: camera pose as a per-frame conditioning token -> Motion; the `WorldIR` camera/scene state in `utils/world` is the natural source of those actions. | N/A |
| **Genie 3 (DeepMind)** | Real-time 720p, 24 fps, consistency "a few minutes", visual memory about 1 min; promptable world events; limitations: limited action space, multi-agent, text only if in prompt, no exact geography [F]. | Documented only as frame-by-frame auto-regressive generation conditioned on world description and actions [F]. | Few minutes, not hours (vendor statement). | Limited research preview. | Persistent-state loop: SDX's WorldIR holds ground truth so the video model need not remember -> Motion/Flow. | N/A |
| **Seedance 1.0 / 2.0 (ByteDance)** | 1.0 report (arXiv 2506.09113): multi-shot storytelling, about 10x speed-up by multi-stage distillation + system optimisation; 5 s 1080p in 41.4 s on L20 [S]. 2.0 (2026-02-12): joint audio-video, up to 9 images + 3 video + 3 audio references, stereo audio, 15 s, 480p/720p native (arXiv 2604.14148) [S]. | Report exists; "dual-branch diffusion" is a secondary claim, unverified [S]. | - | Closed (API). | Multi-shot = shot-list-conditioned generation: Director emits shot plan, VideoDiT consumes per-shot prompts + a shared subject token -> Director/Motion. | N/A |
| **Wan 2.1 / 2.2 / 2.5 / 2.6 (Alibaba)** | Wan2.2: open MoE A14B (27B total, 14B active) + **TI2V-5B** with Wan2.2-VAE 16x16x4 compression, 720p@24fps "runs on a single consumer GPU such as 4090" [F]. Wan 2.6: multi-shot, audio, 5-15 s at up to 1080p via hosted APIs [S]. | Documented: two experts split by **SNR threshold** (high-noise = layout, low-noise = detail) [F]. | Strength: genuinely open, consumer-sized 5B. 2.5/2.6 weight status unconfirmed (see section 5). | Wan2.2: **Apache-2.0** [F]. | (a) **Timestep-routed experts** -> Motion/Image. (b) **High-compression VAE (16x16x4)** is the single biggest 16 GB lever: fewer tokens -> Velocity. | TI2V-5B: 24 GB 4090 documented [F]; 16 GB with offload plausible, not documented [spec]. |
| **LTX-Video / LTX-2** | LTX-2 (arXiv 2601.03233): joint audio-video, 19B checkpoints in bf16/fp8/nvfp4, 8-step distilled, distilled-LoRA, x2 spatial and x2 temporal latent upscalers [F]. | Documented: asymmetric **dual-stream transformer, 14B video + 5B audio, bidirectional audio-video cross-attention, separate modality VAEs** [S]. | Strength: single-pass A/V sync, editing by conditioning on either stream. Weakness: licence. | Community licence: royalty-free below **$10M annual revenue**; at/above needs paid commercial licence; derivatives and fine-tunes inherit the licence; bans training competing models in commercial use [F] LICENSE-2. | Dual-stream + cross-attn is a direct design for joining SDX `audio_dit` and `video_dit`; distilled-LoRA and latent upscalers are Velocity patterns. | fp8 19B about 19 GB weights, so offload/fp4 needed [spec]. |
| **HunyuanVideo 1.5 (Tencent)** | 8.3B; 3D causal VAE 16x spatial / 4x temporal; 480p/720p, SR to 1080p; **SSTA** sparse attention about 1.87x end-to-end for 10 s 720p vs FlashAttention-3; step-distilled 480p I2V at 8-12 steps (up to 75% faster on 4090); min **14 GB GPU memory with offload** [F] HF card. No audio stated [F]. | Documented (arXiv 2511.18870). | Strength: smallest strong open video model with an official 14 GB floor. | `tencent-hunyuan-community` (terms not read in full) [F]. | SSTA, step-distilled variant, CFG-distilled (2x) -> Velocity. | **Official fit for 16 GB with offload** [F]. |
| **Sora 2 (OpenAI)** | Synchronised audio, improved physics/steerability; **product unavailable since 2026-04-26** per card footnote [F]. | Undisclosed [F]. | Safety-card risks: likeness misuse, misleading content [F]. | Closed, discontinued. | None technical; reinforces provenance/likeness controls as product requirements -> Flow. | N/A |
| **Long-context / AR video** | Self Forcing (arXiv 2506.08009): trains with the model's own KV-cached rollouts to fix exposure bias; 17 FPS sub-second latency on one H100; rolling KV cache [S]. FramePack (arXiv 2504.12626): packs input frames by importance so transformer context is **bounded regardless of length**; anti-drift inverted-order sampling [S]. TurboDiffusion (arXiv 2512.16093): SageAttention + sparse-linear attention + rCM + W8A8, claims 100-200x [S]. | Documented. | H100 and 100-200x figures are authors' claims on other hardware. | Code public [S]. | Bounded-context packing -> Motion (lets a 16 GB card extend clips). Quantised+sparse stack -> Velocity. | FramePack is built for low memory [spec; "6 GB" claim unverified]. |
| **Motion / camera conditioning** | CameraCtrl: plug-and-play camera module using **Plucker embeddings**, rest of base model frozen (arXiv 2404.02101, ICLR 2025). ReCamMaster: re-render an input video along a new camera path with a video-conditioning mechanism (arXiv 2503.11647) [S]. | Documented. | Needs paired camera-annotated video. | Research code. | Plucker camera adapter on VideoDiT; synthetic camera-annotated data can come from SDX's own `multiview`/Blender adapter -> Motion. | Adapter-only training is small [spec]. |

---

## 3. The 15 most valuable techniques for SDX (ranked by value vs cost)

Ranking logic: value = expected effect on SDX's stated goals (editability, controllability, 16 GB reality); cost = engineering + training compute. "Needs-training" means a trained checkpoint is required before it does anything; nothing here is validated on an SDX checkpoint, because none ships.

| # | Technique | Source evidence | Subsystem | Type | Why / cost note |
|---|---|---|---|---|---|
| 1 | **Plan-then-render with a VLM/LLM planner** (structured scene plan, grounding lookups before denoising) | Nano Banana Pro thinking + grounding [F/S]; FLUX.2 and Qwen-Image use VLM encoders [F] | Director, RAG | inference-only | Reuses Blueprint/PromptStack; costs one small local VLM call. Biggest controllability gain per line of code. |
| 2 | **VLM + OCR rubric critic with region-level fix** (verify, then re-denoise only failing boxes) | Kling-Omni "reasoning-based editing" [F]; SDX already has `quality_loop`/ObjectSpace | Oracle | inference-only | Upgrade critic from scalar score to per-object pass/fail; measure on KontextBench-style categories. |
| 3 | **Quantised + fast-attention inference stack** (SageAttention/INT8 or FP8, CFG-distilled, offload) | TurboDiffusion components [S]; HunyuanVideo 1.5 CFG-distilled 2x, offload [F] | Velocity | inference-only | Only measured numbers on SDX hardware count; target: fit VideoDiT sampling in 16 GB. |
| 4 | **Few-step distillation (Decoupled-DMD or rCM)** | Z-Image-Turbo 8 NFE [F]; rCM [S] | Velocity | needs-training | Largest documented speed lever; needs a trained teacher first. |
| 5 | **In-context reference tokens (Kontext-style) via LoRA** | Kontext arXiv 2506.15742 [S]; FLUX.2 10 refs [F] | Synapse | needs-training | One mechanism covers edit, character reference, style reference; velocity-only loss = SDX's existing objective. |
| 6 | **High-compression video VAE (16x16x4) and token budgeting** | Wan2.2-VAE [F]; HunyuanVideo 1.5 [F] | Motion, Velocity | needs-training (VAE) | Token count dominates VRAM; decide this before any large VideoDiT run. |
| 7 | **Frame-mask conditioning (first/last/anchor frames, extend)** | Veo 3.1 Frames/Extend [F] | Motion | needs-training | Train once with random masks; gives I2V, FLF2V, extend as one mode. |
| 8 | **Timestep-routed two-expert denoiser** | Wan2.2 SNR-split MoE [F] | Image, Motion | needs-training | Active params unchanged; can fine-tune two experts from one base on each noise half. |
| 9 | **Distilled-LoRA and latent upscaler cascade** (fast low-res base, swappable few-step delta, x2 spatial/temporal upscaler) | LTX-2 checkpoint list [F] | Velocity, Synapse | needs-training (small) | Decouples quality from speed; each piece trains independently. |
| 10 | **Layer-native RGBA latent + variable layer axis** | Qwen-Image-Layered [S] | Image, Flow | needs-training | Gives `layers.py` real content; start with RGBA-VAE fine-tune, which is small. |
| 11 | **Bounded-context frame packing for long clips** | FramePack [S] | Motion | needs-training (fine-tune) | Constant memory per extension; good fit for 16 GB. |
| 12 | **Plucker camera adapter** | CameraCtrl [S] | Motion | needs-training (adapter) | Camera path from WorldIR/Blender data supplies labels. |
| 13 | **Sparse tile attention for video (SSTA-like)** | HunyuanVideo 1.5 1.87x [F] | Velocity | needs-training (model must be trained with it) | Applying post hoc to a non-sparse model is not documented to work. |
| 14 | **Dual-stream audio-video with bidirectional cross-attention** | LTX-2 [S] | Motion, Director | needs-training (heavy) | SDX has both DiTs but no shipped weights; defer until each single-modality model works. |
| 15 | **MeanFlow average-velocity objective / Self-Forcing rollout training** | MeanFlow FID 3.43 ImageNet [S]; Self Forcing [S] | Image / Motion | needs-training (research) | Evidence is ImageNet or H100-scale; run as an ablation only. |

---

## 4. Per-subsystem summary (what to build first, honestly)

| Subsystem | First useful step | Evidence needed before claiming gains |
|---|---|---|
| Image | VLM encoder swap experiment; timestep-expert split | FID/CLIP + prompt-adherence on a held-out set at equal compute |
| Motion | Frame-mask conditioning + VAE compression decision | Temporal consistency metrics; VRAM and wall-clock measured on the 5060 Ti |
| Synapse | Kontext-style reference tokens as LoRA | Identity-preservation score on edit pairs; compare to existing IP-Adapter path |
| Oracle | Rubric critic with per-object verdicts | Agreement with human labels on a small labelled set |
| Velocity | Quantisation + CFG-distillation + offload profile; then DMD-style step distillation | Measured s/image and peak VRAM, before/after |
| Director | Planner emitting Blueprint JSON | Constraint-satisfaction rate on counts/relations/text |
| RAG | Grounding fetch at plan time | Retrieval hit-rate; provenance logged |
| Flow | Record model snapshot ids, licence class and watermark/provenance in `.sdx` | Reproducibility check: same plan, same seed |

---

## 5. Claims hygiene (repeated claims I could not verify)

| Claim seen in circulation | Status |
|---|---|
| "Kling 4.0 exists / native 30 s video" | One vendor-blog page title only [S]; no primary or corroborating source. Unverified. |
| "Wan 2.5 / 2.6 are open-source" | Third-party sites say so; Alibaba's press release snippet mentions features, not weights; Wan2.2 is the last verified open release (Apache-2.0) [F]. |
| "Midjourney V8.2 is the current default" | Secondary sources conflict (V8.1 vs V8.2 default); docs.midjourney.com returned 403. |
| "Midjourney V8 video model" | Not found. Only V1 image-to-video found [S]. |
| "Ideogram text accuracy 90-95% vs Midjourney 30-40%" | Single blog claim [S]; a benchmark site scores Ideogram V3 consistency 2.9/5 [S]. No reproducible source. |
| "HunyuanVideo 1.5 runs in 13.6 GB at 720p/121 frames" | Aggregator figure [S]. Official card says minimum 14 GB with offload [F]. Use 14 GB. |
| "FramePack runs in 6 GB VRAM" | Not confirmed by the paper pages I read [S]. |
| "TurboDiffusion gives 100-200x" | Authors' abstract claim, not independently reproduced [S]. Hardware and quality loss need the paper. |
| "Self Forcing 17 FPS" | H100 figure from authors [S]; not a consumer-GPU number. |
| "rCM matches DMD2 quality with better diversity" | Authors' claim [S]. |
| "Seedream is open-source" (as stated in RESEARCH.md) | No open-weights statement found in sources read. |
| "Seedance 2.0 uses dual-branch diffusion" | Secondary article only; official posts do not say so [S]. |
| "Kling-Omni beats Veo 3.1 / Runway Aleph" | Vendor-internal comparisons; unverified externally [S]. |
| "FLUX.2 [klein]: 4B Apache-2.0, 9B non-commercial" | News/search summary [S]; the BFL launch post says klein was "coming soon" [F]. Check the model card before relying on it. |
| "FLUX.2 [dev] is non-commercial" | BFL post confirms a separate commercial licence exists [F]; exact dev licence text not read. |
| "Nano Banana Pro always uses HIGH thinking" | Vertex page summary only [S]; the Google developer blog I fetched does not mention thinking [F]. Release date inconsistent across pages. |
| "GPT-Image-2.6 Sunburst/Flare" | Named as replacements on OpenAI's retired-model page [F]; I did not find a model card for them. |
| "Qwen-Image-2.0 weights are open" | Paper page and README do not say [F]. |
| "ControlNet / DoRA arXiv details" | arXiv pages for 2302.05543 and 2402.09353 were not directly read; descriptions come from secondary summaries [S]. |
| "SD 3.5 community licence terms" | Not verified in this pass. |
| "Sora 2 architecture (diffusion transformer, spacetime patches)" | Public lore from the original Sora report; the Sora 2 card discloses no architecture [F]. Treat as speculation. |
| Benchmarks and leaderboards | None of the quality rankings found were reproducible here; none are used in the tables above. |

---

## Sources

[F] = fetched and read; [S] = only search-result summary text seen; [F-failed] = could not access.

Fetched/read [F]:
- https://bfl.ai/blog/flux-2
- https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B
- https://huggingface.co/Lightricks/LTX-2
- https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2
- https://huggingface.co/tencent/HunyuanVideo-1.5
- https://github.com/QwenLM/Qwen-Image
- https://arxiv.org/abs/2605.10730
- https://arxiv.org/abs/2512.16776
- https://huggingface.co/TONGYI-MAI/Z-Image-Turbo
- https://developers.openai.com/api/docs/models/gpt-image-1.5
- https://openai.com/index/sora-2-system-card/
- https://blog.google/technology/developers/gemini-3-pro-image-developers/
- https://blog.google/innovation-and-ai/products/veo-updates-flow/
- https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/
- https://runway.com/research/introducing-runway-gwm-1

Search-result summaries only [S] (URLs surfaced by search; page body not read):
- https://arxiv.org/abs/2508.02324 (Qwen-Image)
- https://arxiv.org/abs/2512.15603 and https://huggingface.co/Qwen/Qwen-Image-Layered (Qwen-Image-Layered)
- https://arxiv.org/abs/2506.15742 (FLUX.1 Kontext)
- https://arxiv.org/abs/2403.03206 (SD3)
- https://arxiv.org/pdf/2511.22699v2 (Z-Image) and the Decoupled-DMD ID 2511.13649 as named by a search summary
- https://arxiv.org/abs/2505.22705 and https://huggingface.co/HiDream-ai/HiDream-I1-Full (HiDream)
- https://arxiv.org/abs/2509.20427 (Seedream 4.0/4.5)
- https://arxiv.org/abs/2506.09113 (Seedance 1.0)
- https://arxiv.org/pdf/2604.14148 and https://seed.bytedance.com/en/blog/official-launch-of-seedance-2-0 (Seedance 2.0)
- https://arxiv.org/abs/2601.03233 (LTX-2)
- https://arxiv.org/abs/2511.18870 (HunyuanVideo 1.5)
- https://arxiv.org/abs/2505.13447 (MeanFlow)
- https://arxiv.org/abs/2510.08431 and https://research.nvidia.com/labs/cosmos-lab/rcm/ (rCM)
- https://arxiv.org/abs/2512.16093 (TurboDiffusion)
- https://arxiv.org/abs/2506.08009 (Self Forcing)
- https://arxiv.org/abs/2504.12626 (FramePack)
- https://arxiv.org/abs/2404.02101 (CameraCtrl), https://arxiv.org/abs/2503.11647 (ReCamMaster)
- https://arxiv.org/abs/2505.14683 (BAGEL)
- https://arxiv.org/pdf/2308.06721 (IP-Adapter)
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-pro-image (Nano Banana Pro on Vertex)
- https://openai.com/index/new-chatgpt-images-is-here/ (GPT Image 1.5 launch)
- https://developers.googleblog.com/en/introducing-veo-3-1-and-new-creative-capabilities-in-the-gemini-api/ (Veo 3.1 API)
- https://venturebeat.com/technology/black-forest-labs-launches-open-source-flux-2-klein-to-generate-ai-images-in (FLUX.2 klein)
- https://www.alibabacloud.com/en/press-room/alibaba-unveils-wan2-6-series-enabling-everyone (Wan 2.6)
- https://www.recraft.ai/docs/recraft-models/recraft-V4 and https://developers.cloudflare.com/ai/models/recraft/recraftv4-vector/ (Recraft V4)
- https://docs.ideogram.ai/using-ideogram/features-and-tools/reference-features/style-reference (Ideogram)
- https://en.wikipedia.org/wiki/Midjourney, https://itdoeswhatnow.com/m/2026-03-17-midjourney-releases-v8-alpha/, https://techcrunch.com/2025/06/18/midjourney-launches-its-first-ai-video-generation-model-v1/ (Midjourney, secondary)
- https://www.wavespeed.ai/blog/posts/ai-video-generation-news-2026/ (Kling 3.0 / Seedance 2.0 timing, secondary)

Inaccessible [F-failed]:
- https://docs.midjourney.com/docs/models (HTTP 403)
