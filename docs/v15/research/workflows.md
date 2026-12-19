# Community workflow catalog

Date: 2026-12-19.

## What was inspected

**98** ComfyUI workflow JSON graphs stored under `docs/v15/_work/workflows_raw/` were parsed as data.
No custom node was installed or executed. Machine-readable rows: [workflows.json](workflows.json).

The sample is larger than the directive's minimum of 50. It is not a complete crawl of Civitai.
Civitai pages were not fetched in this merge. Graph filenames encode the upstream repository.

Node counts range from 4 to 211. All 98 files parsed as UI-format graphs.

Filename-based category counts (approximate; a graph can mix techniques):

| Category hint | Graphs |
|---|---:|
| video | 20 |
| identity / reference (IP-Adapter, InstantID, PuLID) | 14 |
| 3D / material | 13 |
| inpaint / detailer / Impact | 11 |
| upscale | 8 |
| ControlNet | 5 |
| audio | 5 |
| other image | 22 |

Frequent node types across the catalog include `CLIPTextEncode`, `LoadImage`, `VAEDecode`, `KSampler`,
`LoraLoaderModelOnly`, `UNETLoader`, `ModelSamplingAuraFlow`, `TextEncodeQwenImageEditPlus`, and
`FluxKontextMultiReferenceLatentMethod`. Frequent weight filenames include VAE / CLIP / T5 / Qwen /
Wan / SAM / YOLO face detectors. Those names are identifiers, not a licence grant.

## Transferable principles (not node copies)

1. **Separate identity, style, pose, and structure.** IP-Adapter / InstantID / PuLID graphs keep face
   identity off the text encoder. SDX Synapse should keep the same split: identity tokens, style
   tokens, and structural maps, with independent strengths.
2. **Inpaint is encode-mask-sample-composite.** Fooocus inpaint graphs VAE-encode with a mask, sample,
   then composite. SDX edits should preserve unmasked pixels by construction, then optionally refine.
3. **Detailers are detect-crop-resample-paste.** Impact Pack graphs run a detector, crop, resample,
   and paste. SDX Oracle should skip a detailer when the critic finds no defect.
4. **Tiled upscale needs overlap and colour match.** Ultimate SD Upscale and tiled IP-Adapter graphs
   exist because a single pass does not hold high resolution. SDX Velocity should treat tiling as a
   bounded, measurable finishing op.
5. **Video graphs pin first/last frames, control video, and low-VRAM block swap.** Wan / LTX /
   Hunyuan wrappers expose those as first-class inputs. VideoDiT should grow the same conditioning
   contract once weights exist.
6. **Image-to-3D is multi-view then reconstruct.** Hunyuan3D / TRELLIS graphs generate or accept
   views, then decode a mesh or splat. SDX Geometry should keep cameras and views in WorldIR rather
   than treating a mesh as an isolated file.
7. **Few-step distilled models change the control surface.** Lightning / Turbo graphs drop CFG.
   SDX should record the sampler family in the project provenance so a distilled checkpoint is not
   driven with base-model CFG assumptions.

## What SDX should not do

Do not import arbitrary Comfy graphs or custom nodes. `--export-comfy-workflow` already writes a
JSON sketch of sample args; a native Flow engine should be typed SDX nodes, with import limited to
recognised, data-only graphs.

## Licensing caveat

Upstream node packs and model weights have their own licences (some non-commercial). This catalog
does not authorise reuse of those weights. See [licensing.md](../licensing.md).
