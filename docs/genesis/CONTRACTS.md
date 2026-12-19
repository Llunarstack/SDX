# SDX Genesis — Shared Contracts (v0)

Canonical Python implementations live in [`utils/world/`](../../utils/world/).
JSON shapes below are the on-disk / IPC contract. Fields may grow; unknown keys must be ignored by readers.

Schema version field: `"schema": "sdx.world.v0"`.

## WorldObject

Persistent identity for one semantic entity in a still (or later, a world).

```json
{
  "schema": "sdx.world.v0",
  "id": "obj_000",
  "semantic_class": "character",
  "label": "person",
  "bbox": [10, 20, 200, 400],
  "mask_ref": "masks/obj_000.png",
  "material_tags": ["skin", "fabric"],
  "locks": ["identity", "geometry"],
  "uncertainty": 0.15,
  "relations": [{"type": "occludes", "target": "obj_001"}],
  "meta": {}
}
```

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| id | string | yes | Stable within a project |
| semantic_class | string | yes | e.g. character, prop, text, background |
| label | string | no | Human / detector label |
| bbox | [x0,y0,x1,y1] | no | Pixel coords |
| mask_ref | string | no | Path relative to project root |
| material_tags | string[] | no | |
| locks | string[] | no | identity, geometry, color, material, position, texture |
| uncertainty | number 0–1 | no | |
| relations | object[] | no | |
| meta | object | no | Extension bag |

`meta` keys with an owner (readers that do not know a key ignore it):

| Key | Owner | Shape | Meaning |
|-----|-------|-------|---------|
| pose | `pipelines/scene_edit.py` | `{"x": m, "z": m, "radius": m}` | Sphere resting on the floor (centre height = radius). x right, z away from the camera |
| rgb | `pipelines/scene_edit.py` | `[r, g, b]`, 0–255 | Albedo for the deterministic renderer |
| sound | `pipelines/scene_edit.py` | bool | Emits a noise burst seeded by the CRC32 of `id` |

When `pose` is present, `bbox` is written back from it by the camera projection, so the 2D box cannot disagree with the 3D pose.

## Layer

One independently editable plane (raster + metadata).

```json
{
  "id": "layer_character",
  "name": "Character",
  "kind": "semantic",
  "object_id": "obj_000",
  "rgba_ref": "layers/layer_character.png",
  "opacity": 1.0,
  "visible": true,
  "z_index": 10,
  "locks": [],
  "deps": ["layer_shadow"],
  "dirty_deps": false
}
```

`kind` values in v0: `semantic`, `background`, `typography`, `shadow`, `reflection`, `adjustment`, `latent`.

## LayerStack

```json
{
  "schema": "sdx.world.v0",
  "width": 1024,
  "height": 1024,
  "layers": [ "...Layer..." ]
}
```

Composite rule (v0): bottom-to-top alpha over in `z_index` ascending order; invisible layers skipped.

## GenerationTransaction

```json
{
  "schema": "sdx.world.v0",
  "id": "tx_001",
  "target": "obj_000",
  "operation": "change_material",
  "payload": {"material": "leather"},
  "protected": ["identity", "camera", "background"],
  "expected_effects": ["appearance"],
  "status": "open",
  "verification": null,
  "rollback": null
}
```

Statuses: `open` → `verified` | `failed` → `committed` | `rolled_back`.

## Audio arrays

Mono is `(n,)`. Stereo is channel-first `(2, n)`, row 0 left and row 1 right, as in torch and torchaudio.
Helpers in `utils/audio` take and return this layout. `pipelines.video.controls._write_wav` takes `(n, 2)`
frames, so transpose only when writing a file, as `genesis scene-edit` does with `scene.mix().T`.

## Counterfactual edits

An edit changes one cause of one object and is judged against the factual clip, which stays the rollback
point. Every difference must lie in the cause's future: events of other objects keep their times and payloads,
frames before the earliest changed motion event and samples before the earliest changed sound are
byte-identical, and so are other objects' stems and every pixel outside the edited object's footprint.
`pipelines.counterfactual_event` names a dropped ball's events `<id>:hold`, `release`, `impact<k>`,
`sound<k>` and `rest`. A sound event follows its impact by the sound's travel time to the camera.

## SdxProjectV0 (`.sdx` directory or zip)

A project is a folder (or zip of the same layout):

```
project.sdx/
  project.json
  rgb.png
  layers/
  masks/
  controls/          # optional depth/normal/pose/seg
  history/           # optional transaction log
```

`project.json`:

```json
{
  "schema": "sdx.project.v0",
  "format": "sdx",
  "version": 0,
  "prompt": "...",
  "negative_prompt": "",
  "seed": 42,
  "rgb_ref": "rgb.png",
  "world": { "objects": [] },
  "layers": { "schema": "sdx.world.v0", "width": 0, "height": 0, "layers": [] },
  "typography": [],
  "controls": {},
  "provenance": {
    "created_utc": "...",
    "generator": "sdx",
    "git_commit": null,
    "tools": []
  }
}
```

Export targets (v0): flat PNG always; transparent PNG per layer; OpenRaster `.ora` (`utils/generation/export_ora.py`, `genesis ora`); minimal multi-layer PSD (`utils/generation/export_psd.py`, `genesis psd`). Prefer ORA for editor round-trips.

## Timeline (`sdx.timeline.v1`)

Canonical implementation: [`utils/world/timeline.py`](../../utils/world/timeline.py). Each event has an `id`, `kind`, optional `object_id`, `after` predecessor ids, `offset` as a rational-second string, and a JSON `payload`. Onset is the latest predecessor onset plus offset, or the offset from zero. Frame and sample indices are the first tick at or after onset. `SdxProjectV0.project.json` does not currently serialize this graph; harnesses such as `pipelines/counterfactual_event.py` build a `Timeline` in memory. See [WORLD.md](WORLD.md).

```json
{
  "schema": "sdx.timeline.v1",
  "fps": "24",
  "sample_rate": 48000,
  "events": [
    {"id": "release", "kind": "release", "offset": "0", "after": [], "object_id": "ball", "payload": {}}
  ]
}
```
