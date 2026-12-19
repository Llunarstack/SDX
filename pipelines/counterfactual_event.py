"""Genesis Challenge F: drop a ball, change one cause, update exactly what depends on it.

Why this exists: an edit to a cause (how high a ball is dropped, how bouncy it is, what it is made of,
when it is let go) must reach everything downstream of it (its later motion, its shadow, its impact
sounds, the event timeline) and nothing else. A generator that re-renders the whole clip for an edit can
silently alter the backdrop, the other objects or the moments before the cause. Here the factual and the
counterfactual clip are each rendered from scratch, and ``intervene`` commits the counterfactual only if
measurements of their pixels and samples show that the change stayed inside its causal cone:

* events of every other ball are identical, in time and payload;
* frames before the earliest changed motion event are byte-identical (a timbre-only edit changes none);
* the stereo mix is byte-identical up to the earliest changed sound and differs within 1 ms of its onset;
* other balls' stems, and every pixel outside the edited ball's footprint, are byte-identical;
* in each clip, every sprite sits where the physics puts it (centroid within 0.25 px of the projection),
  and the contact times measured from the sprites match the impact events within 3 ms;
* in each clip, each stem holds exactly its ball's rings: inverse-filtering it recovers onsets at the sound
  events' samples, with strengths in the ratio of the impact speeds.

Each clip also reports its A/V sync, heard onsets against seen contacts, measured from the outputs alone.

Every output derives from ``Bounce`` specs: exact event times from the physics (``utils.world.timeline``),
frames from the Challenge B renderer (``pipelines.scene_edit``), impact sounds from the damped modes of the
impact fixture (``pipelines.impact``). The factual clip is the rollback point.

Deliberately a deterministic model: vertical point-mass bounces with constant restitution, no spin or drag,
and a rebound slower than ``REST_SPEED`` ends the bouncing. It is the contract a learned video and audio
generator must pass, not a claim about realism.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import Any

import numpy as np
from PIL import Image
from utils.audio.stereo import pan_mono
from utils.world.schema import WorldState
from utils.world.timeline import Event, Timeline
from utils.world.transactions import GenerationTransaction

from pipelines.impact import GRAVITY, MODES, PARTIAL, RADIUS, ring
from pipelines.scene_edit import SPEED_OF_SOUND, Camera, ball, build

FPS = Fraction(25)  # 40 ms: a whole number of GIF centiseconds, so the preview keeps time with the WAV
SECONDS = 3
REST_SPEED = 0.5  # m/s. A slower rebound would rise about a centimetre: treated as coming to rest.
CAUSES = ("height_m", "restitution", "material", "release")


@dataclass(frozen=True)
class Bounce:
    """One ball dropped onto the floor: where it is, how it looks, and the causes an edit may change."""

    id: str
    x: float  # metres right of the camera axis
    z: float  # metres in front of the camera
    rgb: tuple[int, int, int]
    height_m: float = 1.0  # clearance under the ball while it is held
    restitution: float = 0.6  # rebound speed / impact speed
    material: str = "wood"  # the timbre of its impacts, nothing else
    release: Fraction = Fraction(1, 4)  # seconds
    radius: float = RADIUS

    def __post_init__(self) -> None:
        if not 0.2 <= self.height_m <= 2.5 or not 0 <= self.restitution <= 0.95 or self.material not in MODES:
            raise ValueError(f"{self.id}: need height 0.2 to 2.5 m, restitution 0 to 0.95, material wood or steel")
        if not isinstance(self.release, Fraction) or not 0 <= self.release < SECONDS:
            raise ValueError(f"{self.id}: release must be a Fraction of a second inside the {SECONDS} s clip")


def demo_world() -> tuple[Bounce, ...]:
    """A wood ball on the left and, further back on the right, a steel one dropped later from lower."""
    return (
        Bounce("red", x=-0.7, z=3.0, rgb=(210, 60, 50)),
        Bounce(
            "blue",
            x=0.8,
            z=3.5,
            rgb=(60, 90, 200),
            height_m=0.8,
            restitution=0.75,
            material="steel",
            release=Fraction(1, 2),
        ),
    )


def _us(seconds: float) -> Fraction:
    """Quantize a physical duration once, to the microsecond, as ``impact.simulate`` does."""
    return Fraction(round(seconds * 1_000_000), 1_000_000)


def _reach(b: Bounce, cam: Camera) -> float:
    """Metres from the ball's floor contact to the camera, which is also the listener."""
    return math.dist((b.x, b.radius, b.z), (0.0, cam.height_m, 0.0))


def events(b: Bounce, cam: Camera) -> list[Event]:
    """Held from t = 0, released, impacts until a rebound is slower than REST_SPEED, then at rest.

    Each impact is heard once its sound has travelled to the camera.
    """
    heard = _us(_reach(b, cam) / SPEED_OF_SOUND)
    out = [
        Event(f"{b.id}:hold", "hold", object_id=b.id, payload={"height_m": b.height_m}),
        Event(f"{b.id}:release", "release", b.release, (f"{b.id}:hold",), b.id),
    ]
    prev, k = f"{b.id}:release", 1
    flight, speed = _us(math.sqrt(2 * b.height_m / GRAVITY)), math.sqrt(2 * GRAVITY * b.height_m)
    while True:
        rebound = b.restitution * speed if b.restitution * speed >= REST_SPEED else 0.0
        hit = f"{b.id}:impact{k}"
        out.append(Event(hit, "collision", flight, (prev,), b.id, {"speed_m_s": speed, "rebound_m_s": rebound}))
        out.append(Event(f"{b.id}:sound{k}", "sfx", heard, (hit,), b.id, {"material": b.material, "speed_m_s": speed}))
        if not rebound:
            return [*out, Event(f"{b.id}:rest", "rest", after=(hit,), object_id=b.id)]
        prev, k, flight, speed = hit, k + 1, _us(2 * rebound / GRAVITY), rebound


def heights(b: Bounce, clock: Timeline, n: int) -> np.ndarray:
    """Centre height at each frame start: held, then free fall, then a parabola after every impact."""
    t = np.arange(n) / float(clock.fps)
    dt = t - float(clock.at(f"{b.id}:release"))
    gap = np.where(dt < 0, b.height_m, b.height_m - GRAVITY / 2 * dt**2)
    for e in clock.events:
        if e.object_id == b.id and e.kind == "collision":
            dt = t - float(clock.at(e.id))
            gap = np.where(dt < 0, gap, e.payload["rebound_m_s"] * dt - GRAVITY / 2 * dt**2)
    return b.radius + np.maximum(gap, 0.0)


def _stem(b: Bounce, clock: Timeline, cam: Camera) -> np.ndarray:
    """The ball's impacts at the camera: inverse distance and equal-power pan, as in Challenge B."""
    mono = np.zeros(round(cam.seconds * cam.sample_rate))
    for e in clock.events:
        if e.object_id == b.id and e.kind == "sfx" and clock.sample(e.id) < mono.size:
            ring(mono, clock.sample(e.id), cam.sample_rate, b.material, e.payload["speed_m_s"])
    return pan_mono(mono / max(_reach(b, cam), 1.0), pan=b.x / math.hypot(b.x, b.z))


@dataclass
class Clip:
    """One world rendered from scratch: timeline, frames and stems, and what was measured from its pixels."""

    balls: tuple[Bounce, ...]
    camera: Camera
    timeline: Timeline
    heights: dict[str, np.ndarray]  # physics: centre height per frame, metres
    stems: dict[str, np.ndarray]  # (2, n) per ball
    frames: list[Image.Image] = field(default_factory=list)
    rows: dict[str, list[float]] = field(default_factory=dict)  # sprite centroid row per frame, from alpha
    footprint: dict[str, np.ndarray] = field(default_factory=dict)  # every pixel a ball's layers touched

    def mix(self) -> np.ndarray:
        out = np.zeros((2, round(self.camera.seconds * self.camera.sample_rate)), dtype=np.float32)
        for oid in sorted(self.stems):
            out += self.stems[oid]
        return out


def simulate(balls: tuple[Bounce, ...], camera: Camera | None = None) -> Clip:
    """Physics to timeline, then every frame and stem from the timeline. Nothing is reused between calls."""
    cam = camera or Camera(seconds=SECONDS)
    if len({b.id for b in balls}) != len(balls):
        raise ValueError("ball ids must be unique")
    clock = Timeline(tuple(e for b in balls for e in events(b, cam)), FPS, cam.sample_rate)
    n = round(cam.seconds * clock.fps)
    clip = Clip(
        balls, cam, clock, {b.id: heights(b, clock, n) for b in balls}, {b.id: _stem(b, clock, cam) for b in balls}
    )
    clip.rows = {b.id: [] for b in balls}
    clip.footprint = {b.id: np.zeros((cam.height, cam.width), dtype=bool) for b in balls}
    for i in range(n):
        world = WorldState(
            [ball(b.id, x=b.x, z=b.z, radius=b.radius, rgb=b.rgb, y=float(clip.heights[b.id][i])) for b in balls]
        )
        scene = build(world, cam)
        clip.frames.append(scene.composite())
        for b in balls:
            sprite = np.asarray(scene.images[f"sprite:{b.id}"])[..., 3]
            clip.footprint[b.id] |= (sprite > 0) | (np.asarray(scene.images[f"shadow:{b.id}"])[..., 3] > 0)
            w = sprite.sum(axis=1, dtype=np.float64)
            clip.rows[b.id].append(float(w @ (np.arange(w.size) + 0.5) / w.sum()))
    return clip


def heard_impacts(stem: np.ndarray, material: str, sr: int) -> list[tuple[int, float]]:
    """(onset sample, first-sample strength) of every ring in a stem, by cancelling the material's modes.

    A damped mode ``rho**n * cos(w * n)`` obeys ``y[n] = 2 rho cos(w) y[n-1] - rho**2 y[n-2]``, so filtering
    with the product of the modes' polynomials cancels every ringing tail. What is left is non-zero only where
    a ring starts and for the 4 samples after: a measurement with a known material, not blind onset detection.
    """
    freq, decay = MODES[material]
    rho = math.exp(-decay / sr)
    h = np.ones(1)
    for f in (freq, PARTIAL[0] * freq):
        h = np.convolve(h, [1.0, -2.0 * rho * math.cos(2 * math.pi * f / sr), rho * rho])
    x = stem.astype(np.float64).sum(axis=0)
    left = np.convolve(x, h)[: x.size]
    hit = np.abs(left) > 1e-4 * float(np.abs(left).max(initial=0.0))
    starts = [int(i) for i in np.flatnonzero(hit) if not hit[max(i - 4, 0) : i].any()]
    return [(i, float(left[i])) for i in starts]


def seen_contacts(clip: Clip, b: Bounce) -> dict[str, float]:
    """When the video shows each impact, in seconds, measured from the pixels.

    The sprite's row in the last frame before an impact back-projects to the ball's height; solving the fall
    from there, at the impact speed the timeline records, gives the moment it reached the floor. A video drawn
    a frame early or late is off by a whole frame (40 ms); this resolves about a millisecond.
    """
    cam, clock = clip.camera, clip.timeline
    out = {}
    for e in clock.events:
        i = clock.frame(e.id) - 1  # the last frame that starts before the impact
        if e.object_id == b.id and e.kind == "collision" and 0 <= i < len(clip.frames):
            y = cam.height_m - (clip.rows[b.id][i] - cam.height / 2) * b.z / cam.focal_px
            v, gap = e.payload["speed_m_s"], max(y - b.radius, 0.0)
            out[e.id] = i / float(clock.fps) + (v - math.sqrt(max(v * v - 2 * GRAVITY * gap, 0.0))) / GRAVITY
    return out


def consistency(clip: Clip) -> dict[str, dict[str, Any]]:
    """One clip on its own: its pixels and samples agree with its physics."""
    cam, clock = clip.camera, clip.timeline
    worst = max(
        abs(row - cam.project(b.x, float(y), b.z)[1])
        for b in clip.balls
        for row, y in zip(clip.rows[b.id], clip.heights[b.id])
    )
    out: dict[str, dict[str, Any]] = {"sprites_follow_physics": {"ok": worst < 0.25, "worst_px": worst}}
    n = round(cam.seconds * cam.sample_rate)
    for b in clip.balls:
        sounds = [e for e in clock.events if e.object_id == b.id and e.kind == "sfx" and clock.sample(e.id) < n]
        heard = heard_impacts(clip.stems[b.id], b.material, cam.sample_rate)
        onsets = [s for s, _ in heard]
        # Strength is proportional to impact speed, so consecutive ratios are the restitution, as heard.
        ratios = [later / first for (_, first), (_, later) in zip(heard, heard[1:])]
        want = [e2.payload["speed_m_s"] / e1.payload["speed_m_s"] for e1, e2 in zip(sounds, sounds[1:])]
        err = max((abs(p - q) for p, q in zip(ratios, want)), default=0.0)
        out[f"sounds_follow_physics:{b.id}"] = {
            "ok": onsets == [clock.sample(e.id) for e in sounds] and err < 1e-4,
            "onsets": onsets,
            "restitution_heard": [round(r, 4) for r in ratios],
        }
        seen = seen_contacts(clip, b)
        drift = max((abs(t - float(clock.at(k))) for k, t in seen.items()), default=0.0)
        # A/V sync from the outputs alone: each heard onset against its seen contact plus the sound's travel time.
        sync = [
            abs(s / cam.sample_rate - seen[e.after[0]] - float(e.offset))
            for s, e in zip(onsets, sounds)
            if e.after[0] in seen
        ]
        out[f"contacts_seen:{b.id}"] = {
            "ok": drift < 0.003,
            "worst_ms": 1000 * drift,
            "av_sync_ms": 1000 * max(sync, default=0.0),
        }
    return out


def compare(fact: Clip, cf: Clip, oid: str) -> dict[str, dict[str, Any]]:
    """The two clips against each other: every difference lies in the causal future of an edit to ``oid``."""
    clocks = (fact.timeline, cf.timeline)
    by_id = [{e.id: e for e in t.events} for t in clocks]
    changed = sorted(
        k
        for k in by_id[0].keys() | by_id[1].keys()
        if k not in by_id[0]
        or k not in by_id[1]
        or clocks[0].at(k) != clocks[1].at(k)
        or by_id[0][k].payload != by_id[1][k].payload
    )
    meta = by_id[1] | by_id[0]

    def earliest(k: str, unit: str) -> Any:
        return min(getattr(t, unit)(k) for t, events_of in zip(clocks, by_id) if k in events_of)

    motion = min((earliest(k, "at") for k in changed if meta[k].kind != "sfx"), default=None)
    sound = min((earliest(k, "sample") for k in changed if meta[k].kind == "sfx"), default=None)
    diff = [i for i, (p, q) in enumerate(zip(fact.frames, cf.frames)) if p.tobytes() != q.tobytes()]
    frames_ok = not diff if motion is None else not diff or Fraction(diff[0]) / clocks[0].fps >= motion
    a, b = fact.mix(), cf.mix()
    where = np.flatnonzero((a != b).any(axis=0))
    first = int(where[0]) if where.size else None
    sound = sound if sound is not None and sound < a.shape[1] else None
    window = fact.camera.sample_rate // 1000
    mix_ok = first is None if sound is None else first is not None and sound <= first < sound + window
    fp = fact.footprint[oid] | cf.footprint[oid]
    outside = sum(
        int(((np.asarray(p) != np.asarray(q)).any(axis=-1) & ~fp).sum()) for p, q in zip(fact.frames, cf.frames)
    )
    stems = [k for k in fact.stems if k != oid and not np.array_equal(fact.stems[k], cf.stems[k])]
    foreign = [k for k in changed if meta[k].object_id != oid]
    return {
        "other_events_unchanged": {"ok": not foreign, "changed": changed, "foreign": foreign},
        "frames_causal": {
            "ok": frames_ok,
            "earliest_motion_change_s": None if motion is None else str(motion),
            "first_changed_frame": diff[0] if diff else None,
            "changed_frames": len(diff),
        },
        "mix_causal": {"ok": mix_ok, "earliest_sound_change_sample": sound, "first_changed_sample": first},
        "rest_of_scene_unchanged": {
            "ok": not stems and outside == 0,
            "changed_other_stems": stems,
            "pixels_changed_outside_footprint": outside,
        },
    }


@dataclass
class Report:
    transaction: GenerationTransaction
    factual: Clip
    counterfactual: Clip

    @property
    def ok(self) -> bool:
        return self.transaction.status == "committed"

    @property
    def checks(self) -> dict[str, dict[str, Any]]:
        return (self.transaction.verification or {}).get("checks", {})


def _snapshot(balls: tuple[Bounce, ...], cam: Camera) -> dict[str, Any]:
    return {b.id: asdict(b) | {"release": str(b.release)} for b in balls} | {"camera": asdict(cam)}


def intervene(balls: tuple[Bounce, ...], oid: str, *, camera: Camera | None = None, **change: Any) -> Report:
    """Change one cause of one ball. The counterfactual commits only if every check passes; else roll back.

    The factual world is the rollback point: the caller keeps ``balls`` either way, and a committed report
    carries the counterfactual clip as a separate, verified branch.
    """
    if len(change) != 1 or not change.keys() <= set(CAUSES):
        raise ValueError(f"change exactly one of {', '.join(CAUSES)}")
    if oid not in {b.id for b in balls}:
        raise KeyError(oid)
    ((name, value),) = change.items()
    cam = camera or Camera(seconds=SECONDS)
    edited = tuple(replace(b, **change) if b.id == oid else b for b in balls)
    tx = GenerationTransaction(
        target=oid,
        operation=f"set {name}",
        payload={name: str(value)},
        protected=[b.id for b in balls if b.id != oid] + ["camera"],
        expected_effects=["timeline", f"stem:{oid}", "mix"]
        + ([] if name == "material" else [f"sprite:{oid}", f"shadow:{oid}", "frames"]),
    )
    tx.begin(_snapshot(balls, cam))
    fact, cf = simulate(balls, cam), simulate(edited, cam)
    checks = (
        {f"factual.{k}": v for k, v in consistency(fact).items()}
        | {f"counterfactual.{k}": v for k, v in consistency(cf).items()}
        | compare(fact, cf, oid)
    )
    tx.verify(ok=all(c["ok"] for c in checks.values()), details={"checks": checks}, candidate=_snapshot(edited, cam))
    if tx.status == "verified":
        tx.commit()
    else:
        tx.roll_back()
    return Report(tx, fact, cf)
