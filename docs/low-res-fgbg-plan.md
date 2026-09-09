# Adaptive low-resolution FGBG processing — implementation plan

Status: proposal. Nothing in this document is implemented yet.

**Goal.** Replace the current `downscale_factor` mechanism with a resolution
policy that can choose the reduction factor itself, from the smallest insect we
need to catch and the video's own resolution, and that derives every dependent
parameter from that factor instead of leaving them fixed. Deep-learning
detection always stays at full resolution.

This supersedes `downscale_factor` rather than sitting beside it. There is one
knob, not two: `downscale_factor` keeps its name and its numeric meaning, and
gains `"auto"`. The correctness fixes in §1 and the refinement stage in §2.2
apply on *every* path, so a user who sets a manual factor gets them too — that
is what makes this a replacement and not a second, parallel feature.

---

## 1. Why `downscale_factor` needs replacing

### 1.1 The one thing it already gets right

`process_foreground_blobs` multiplies every blob centroid and box dimension
back up by the downscale factor before the area gate is applied
([insect_tracker.py:448-449](../src/polytrack/insect_tracker.py#L448-L449)), so
**everything downstream of `run_fgbg_detector` already works in
full-resolution coordinates.** Association gates, `jump_distance`, predictions,
the recorder, edge analysis, TRAIT — none of them ever see a low-res
coordinate. This is preserved exactly as-is; it is the reason the change stays
contained to `FGBG_Detector`.

It also means the brief's "other tracking parameters should be adjusted
accordingly (movement between 2 frames, jump distance etc.)" should **not** be
implemented. Scaling `jump_distance` would double-apply a correction the code
already makes and silently shrink every association gate by the downscale
factor. See §4 for the one genuine exception.

### 1.2 It does not scale the filter that actually sets the minimum insect size

`detect_foreground_blobs` ends with a 21×21 majority filter
([insect_tracker.py:355-360](../src/polytrack/insect_tracker.py#L355-L360)) — a
pixel survives only if 221 of the 441 pixels around it are foreground. That is
a far stronger size gate than `min_blob_area`, and it is expressed in
**processing-resolution** pixels, but `ksize` is hardcoded at 21 regardless of
the downscale factor.

Measured (synthetic solid mask, shipped defaults `dilate_kernel_size: 4`;
reported area = `minAreaRect` w×h rescaled to full res):

| insect blob | s=1 | s=2 (today) | s=2 (ksize scaled) | s=3 (scaled) | s=4 (scaled) |
|---|---|---|---|---|---|
| 8×8   | 0 | 0 | 0 | 0 | 0 |
| 10×10 | **81** | 0 | 0 | 0 | 0 |
| 12×12 | 162 | 0 | **36** | 0 | 0 |
| 14×14 | 242 | 0 | 128 | 0 | **16** |
| 24×24 | 841 | **0** | 648 | 405 | 288 |
| 40×40 | 2025 | 1352 | 1764 | 1296 | 1296 |

Two live findings:

- **`min_blob_area: 5` is a dead letter.** Nothing below roughly 10×10 px
  (area ~81) reaches the area gate at all, at any setting. Tuning advice
  derived from `min_blob_area` — including `validation/feedback.py`'s automatic
  proposals — is operating below the floor the pipeline actually enforces.
- **`downscale_factor: 2` today quadruples the minimum detectable insect**,
  from ~10×10 to ~40×40 full-res px. `path/to/your_config.yaml`
  ships `downscale_factor: 2`; if it has been used for real runs it has been
  dropping every insect smaller than ~40×40 px, with nothing in the output to
  indicate it.

This is the core of the case for replacement: the existing knob's headline
effect (4× fewer pixels) is documented, and its actual dominant effect (a 4×
larger minimum insect) is not.

### 1.3 It degenerates the dilation kernel silently

`downscaled_kernel_size = int(dilate_kernel_size / downscale_factor)`
([insect_tracker.py:283](../src/polytrack/insect_tracker.py#L283)):

| downscale | kernel | effect |
|---|---|---|
| 3 | `int(4/3)` = 1 | 1×1 — dilation becomes a no-op |
| 4 | `int(4/4)` = 1 | 1×1 — no-op |
| ≥5 | `int(4/5)` = 0 | empty kernel; OpenCV substitutes its default 3×3 |

No exception is raised. `int()` truncation and the missing floor both need
fixing before any factor above 2 can be trusted — which is precisely the range
automatic selection needs to be free to choose from.

### 1.4 Its range is far wider than is ever useful

FGBG stage cost, 1080p, this machine, synthetic noise (MOG2 + dilate ×2 +
majority filter + contours, with `ksize` scaled):

| s | ms/frame | saving vs s=1 |
|---|---|---|
| 1 | 14.4 | — |
| 2 | 4.3 | 10.1 ms |
| 3 | 2.7 | 11.7 ms |
| 4 | 2.1 | 12.3 ms |

**s=2 captures 82% of the achievable saving.** Beyond that, cost is dominated
by the full-resolution `cvtColor` and MOG2's own floor, while detection quality
keeps degrading (§1.2). The UI currently offers a `Stepper(1, 1, 32, 1)` — a
factor of 32 is indefensible and should not be reachable. Automatic selection
should be biased hard toward small factors, with a ceiling of 3.

**Concern to state up front:** the saving only materialises on frames where the
DL detector does *not* run. `run_tracker` invokes YOLO whenever FGBG reports
any missing track or any unassociated blob
([insect_tracker.py:792-797](../src/polytrack/insect_tracker.py#L792-L797)),
and a YOLO forward pass is 10–25 ms on GPU. A coarser stage that produces more
spurious blobs raises the DL invocation rate and the feature becomes a net
loss. **DL invocation rate is a primary acceptance metric, not FGBG
milliseconds** (§8).

---

## 2. Design

### 2.1 Rejected: global escalation back to full resolution

The brief leaves open whether a candidate detection should return processing to
full resolution. It should not, for a hard technical reason:

**MOG2 is stateful and bound to one resolution.** `cv2.BackgroundSubtractorMOG2`
holds a per-pixel Gaussian mixture. You cannot resize it, and a model that
stops being fed goes stale. Global escalation therefore forces one of:

- run two MOG2 models (full + low) — the full-res `apply()` is the dominant
  cost, so the saving is zero; or
- keep only the low-res model and build a full-res one on escalation — it
  arrives cold and needs `warmup_frames` before producing anything, exactly
  when an insect is on screen.

Neither is acceptable.

### 2.2 Accepted: three tiers, coordinates always full-res

```
Tier 0  every frame, low-res (s)   MOG2 + dilate + majority + contours
                                   -> coarse candidates, tuned for RECALL
                                        |
Tier 1  only for frames with        full-res ROI refinement around each
        candidates or live tracks   coarse box: absdiff vs the previous
                                   full-res grey, original ksize=21 gate
                                   -> exact centroid/area, restores PRECISION
                                        |
Tier 2  unchanged trigger           full-frame DL detection  -> final arbiter
```

Why this shape:

- **Tier 1 restores the size semantics Tier 0 loses.** Refinement re-runs the
  original full-resolution `ksize=21` majority gate inside each ROI, so a
  candidate that only survived because the low-res gate was coarser is dropped.
  That converts the "more spurious blobs → more DL calls" risk of §1.4 into a
  *filter*, and it makes the `min_blob_area`/`max_blob_area` gate
  scale-invariant — the areas fed to it come from a full-res measurement
  regardless of `s`.
- **Tier 1 is what makes a manual factor safe again.** It is not gated on
  automatic selection: set `downscale_factor: 2` by hand and you still get
  full-res areas and centroids. This is the second half of the replacement.
- **Cost is bounded by ROI area, not frame area.** The full-res grey frame is
  already computed every frame (`cvtColor` before the resize), so keeping the
  previous one as the differencing reference is free.
- **Nothing downstream changes.** Tier 1 emits the same 7-column array in the
  same full-res coordinate space `process_foreground_blobs` emits today.

Ghosting (prev-frame differencing yields a blob at t−1 *and* t) is handled by
keeping, per ROI, only the contour whose centroid is nearest the coarse
candidate. If that proves insufficient on real footage, the fallback is an EWMA
background via `cv2.accumulateWeighted` — but that is a full-frame op (~1.5 ms
at 1080p) and eats ~15% of the saving, so it should be a config choice, not the
default.

---

## 3. Choosing the factor: calibrate, don't derive

A closed-form factor from `sqrt(min_blob_area)` is tempting and wrong. The
interaction of dilate rounding, `ksize` rounding, and the majority threshold is
**non-monotonic in s** — in the §1.2 table, s=4 resolves a 14×14 insect (area
16) where s=3 resolves nothing at that size. A formula picks s=3 and loses more
than s=4 would.

Instead, run a **deterministic synthetic calibration** when the first frame
arrives. It needs no video, no I/O, and takes well under a millisecond:

```
for s in 1 .. downscale_max:
    derive (dilate_s, ksize_s) for this s          # §4
    push solid masks of a range of sizes through the Tier-0 stage at s
    -> smallest blob area this s can detect at all, and
       area_gain(s) = reported_area(s) / reported_area(1)
pick the largest s where
    detectable_area(s) <= min_blob_area * downscale_area_tolerance
  and frame_height / s >= downscale_min_height
```

Properties worth having:

- Deterministic and pure — a unit test can assert the chosen factor for a given
  `(resolution, min_blob_area, dilate_kernel_size)` triple.
- **Self-limiting, and behaviour-preserving for every config shipped today.**
  Because `min_blob_area: 5` sits below the s=1 floor of ~81 px² (§1.2),
  calibration selects s=1 for every shipped config — `"auto"` is a no-op until
  `min_blob_area` is re-tuned against the floor the pipeline really enforces.
  That is the right failure mode, and it must be logged, not hidden:
  `"downscale_factor: auto -> 1 (min_blob_area=5 is below the full-resolution
  detection floor of ~81 px²; raise it to enable downscaling)"`.
- The synthetic mask is an idealisation (real masks are ragged), so it
  establishes the *mechanism* and the *ordering*, not absolute truth. §8's
  real-footage sweep is what validates the chosen factor.

Log the full calibration table at INFO on the first frame, so any run's chosen
factor is reconstructable from its log.

---

## 4. What scales, what doesn't

Applies identically to an automatic and a manually-set factor.

| parameter | at factor s | why |
|---|---|---|
| `dilate_kernel_size` | `max(1, round(k/s))` | processing-res px; fixes §1.3 |
| majority `ksize` (21) | `max(3, round(21/s)) \| 1` (odd) | **the fix for §1.2**; processing-res px |
| `movement_threshold` | unchanged for MOG2; expose a low-res override for FrameDifference | MOG2's output is already `{0,127,255}`, so the threshold only discriminates shadows. FrameDifference produces a real grey delta that box-averaging dilutes. |
| `min_blob_area` / `max_blob_area` | unchanged when refinement is on; else divide by measured `area_gain(s)` | refinement measures area at full res, so the gate is scale-invariant |
| `jump_distance`, `missing_jump_scale`, gate multipliers | **unchanged** | blob coords are already rescaled to full res (§1.1) |
| `new_track_distance_thresh`, `clean_distance_thresh` | **unchanged** | same reason |
| FGBG association gate | `+ s/2` px when refinement is **off** | the one genuine exception: centroid quantisation is ±s/2 full-res px. Unnecessary when refinement is on. |
| `stationary_verified_max_displacement` (6.0) | leave, but warn if `s/2 > 0.25 × value` | ±2 px of jitter at s=4 is a meaningful fraction of a 6 px threshold; refinement removes the problem |
| `max_fgbg_candidates`, wind grid, activity EMA | unchanged | count- and fraction-domain, scale-free |
| `edge_pixels`, `insect_boundary_extension` | unchanged | full-res domain |

Interpolation: `cv2.resize` currently defaults to `INTER_LINEAR`, which is
nominally wrong for decimation. Measured contrast retention on small faint
targets is within 1–2 grey levels of `INTER_AREA`, so this is a correctness
tidy-up, not a recall win — make the change, but expect nothing from it.

---

## 5. Config surface

One repurposed key and five new ones, all under
`insect_tracking.detector_properties.fgbg_detection`:

```yaml
downscale_factor: 1            # int >= 1, or "auto"   (tuning)   [repurposed]
downscale_max: 3               # ceiling when auto                (expert)
downscale_min_height: 360      # never process below this         (expert)
downscale_area_tolerance: 1.0  # x min_blob_area a factor must resolve (expert)
refine_candidates_full_res: True  # Tier 1; applies at any s > 1  (tuning)
refine_roi_padding: 16         # px of full-res padding per ROI   (expert)
```

`downscale_factor` keeps its name, its type for existing values, and its
default of `1`. Every shipped and site config keeps validating unchanged.
`"auto"` matches the `device: "auto"` / `architecture: "auto"` idiom already in
this codebase.

Considered and rejected:

- **Renaming to `processing_resolution`** — breaks every existing config, and
  the schema has no alias/deprecation machinery. Extending the domain of an
  existing key is what `device` and `architecture` already do.
- **A separate `adaptive_resolution: bool` switch** — the original shape of
  this plan. It creates a second knob that can contradict the first
  (`adaptive_resolution: True` with `downscale_factor: 4`) and leaves two code
  paths to maintain. Rejected on the strength of the brief.
- **Sentinel `downscale_factor: 0` meaning auto** — needs zero schema
  machinery, but `Stepper` has no `display_fn` (only `Slider` does,
  [uikit.py:445](../src/polytrack/uikit.py#L445)), so the Setup screen would
  show a bare `0` with no way to render it as "Auto". Cheaper, materially
  worse; noted as the fallback if the union type in §6 proves invasive.

### 5.1 Union-typed field: the machinery it needs

`Field.type` is a single type and `_check_field` does `isinstance(value, f.type)`
([loader.py:74-110](../src/polytrack/config/loader.py#L74-L110)). `isinstance`
already accepts a tuple of types, so the change is small but touches four
places, each of which currently assumes a single type:

| site | change |
|---|---|
| [loader.py](../src/polytrack/config/loader.py) `_check_field` | `f.type in (int, float)` guards (range check, bool exclusion) and `f.type is str/list` need a helper that answers for a union. Rule: numeric value → apply `value_range`, skip `choices`; string value → apply `choices` (`("auto",)`). |
| [schema.py](../src/polytrack/config/schema.py) `Field` | docstring for `type` admits a tuple |
| [generate.py](../src/polytrack/config/generate.py) `emit_docs` | `f.type.__name__` → a `_type_name(f)` helper rendering `int or "auto"` |
| [test_config_schema.py:214](../tests/test_config_schema.py#L214) | `test_unknown_keys_accepts_every_declared_field`'s `f.type in (...)` default synthesis |

Add a loader unit test per arm: `downscale_factor: 2` clean, `"auto"` clean,
`"half"` rejected, `0` rejected, `True` rejected.

### 5.2 UI

`downscale_factor` currently binds `Stepper(1, 1, 32, 1)` at
[polytrack_ui.py:1258-1259](../src/polytrack/polytrack_ui.py#L1258-L1259). It
needs a new binding kind — `num_or_auto`: a "Choose automatically" toggle beside
the Stepper, writing the string `"auto"` when on and the integer when off.
Three switch statements take the new kind (`_bind` at
[:612](../src/polytrack/polytrack_ui.py#L612), load at
[:1509](../src/polytrack/polytrack_ui.py#L1509), save at
[:1539](../src/polytrack/polytrack_ui.py#L1539)). Drop the Stepper maximum from
32 to `downscale_max`'s own ceiling per §1.4.

New group `"Motion detection resolution"` under `SEC_MODELS`, with
`GROUP_DEPS` requiring `fgbg_detection` in `detectors`. `downscale_max`,
`downscale_min_height` and `downscale_area_tolerance` get
`Dep(("...", "downscale_factor"), "eq", "auto")` so they appear only when
automatic selection is on. `refine_roi_padding` depends on
`refine_candidates_full_res`. `refine_candidates_full_res` itself is not gated
— it is harmless at s=1 and must stay visible for manual factors.

---

## 6. Implementation phases

**Phase 0 — one correct scaled stage (ship first, independently valuable).**
`max(1, round(k/s))` for the dilation kernel, scale the majority `ksize` with
`s`, `INTER_AREA` for decimation. Unit tests asserting the effective minimum
detectable blob size stays within tolerance of the s=1 value across s=1..4.
This is the foundation both the manual and automatic paths sit on, and on its
own it makes today's `downscale_factor` mean what it claims.

*Deliberate behaviour change:* any run with `downscale_factor > 1` starts
detecting materially smaller insects. `your_config.yaml` (s=2)
should be re-run and its track count compared before and after — expect *more*
tracks, and treat a large jump as confirmation of §1.2 rather than a
regression. This is the improvement, not a side effect, and it belongs in the
release notes.

**Phase 1 — new module `src/polytrack/fgbg_resolution.py`.** Pure functions, no
OpenCV state, no config object:
`derive_stage_params(s, dilate_kernel_size) -> (dilate_s, ksize_s)`;
`probe_detection_floor(s, params) -> (min_detectable_area, area_gain)`;
`select_downscale(resolution, min_blob_area, dilate_kernel_size, max_downscale,
min_height, area_tolerance) -> (s, calibration_table)`.
Keeping this out of `insect_tracker.py` matters — that file is already 1483
lines. Fully unit-testable with no video.

**Phase 2 — wire into `FGBG_Detector`.** Resolve `"auto"` lazily on the first
`preprocess_frame` call from `frame.shape`, not in `__init__`. This avoids
changing `InsectTracker.__init__`'s signature (`main.py` does compute
`video_resolution` first, at [main.py:434](../src/polytrack/main.py#L434), but
a lazy resolve also works for tests and for `tools/fgbg_keyimage.py`). MOG2
adapts to whatever size it is first fed, so construction order is unaffected.
Log the calibration table at INFO.

**Phase 3 — Tier 1 ROI refinement.** Stash the full-res grey in
`preprocess_frame` (already computed). Add `_refine_candidates(coarse,
gray_full, prev_gray_full)`: crop, absdiff, threshold, dilate at full-res `k`,
majority filter at full-res `ksize=21`, contours, keep the contour nearest the
coarse centroid, emit full-res centroid/area/box. Drop candidates with no
surviving contour. Respect `skip_frames` and compressed video by stashing the
previous *processed* frame.

**Phase 4 — config, schema, loader, UI, docs.** Per §5, §5.1 and §5.2.
Regenerate `config/default.yaml` and `docs/configuration.md`
(`test_docs_configuration_md_is_up_to_date_with_schema` enforces the latter).

**Phase 5 — mirror into `tools/fgbg_keyimage.py`.** That tool duplicates the
FGBG stage ([fgbg_keyimage.py:95-140](../tools/fgbg_keyimage.py#L95-L140)) and
is the tuning workflow's ground truth. If it is not updated in lockstep it
stops representing the pipeline. Add a `--sweep-downscale` mode rendering the
same key frames at s=1..4 side by side — the artefact that makes a chosen
factor reviewable by eye, and the fastest way to sanity-check §3's calibration
against real footage.

---

## 7. Files touched

| file | change |
|---|---|
| `src/polytrack/fgbg_resolution.py` | **new** — calibration + parameter derivation |
| `src/polytrack/insect_tracker.py` | `FGBG_Detector`: kernel fixes, lazy `"auto"` resolve, Tier-1 refinement |
| `src/polytrack/config/schema.py` | repurpose `downscale_factor`, 5 new `Field`s, new group, deps |
| `src/polytrack/config/loader.py` | union-typed field support (§5.1) |
| `src/polytrack/config/generate.py` | `_type_name` for union types |
| `config/default.yaml`, `docs/configuration.md` | regenerated |
| `src/polytrack/polytrack_ui.py` | `num_or_auto` binding kind, new group, Stepper ceiling |
| `tools/fgbg_keyimage.py` | mirror the stage + `--sweep-downscale` |
| `tests/test_fgbg_resolution.py` | **new** — calibration determinism, kernel derivation, size-floor parity |
| `tests/test_config_schema.py` | union-type default synthesis + per-arm loader tests |

No changes to `main.py`, `insect_recorder.py`, `tracking_methods.py` or
`track_stitching.py`. That is the point of §1.1.

---

## 8. Validation

Run one real video from a site config four ways — today's code at s=1, today's
code at s=2, `downscale_factor: 2` on the new stage, and `downscale_factor:
auto` — and compare:

| metric | acceptance |
|---|---|
| **DL invocation rate** (frames where `run_dl_detector` fires) | must not rise vs s=1. This is the metric that decides whether the feature pays for itself. |
| saved track count, verified track count | within a few % of s=1. The old-s=2 column exists to quantify §1.2's loss, and should be visibly worse than all three others. |
| per-track centroid RMS vs the s=1 run (matched by id/frame) | < 1 px with refinement on |
| smallest verified track's blob area | not above the s=1 run's |
| wall-clock FPS | the actual deliverable |
| TRAIT scores on matched tracks | should not shift; trajectory-shape features are jitter-sensitive, and this is the check that refinement is doing its job |

`tools/analyze_run.py` and `tools/evaluate_annotations.py` already produce most
of this; DL invocation rate needs a counter added to `run_tracker`.

Validate on site A 2026 footage specifically — wind is present in ~11% of frames
there and drives 25× the blob count, the worst case for the "coarser stage →
more blobs → more DL calls" failure mode.

**Follow-up, not part of this change:** once the above holds, consider flipping
the shipped default from `1` to `"auto"`. It is behaviour-preserving for every
config shipped today (§3), but not in general, so it needs its own decision
after real numbers exist.

---

## 9. Risks

1. **Net-negative on busy scenes.** If DL already runs most frames, the ceiling
   is ~10 ms/frame against a 10–25 ms YOLO pass. Measure after phase 0 before
   investing in phases 3+.
2. **`min_blob_area` is currently meaningless (§1.2)**, so calibration selects
   s=1 for every shipped config until that value is re-tuned against the real
   ~81 px² floor. `"auto"` will look like it does nothing. Phase 0 plus the
   explicit log line of §3 is the answer; do not paper over it by loosening
   `downscale_area_tolerance`.
3. **Phase 0 changes existing behaviour** for anyone running
   `downscale_factor > 1` — intended, but it must be announced.
4. **Union-typed config field** touches the loader's validation core (§5.1).
   Contained, but it is shared machinery: the per-arm tests are not optional.
5. **Ghosting** in prev-frame ROI differencing; mitigated by nearest-contour
   selection, with an EWMA background as the documented fallback.
6. **`tools/fgbg_keyimage.py` drift** if phase 5 is skipped.
