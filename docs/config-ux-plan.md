# Config UX plan — tiering, plain-language help, and feature switches

Status: **implemented** (all 7 phases). Scope is the Setup screen (`src/polytrack/polytrack_ui.py`) and
its single source of truth (`src/polytrack/config/schema.py`). No behavioural
change to the tracker is proposed here — only what the UI shows, when it shows
it, and how it explains it.

## 1. Where things stand

`SCHEMA` declares **142 fields** across 5 rail sections and 24 groups. The only
progressive-disclosure mechanism is a single boolean `Field.advanced` flag driving
one global "Show advanced fields" toggle in the rail footer
(`SetupScreen._on_advanced_toggled`). With the toggle off, **96 of 142 fields are
visible at once**.

Three concrete problems fall out of that:

**P1 — "basic" is not basic.** The 96 always-visible fields include
`gate_missing_growth_cap_frames`, `candidate_thin_growth`, `activity_ema_alpha`,
`w_heading` and `assignment_method`. These are algorithm internals whose tuned
defaults should almost never be touched by a field ecologist, yet they sit in the
default view with the same visual weight as "Source folder".

**P2 — the help text is written for the author, not the user.** Descriptions
assume DL, FGBG, IoU, NMS, MOG2, EMA, gate, tracklet, Hungarian, EKF, covariance
and px/frame are all known terms. Roughly a third of fields are unreadable without
prior knowledge of the codebase. Descriptions are also *duplicated*: `_add()` calls
in `polytrack_ui.py` carry their own hand-written `desc` string, independent of the
same field's `Field.help` in `schema.py`, so the two have already drifted (e.g.
`iou_threshold`, `activity_scale_cap`, `wind_min_cell_fraction`).

**P3 — no field is ever conditional on another.** Every dependent control is shown
and editable regardless of its parent switch. All 26 Flower Tracking fields render
when `track: false`. All 5 wind-mode parameters render when wind mode is off. The
three Kalman parameters render under ConstantVelocity with only a grey note saying
they do nothing. All 10 stitching parameters render when stitching is disabled.
`Compression info CSV` renders when the input is not compressed. `RF-DETR variant`
and `Optimize for inference` render on a YOLO model; `NMS IoU threshold` renders on
an RF-DETR one, where the backend ignores it.

Two adjacent findings from the same audit:

- **`insect_tracking.compressed_video_time_jump` is dead.** Only
  `insect_tracking.edge_analysis.compressed_video_time_jump` is read
  (`insect_recorder.py:543`). The top-level key is in `SCHEMA`, in `default.yaml`,
  in all 7 site configs and in the Setup screen, and nothing consumes it. It should
  be removed rather than tiered or re-described.
- **You cannot turn off FGBG or DL detection from the UI.** `insect_tracking.detectors`
  is list-membership over `dl_detection` / `fgbg_detection` / `secondary_verification`
  (`insect_tracker.py:708-713`), but the Setup screen exposes only the
  `secondary_verification` member. Foreground segmentation is the single largest
  source of spurious tracks in windy footage, and the switch that disables it is
  reachable only by hand-editing YAML.

---

## 2. Part 1 — Basic vs advanced

### 2.1 Proposal: three tiers, not two

Replace `Field.advanced: bool` with `Field.tier: str` in `("essential", "tuning", "expert")`.

| Tier | Count | Shown | Meaning |
|---|---:|---|---|
| **Essential** | 12 | Always | A run cannot produce correct results until this is set. Nothing here has a usable default. |
| **Tuning** | 51 | Behind a per-section **"Tuning options"** disclosure, open by default | Has a sane default, but is what you legitimately change after looking at your first run's output. |
| **Expert** | 79 | Behind the existing global **"Show advanced fields"** toggle, off by default | Algorithm internals. Tuned defaults; changing one without ground truth usually makes things worse. |

The default view therefore drops from 96 fields to 63, and the *first* view a new
user meets — Essential only, if we collapse Tuning on a fresh template — is 12.

`advanced` stays as a derived property (`tier == "expert"`) for one release so
`_is_advanced_path()` and `tests/test_config_schema.py` keep working unchanged.

### 2.2 The 12 essential fields

These are exactly the fields that either have a `REPLACE_WITH_…` placeholder default
or select what is being tracked:

| Field | Why essential |
|---|---|
| `directories.source` | Placeholder default; run fails without it |
| `directories.output` | Placeholder default |
| `source.device` | Wrong value = 20x slower or an OOM crash |
| `output.save` | Decides whether the main visual output exists at all |
| `insect_tracking.labels` | Names the species being counted |
| `insect_tracking.classes` | Must match the model's own class ids or nothing is detected |
| `…dl_detection.model` | Placeholder default |
| `…dl_detection.detection_confidence` | Per-model; the single biggest lever on recall |
| `flower_tracking.track` | Master switch for half the pipeline |
| `flower_tracking.labels` | (shown only when `track` is on) |
| `flower_tracking.classes` | (shown only when `track` is on) |
| `flower_tracking.detector_properties.model` | Placeholder default; (shown only when `track` is on) |

### 2.3 Reclassifications from today's flag

**Currently basic → proposed Expert (38 fields).** The largest blocks are whole
groups that are internal by nature:

- *Adaptive association gate* (5): `missing_jump_scale`, `gate_speed_multiplier`,
  `gate_missing_growth_px`, `gate_missing_growth_cap_frames`, `gate_max_multiplier`
- *Wind robustness (adaptive)* (5): `activity_ema_alpha`, `activity_gain`,
  `activity_scale_cap`, `candidate_thin_growth`, `candidate_thin_max_steps`
- *Stitching adaptive gate + ranking* (6): the four `gate_*`, `heading_max_deg`, `w_heading`
- *Flower position smoothing* (3): `flower_smoothing_half_life_seconds`,
  `match_distance`, `match_radius_scale`
- *New-track persistence internals* (4): `new_track_activity_hit_growth`,
  `new_track_pending_expiry_frames`, `new_track_pending_match_distance`,
  `new_track_distance_thresh`
- *Wind mode internals* (3): `wind_excess_blob_margin`, `wind_dispersion_grid`,
  `wind_fallback_gate_scale`
- *Backend plumbing* (7): `output.codec`, `output.log_level`, `prediction_method`,
  `assignment_method`, `fgbg_detection.model`, `dilate_kernel_size`, `warmup_frames`
- *Model-specific escape hatches* (5): the three `rfdetr_variant`,
  `dl_detection.optimize_for_inference`, `secondary_verification.architecture`

**Currently advanced → proposed Tuning (5 fields).** These are user-facing decisions
that are currently hidden behind a toggle a new user will never find:

| Field | Why it should be visible |
|---|---|
| `spatial_filtering.use_exclude_zone` + `exclude_zone_coord` | "Ignore that rustling hedge in the corner" is a first-hour need, and the *include* zone is already basic. The asymmetry is arbitrary. |
| `fgbg_detection.clean_detections` | A one-click reduction in static-noise tracks. |
| `insect_tracking.allow_fgbg_new_tracks` | "Only start a track when the AI has actually seen an insect" is the highest-leverage precision switch in the whole config. |
| `source.compression_info` | Mandatory, not optional, whenever `compressed_video` is on — hiding it makes that combination unconfigurable in the default view. |

### 2.4 Regrouping

The rail is organised by *subsystem* (`Detection Models`, `Stitching`), which asks
the user to know the architecture before they can find a setting. Groups within each
section should be reordered so that essential → tuning → expert runs top to bottom,
and three groups should be retitled to say what they are *for*:

| Current group | Proposed |
|---|---|
| `Track verification` | `Which tracks get saved` |
| `Adaptive association gate` | `Following an insect through a gap (advanced)` |
| `New-track persistence` | `Starting a new track` |
| `Wind robustness (adaptive)` | `Windy-footage handling — automatic` |
| `Wind mode (YOLO-first, confident FGBG fallback)` | `Windy-footage handling — strict mode` |
| `Foreground segmentation` | `Motion detection (finds anything that moves)` |

The `(advanced)` suffixes hand-written into `Kalman filter (advanced)`,
`Edge / compressed video (advanced)` and `Spatial filtering — exclude zone (advanced)`
become redundant once the tier flag hides the whole group, and should be dropped.

### 2.5 Implementation

1. `schema.py`: add `tier: str = "tuning"` to `Field`; set it on all 142 entries;
   keep `advanced` as `@property: return self.tier == "expert"`.
2. `polytrack_ui.py`: generalise `_ADVANCED_PATHS` / `_is_advanced_path()` into
   `_TIER_PATHS` / `_tier_of_path()`, and `_collect_advanced_rows()` into
   `_collect_rows_by_tier()` returning `{tier: [row]}` — the existing parent-walk
   logic is tier-agnostic and needs no other change.
3. Add a per-section `Tuning options` disclosure header; the global toggle keeps
   driving expert rows only.
4. `tests/test_config_schema.py`: assert every field has a valid tier, and assert
   every `REPLACE_WITH_…` default is tier `essential`.
5. `generate.py` / `docs/configuration.md`: emit the tier as a column so the docs
   and the UI agree.

---

## 3. Part 2 — Descriptions a non-specialist can read

### 3.1 Fix the duplication first

Delete the hand-written `desc` argument from every `_add()` / `form_row()` call and
read `Field.help` from `SCHEMA` by path. One string per field, one place to edit,
and `docs/configuration.md` stays in sync for free. This is a prerequisite: rewriting
142 descriptions in two places guarantees they drift again.

### 3.2 The house style

Every `help` string becomes at most three sentences, in this order:

1. **What it does**, in words a field ecologist knows — no acronym unless it is
   expanded on first use in that group.
2. **What moving it does** — `Higher = … . Lower = … .` for any numeric field.
3. **When to touch it** — the observable symptom that should send you here.

Plus a hard glossary. These terms are replaced everywhere in user-facing text; the
originals stay in code and code comments.

| Codebase term | User-facing wording |
|---|---|
| DL / DL detection | the AI detector |
| FGBG / foreground segmentation | motion detection |
| blob | patch of movement |
| YOLO / RF-DETR / Ultralytics | the AI detector (name it only in the Architecture field) |
| IoU | box overlap |
| NMS | duplicate-box removal |
| MOG2 | adaptive background model |
| gate / association gate | search area |
| tracklet | track fragment |
| Hungarian method | best-overall matching |
| EKF | Kalman filter, curved-motion variant |
| covariance | uncertainty |
| EMA / `activity_ema_alpha` | how fast the "normal" baseline updates |
| px/frame | pixels of movement per frame |
| hits | separate sightings |

### 3.3 The worst offenders, rewritten

Full rewrites for all 142 fields belong in the schema patch; this section shows the
pattern on the fields that are currently least readable.

**`verified_confidence_ratio_threshold`** — currently: *"Fraction of a track's
dl+fgbg evidence that must be DL (confidence >= detection_confidence_floor) for it to
count as verified, once it has at least one hit at the full detection_confidence gate."*

> **How sure we must be that a track is a real insect.** Each track is a mix of
> sightings by the AI detector and sightings by motion detection alone; this is the
> share that must come from the AI detector before the track is labelled *verified*
> in your results. Higher = fewer, cleaner tracks. Lower = more tracks, more of them
> wind or debris. Raise it if your output is full of false insects; lower it if real
> visits are being marked unverified.

**`missing_jump_scale`** — currently: *"Multiplier for relaxed association on missing tracks."*

> **How far to widen the search when an insect disappears for a frame.** When a
> track goes missing, Polytrack looks again over a larger area before giving up.
> Higher = better at following insects through brief occlusions, more likely to jump
> onto the wrong target. 1.5 means "look 50% further than normal".

**`activity_ema_alpha`** — currently: *"How quickly the 'normal' scene-activity baseline adapts (lower = slower-moving baseline)."*

> **How fast Polytrack re-learns what a calm scene looks like.** It keeps a running
> sense of normal background movement so it can spot a gust. Higher = adapts within
> seconds, and a long steady breeze becomes the new "calm". Lower = remembers the
> calm baseline for minutes. The default suits footage with intermittent gusts.

**`gate_speed_multiplier`** — currently: *"Gate growth per px/frame of a track's last-known speed."*

> **Extra search area given to fast-moving insects.** A bee travelling 10 pixels per
> frame gets a search area 20 pixels wider than a stationary one at the default of 2.
> Higher = keeps up with fast fliers, more risk of ID swaps in a crowd.

**`heading_max_deg`** — currently: *"Hard reject beyond this angle (degrees) between a tracklet's exit heading and the candidate link."*

> **How sharp a turn an insect is allowed to make across a gap.** When joining two
> track fragments, the second must not sit more than this many degrees off the
> direction the first was travelling. 150° allows almost any turn including a
> near-reversal; 90° allows only forward-ish continuations.

**`black_pixel_threshold`** — currently: *"Fraction of black pixels in a crop above which it's rejected."*

> **Discards crops that are mostly empty black.** When an insect is at the very edge
> of the frame its cutout is padded with black; above this fraction the second
> detector refuses to judge it. 0.5 = reject anything more than half black.

**`insect_boundary_extension`** — currently: *"Scale factor to extend the boundary around detected insects."*

> **How much space to leave around an insect when cutting out its image.** 2.5 means
> the saved snapshot is 2.5x the detected box, so wings and legs are not clipped.

**`iou_threshold` (insect tracking)** — currently: *"IoU threshold for validating insect detections."*

> **How much two detection boxes must overlap to count as the same insect.** 0 turns
> this check off entirely, which is the default and what most setups want.

**`new_track_min_hits_fgbg`** — currently: *"Hits required for an FGBG-only candidate."*

> **How many times something must be seen moving before it becomes a track — when
> the AI detector never confirmed it.** Higher = far fewer wind and debris tracks,
> but very brief real visits get missed. Raise this first if windy footage is
> producing junk.

**`kalman_process_noise`** — currently: *"How much the Kalman/EKF filter trusts its own motion model."*

> **How much the motion predictor trusts its own guess versus the camera.** Low = it
> assumes insects fly smoothly and smooths out jitter. High = it follows every
> detection closely, including noisy ones. Only used when Motion prediction is set
> to Kalman or EKF.

**`w_heading`** — currently: *"Soft per-degree cost weight - the main plausibility ranking signal."*

> **How strongly a direction change counts against joining two track fragments.**
> This is the main signal used to pick between competing joins. Higher = strongly
> prefers joins that continue in a straight line.

**`assignment_method`** — currently: *"Algorithm for assigning detections to tracks."*

> **How detections are matched to existing insects each frame.** *Best-overall*
> (Hungarian) finds the combination with the lowest total error across all insects
> at once; *Nearest-first* (ABP) matches each insect to its closest detection in
> turn. Best-overall is more accurate when insects pass close to each other.

**`detection_interval`** — currently: *"Frames between re-evaluating insect positions."*

> **How often the AI detector runs a full sweep for new insects.** Between sweeps,
> known insects are followed by motion detection, which is far cheaper. Lower =
> catches arrivals sooner, slower to process. 300 at 30fps is one sweep every
> 10 seconds.

**`stationary_verified_max_displacement`** — currently: *"If dl_confirmed_ratio is 1.0 but displacement is below this, save as unverified."*

> **Rejects "insects" that never moved.** A track the AI detector was completely
> confident about, but which travelled less than this many pixels from start to
> finish, is almost always a leaf or a mark on the lens — it is saved but not marked
> verified.

**`wind_fallback_gate_scale`** — currently: *"FGBG may rescue a YOLO-missed track only within this x the normal FGBG jump gate of its predicted position."*

> **In strict wind mode, how close a moving patch must be to where an insect was
> expected before it is trusted.** Higher = more insects kept through gusts, more
> risk of following blowing foliage. Lower = safer, loses more tracks.

### 3.4 Group-level notes

Four groups already carry an explanatory `_label(...)` note above the fields
(Track verification, Wind robustness, Wind mode, Position smoothing, Visit detection).
That pattern works and should be extended, sourced from a new `GROUP_NOTES` dict in
`schema.py` rather than inline in the UI, to every group whose purpose is not obvious
from its title: Adaptive association gate, New-track persistence, Foreground
segmentation, Secondary verification, Spatial filtering, Stitching adaptive gate.

### 3.5 Two mechanical fixes worth doing at the same time

- **Show units and worked examples.** `detection_interval: 300` means nothing until
  it says "≈10 s at 30 fps". The Setup screen already knows the source video's fps
  path; frames-based fields should render a live seconds hint.
- **Widen tooltips into a help popover.** Three-sentence descriptions will not fit
  the current `form_row` subtitle. Truncate to the first sentence inline and put the
  full text behind a `?` affordance.

---

## 4. Part 3 — Enabling and disabling features

### 4.1 What switches exist today

Polytrack has 20 real on/off capability switches. They fall into three classes:

**Master switches — turn a whole subsystem on or off**

| Switch | Controls | Dependent fields |
|---|---|---:|
| `flower_tracking.track` | Flower detection, visit logging, shading | 25 |
| `insect_tracking.detectors` ∋ `dl_detection` | The AI detector | 15 |
| `insect_tracking.detectors` ∋ `fgbg_detection` | Motion detection | 25 |
| `insect_tracking.detectors` ∋ `secondary_verification` | Second-opinion model | 8 |
| `stitching.enabled` | Post-run track-fragment joining | 10 |
| `fgbg_detection.wind_yolo_only` | Strict wind mode | 5 |
| `insect_tracking.trait.enabled` | TRAIT trajectory scoring | 2 |
| `source.compressed_video` | EcoMotionZip input handling | 3 |

**Feature switches — a self-contained behaviour**

`spatial_filtering.use_include_zone`, `use_exclude_zone`, `fgbg_detection.clean_detections`,
`fgbg_detection.detect_shadows`, `source.skip_frames`, `edge_analysis.continious_analysis`,
`insect_tracking.allow_fgbg_new_tracks`, `dl_rescue_require_species_match`,
`stitching.species_strict`

**Output switches — what gets written**

`output.save`, `output.show`, `output.save_insect_snapshots`, `record_yolo_bbox`,
`fgbg_detection.show`, `flower_tracking.mark_insects_on_flower`, `show_border_extension`,
`output.compressed_time_as_filename`

**Performance switches**

`use_fp16` (x2), `optimize_for_inference` (x2), `downscale_factor`, plus the UI-only
run options `--num-workers` / `--gpu-ids`.

### 4.2 Gap 1 — two master switches are not in the UI at all

`dl_detection` and `fgbg_detection` membership in `insect_tracking.detectors` is
reachable only by editing YAML. Add two toggles at the top of the Detection Models
section, using the same `detector_toggle` binding kind that already exists for
`secondary_verification` (`polytrack_ui.py:1197,1257`) — generalise its hardcoded
`"secondary_verification"` string into `opts["value"]`, which `SCHEMA` already
declares as `widget_opts={"value": "secondary_verification"}` and the UI currently
ignores.

Guard: `main.py:597` already errors on an empty `detectors` list. The UI should
refuse to let the user clear the last one rather than let them save a config that
fails validation.

This is the highest-value single change in this plan. Per the site A 2026 audit,
motion detection fires on 11% of frames and produces 25x the blobs in wind; being
able to switch it off from the Setup screen turns a YAML edit into a checkbox.

### 4.3 Gap 2 — no dependent field is ever gated

Add a declarative `Field.depends_on` — a list of `(dotted_path, predicate)` pairs —
and one `_apply_dependencies()` pass in the UI that runs on load and on every bound
control's change signal. Rows whose dependencies are unmet are hidden (for a whole
subsystem) or disabled with an inline reason (for a single field).

**Hide when the parent is off:**

| Parent condition | Hide |
|---|---|
| `flower_tracking.track` is off | The entire Flower Tracking section; grey the rail item |
| `flower_tracking.position_source == "detection"` | `annotation_directory` |
| `flower_tracking.position_source == "annotation"` | All 11 flower `detector_properties.*` + `detection_interval` |
| `detectors` ∌ `fgbg_detection` | Foreground segmentation, Wind robustness, Wind mode groups; `jump_distance[1]`; `new_track_min_hits_fgbg`; `allow_fgbg_new_tracks`; `min_blob_area`; `max_blob_area` |
| `detectors` ∌ `dl_detection` | Primary detector group; `new_track_min_hits_dl`; `dl_rescue_require_species_match`; `verified_confidence_ratio_threshold` |
| `detectors` ∌ `secondary_verification` | The 8 remaining Secondary verification fields |
| `wind_yolo_only` is off | The 5 wind-mode parameters |
| `clean_detections` is off | `clean_distance_thresh`, `clean_area_ratio_thresh` |
| `trait.enabled` is off | `trait.threshold`, `trait.model_path` |
| `stitching.enabled` is off | The other 10 stitching fields |
| `use_include_zone` / `use_exclude_zone` off | The matching 4-coordinate grid |
| `source.compressed_video` is off | `compression_info`, `compressed_time_as_filename`, `edge_analysis.compressed_video_time_jump` |
| `prediction_method == "ConstantVelocity"` | The 3 Kalman fields (replacing today's grey note) |
| `output.save` and `output.show` both off | `resolution`, `codec`, and the whole flower Shading group |

**Disable with a reason, rather than hide** — cases where the value is legal but
silently ineffective, so hiding it would be more confusing than explaining it:

| Condition | Field | Inline reason |
|---|---|---|
| `source.device` is `cpu` or `mps` | `use_fp16` (x2) | "Needs a CUDA GPU — ignored on this device" (`detection_backends.py:288`) |
| Architecture resolves to `yolo` | `rfdetr_variant` (x3), `optimize_for_inference` (x2) | "RF-DETR only" |
| Architecture resolves to `rfdetr` | `iou_threshold` (NMS, x2) | "Ultralytics only — RF-DETR does its own set prediction" |
| `fgbg_detection.model == "FrameDifference"` | `detect_shadows` | "MOG2 only" (`insect_tracker.py:276`) |
| `movement_threshold < 127` | `detect_shadows` | "No effect below 127 — shadow pixels already pass as foreground" |

The last one already exists as prose in the help text; making it a live state is
strictly better.

### 4.4 Gap 3 — no presets

Twelve essential fields plus 51 tuning fields is still a lot of first-run decisions.
`config/sites/` already holds 7 hand-tuned real deployments. Add a **New from preset**
action beside the existing *New template* button that seeds from a curated subset of
those, so a new user starts from a working windy-orchard or calm-glasshouse config
and changes only paths and models. Cheap to build — it is `_new_template()` pointed
at a different source file.

### 4.5 Gap 4 — the switches lie about cost

Nothing in the UI tells the user what a switch costs, and the costs are not
uniform. `Track flowers` loads a second model but runs it rarely (its own
`detection_interval` defaults to 4000 frames against the insect detector's 300), so
it is cheap per frame and expensive in GPU memory. `Secondary verification` is the
opposite — a second model invoked per candidate detection. `Show preview` and
`Show FGBG debug window` need a display and will fail or hang on a headless cluster.
`Save output video` dominates disk. Add a one-line cost note to each master switch's
help, and make the two `show` toggles warn when the run is dispatched with
`--num-workers > 1`.

---

## 5. Suggested sequence

| Phase | Work | Why first |
|---|---|---|
| 1 | Delete `insect_tracking.compressed_video_time_jump` from schema, template, site configs and UI | Dead key; removing it before re-describing 142 fields saves describing a lie |
| 2 | Make the UI read `Field.help` from `SCHEMA`; delete the duplicate `desc` arguments | Prerequisite for §3 — otherwise every rewrite must be made twice |
| 3 | Add `Field.tier`; set all 142; three-tier disclosure in the Setup screen | Biggest visible win, no behavioural risk |
| 4 | Rewrite all 142 `help` strings to the §3.2 house style; add `GROUP_NOTES` | The actual readability work, now single-sourced |
| 5 | Expose `dl_detection` / `fgbg_detection` toggles; generalise `detector_toggle` to use `widget_opts["value"]` | Closes the one capability the UI cannot reach |
| 6 | Add `Field.depends_on` + `_apply_dependencies()`; wire the §4.3 tables | Removes the remaining noise from the default view |
| 7 | Presets, fps-aware unit hints, help popovers, cost notes | Polish |

Phases 1-3 are independent of 4-7 and could ship on their own.

---

## 6. What was actually built

All seven phases landed. The suite went 257 -> 283 tests, all passing, lint clean.
Where the implementation diverged from the plan above, it is noted here.

| Phase | Outcome |
|---|---|
| 1 | `insect_tracking.compressed_video_time_jump` removed from schema, UI, `default.yaml`, `example.yaml` and all 7 site configs |
| 2 | `schema.help_for()` + `COMPOSITE_HELP`; all 125 `_add()` call sites and 8 composite rows now render `Field.help`. The duplicate `desc` argument is gone |
| 3 | `Field.tier` (essential/tuning/expert) with `advanced` kept as a derived alias; per-section "Tuning options" disclosure plus the existing global expert toggle |
| 4 | All 141 `help` strings rewritten to the house style; 15 `GROUP_NOTES`; 10 groups retitled |
| 5 | `detector_toggle` generalised to `widget_opts["value"]`; AI-detector and motion-detection switches added; last-detector guard |
| 6 | `Dep` + `GROUP_DEPS`/`FIELD_DEPS`; live re-evaluation on edit; hide and grey-with-reason both wired |
| 7 | Preset picker, frames-to-seconds hints, first-sentence help with tooltip, cost notes, parallel-preview warning |

### Deviations from the plan

- **§4.3 said `Field.depends_on`.** Implemented instead as a `Dep` dataclass with
  two lookup tables in `schema.py` - `GROUP_DEPS` (keyed by the on-screen heading,
  as `GROUP_NOTES` is) and `FIELD_DEPS` (keyed by field path). Same single source of
  truth, but declaring "flower tracking is off" once beats repeating it on all 25
  flower fields. A dep never hides the row carrying its own switch, so a feature can
  always be switched back on.
- **§4.3 gap 3 said to ship curated presets.** The preset picker offers what actually
  exists on the machine (`config/example.yaml`, `config/presets/*`, `config/sites/*`).
  `config/sites/` is gitignored and machine-local, so shipping "a working windy-orchard
  config" would have meant inventing tuned numbers and presenting them as real. It
  discovers rather than fabricates.
- **§3.5 help popovers** are the first sentence inline plus a `?` marker and the full
  text on the row tooltip, rather than a custom popover widget.

### Three things the work turned up that the plan had not

1. **`jump_distance[1]` and `dl_detection.image_size[1]` had no widget at all.** Both
   are declared in the schema, documented, and present in every shipped config, but
   were unreachable from the Setup screen. The coverage ratchet had a loophole - it
   accepted a field as covered if its *sibling at index 0* was bound. Both now have
   widgets and the ratchet was tightened.
2. **"New template" seeded from an arbitrary site config** - `next(glob("*.yaml"))`,
   whichever sorted first - silently handing a new user another deployment's tuned
   thresholds and real paths. It now always seeds from `default.yaml`; starting from
   someone else's config is the deliberate "New from preset" action.
3. **A dependency ordering bug worth recording.** Deps state when a field *is*
   usable, so "no effect below 127" is `gte 127`, not `lt 127` - the inverted form
   greys the field in exactly the cases where it works. And hiding must outrank
   greying: `detect_shadows` fails both a grey rule and a hide rule, and
   short-circuiting on the first failure left it visible after motion detection was
   switched off.

### Effect on the default view

With `config/default.yaml` loaded, rows visible in the Setup screen:

| View | Rows |
|---|---:|
| Before this work | 96 |
| Essential only (tuning collapsed) | 9 |
| Default (tuning open, expert off) | 40 |
| Everything shown (expert on) | 82 |

The 96 -> 40 drop is tiering plus dependency gating together: `default.yaml` has
flower tracking, stitching and second-opinion verification all switched off, and
their 40-odd settings no longer render at all.
