# Polytrack-OptiPoll: complete refactor plan

**Prepared against** branch `v5.2`, commit `dd26cc5`, working tree clean.
**Scope** Whole repo — dead code, structure, config↔UI wiring, README.
**Baseline** 16,602 lines in `src/`, 3,623 in `tests/`, 1,892 in `tools/`.
232 tests passing, 3 failing (pre-existing, `tests/test_start_frame.py`).

---

## 0. Headline findings

Six things, in order of how much they cost you:

1. **`src/polytrack_app.py` (2,019 lines) is completely dead — and still being
   maintained.** Nothing imports it, nothing runs it, no test touches it. It is a
   superseded second GUI carrying its own palette system, its own `ToggleSwitch`, its own
   `_write_yaml_atomic` / `_normalise_yaml_save_path`, and its own six config views. It
   is 12% of `src/`. It has been edited in all three commits that ever touched it,
   including **+40 lines in HEAD** (`dd26cc5`) — so deleting it is not tidying, it is
   stopping ongoing effort spent on a file no one can run.

2. **46 of 133 config keys in the current reference config are unreachable from the UI,
   and the drift is accelerating.** `your_config.yaml` is the newest config in
   the repo — introduced whole in HEAD (`dd26cc5`), in the same commit as the four newest
   tuning features. Those four (`allow_fgbg_new_tracks`, `dl_rescue_require_species_match`,
   `missing_jump_scale_by_class`, `new_track_pending_max_age_frames`) landed in the code,
   in tests, and in that config — and in **neither** the template **nor** the UI.
   `config/config.yaml` gained exactly two lines in that commit, neither of them one of
   the four. There is no schema: the config surface is defined by three unsynchronised
   places (the template, the `getattr` defaults in the code, and the UI's hand-written
   `_add()` calls), and the newest features now reach only one of them. Full analysis in §3.

3. **`git` is tracking 105 `.pyc` files** out of 191 tracked files — including stale
   ones for modules that no longer exist (`EventLogger.cpython-310.pyc`,
   `FlowerRecorder0.cpython-310.pyc`), plus four `.DS_Store` files. 55% of the tracked
   file count is build artefacts.

4. **The README documents a version of this program that no longer exists.** It calls
   the project v3, tells the reader to edit `./config.json`, run `python PolyTrack.py`,
   and look in a folder called `polytrack/`. None of those exist. It also cites
   `environment_polytrack.yml`, which is not in the repo.

5. **There is no package.** `src/` is a bag of flat modules that reach each other by
   `sys.path` manipulation — `tests/conftest.py` does it, and three of the seven
   `tools/` scripts each repeat the same six-line `sys.path.insert` prelude. There is
   no `pyproject.toml`, no entry points, no lint config, no CI.

6. **The UI has already silently mis-tuned five of the six site configs.** When a loaded
   config omits an optional key, `SetupScreen` writes its *widget constructor default*
   in on save. `new_track_pending_match_distance` is bound to `Stepper(5, …)`
   (`polytrack_ui.py:541`), so every config that has been opened in the UI now carries
   `new_track_pending_match_distance: 5` — against an intended unset default of
   `jump_distance[0]`, which is 50 or 35 in those files. That is the exact failure the
   template's own comment warns about. Detail and evidence in §3.3.

---

## 1. Dead code and repo hygiene

### 1.1 Delete outright

| Path | Lines | Why |
|---|---:|---|
| `src/polytrack_app.py` | 2,019 | Superseded GUI, zero references (§0.1) |
| `run_yolov8.slurm` | 42 | Points at `/path/to/.../Polytrack/src/main.py` and `config_WH_2025.yaml` — neither the repo path nor the config exists. `run_tracking.slurm` supersedes it |
| `runs/run_batch.py` | 131 | Subprocess-per-video batch driver, superseded by `main.py --num-workers/--gpu-ids` |
| `**/__pycache__/` (105 files) | — | Tracked build artefacts |
| `**/.DS_Store` (4 files) | — | Tracked OS junk |
| `.pytest_cache/` | — | Should never have been in the tree |

### 1.2 Delete after confirming

Each of these is defined and never called anywhere in the repo. Confirm they aren't a
documented external API before removing:

- `Recorder.plot_insect_track` — `src/insect_recorder.py:1791`
- `InsectTracker.remove_duplicate_detections` — `src/insect_tracker.py:1438`
- `Config.save_to_yaml` — `src/main.py:92`
- `VideoOverlayWidget.set_show_video` / `.set_spotlight_radius` — `src/validation/video.py:246,252`
- `ProcessingScreen._open_annotator` + `_resolve_annotator_path` + `_prompt_for_annotator_path`
  + `_ANNOTATOR_SETTINGS_KEY` — `src/polytrack_ui.py:1627-1673`. This is a whole feature
  (launching an external Polytrack_Annotator app) whose button was removed; the handler
  and its `QSettings` key survived. Either re-attach a button or delete all four.

### 1.3 De-hardcode

`tools/stitch_eval.py:307` defaults `--data` to
`/path/to/Documents/GitHub/Motion-Classification/data`. Make it required, or read
`POLYTRACK_MOTION_CLASSIFICATION_DATA`.

### 1.4 Config files

`config/custom/` holds 8 site configs, all with absolute paths to two different machines
(`/path/to/...` and `/path/to/...`), several of them mixed
inside a single file — e.g. `your_config.yaml` points `source` at the
cluster and its secondary-verification `model` at a laptop. These are personal run
records, not shipped examples.

Move seven of them to `config/sites/` (gitignored) and ship exactly two committed
configs: `config/default.yaml` (the annotated template, regenerated from the schema in
phase 4) and `config/example.yaml` — which should be `your_config.yaml` with its
paths replaced by `REPLACE_WITH_...`, since it is the newest config and the only one
exercising multi-class detection, RF-DETR on both detectors, `class_id_offset`, and the
four HEAD-era tuning keys. Its comments were stripped by the UI that wrote it; phase 4
restores them from the schema.

### 1.5 Add

`pyproject.toml`, `.gitignore` additions (`__pycache__/`, `*.pyc`, `.DS_Store`,
`.pytest_cache/`, `runs/`, `config/sites/`), `ruff` config, and a `.github/workflows/ci.yml`
running `pytest` + `ruff check` on push.

---

## 2. Structure

### 2.1 The problem

Three of the four core classes use inheritance where they mean composition:

```
InsectTracker(DL_Detector, FGBG_Detector)      # "is-a" two detectors
Recorder(VideoWriter)                          # a CSV writer "is-a" video writer
FlowerTracker(DL_Flower_Detector, TrackingMethods)
```

`Recorder` is the worst of it: 1,917 lines carrying five separable responsibilities —
video annotation (`VideoWriter`), per-track CSV export, the pending-candidate/
persistence-gate state machine (`_stage_new_candidates` … `_graduate_pending_candidates`,
~230 lines), track verification scoring (`_dl_confirmed_ratio`, `_trait_score`,
`_append_verification_info`), and matplotlib trajectory plotting. The persistence gate in
particular is pure logic with no I/O and already has 394 lines of tests
(`test_new_track_persistence_gate.py`) reaching into it — it wants to be its own module.

`src/trait_features.py` (2,214 lines) is vendored TRAIT code. It is currently
indistinguishable from first-party code, so it gets linted, reviewed, and refactored
along with everything else, and there is no record of what upstream revision it came from.

### 2.2 Target layout

Src-layout package, installable, no `sys.path` hacks anywhere:

```
pyproject.toml                       # deps, entry points, ruff/pytest config
src/polytrack/
  __init__.py
  cli.py                             # argparse + worker pool (main.py's __main__ half)
  pipeline.py                        # TracknRecord (main.py's TracknRecord)
  video_io.py                        # get_video_properties, map_annotations_to_videos
  config/
    __init__.py
    schema.py                        # ← SINGLE SOURCE OF TRUTH (§3)
    loader.py                        # Config object, YAML load, validate_config
    defaults.yaml                    # generated from schema.py; test asserts in sync
  detection/
    backends.py                      # was detection_backends.py
    insect.py                        # DL_Detector, FGBG_Detector (composed, not inherited)
    flower.py                        # DL_Flower_Detector
    scene_activity.py                # activity EMA, wind-mode metrics, candidate thinning
  tracking/
    insect.py                        # InsectTracker (composes detectors)
    flower.py                        # FlowerTracker
    methods.py                       # was tracking_methods.py
    stitching.py                     # was track_stitching.py
  recording/
    insect.py                        # Recorder — CSV + track lifecycle only
    flower.py                        # was flower_recorder.py
    candidates.py                    # the new-track persistence gate, extracted
    verification.py                  # dl_confirmed_ratio, trait scoring, verification CSV
    overlay.py                       # was VideoWriter — annotated video output
    plots.py                         # trajectory plot
    events.py                        # was event_logger.py
  trait/
    classifier.py                    # was trait_classifier.py
    _vendor/
      README.md                      # upstream URL + pinned revision + local patches
      features.py                    # was trait_features.py, lint-excluded
  validation/                        # unchanged package, moved wholesale
  ui/
    __init__.py
    app.py                           # PolytrackApp + main() (was polytrack_ui.py)
    kit.py                           # was uikit.py
    forms.py                         # ← schema→widget renderer (§3)
    setup_screen.py
    processing_screen.py
    validation_screen.py             # was validation/screen.py
tools/                               # thin argparse wrappers, `import polytrack.…`
tests/
docs/
config/
```

Entry points in `pyproject.toml`:

```
polytrack      = polytrack.cli:main
polytrack-ui   = polytrack.ui.app:main
polytrack-stitch, polytrack-analyze, polytrack-evaluate, …
```

`run_tracking.slurm` then calls `polytrack --config ... --skip-existing` instead of
`python -u src/main.py`.

### 2.3 Sequencing

Do the moves as pure relocations first (git mv + import rewrite, no logic edits), run the
suite, commit. Only then split the god-classes, one class per commit, with the existing
tests as the contract. `test_insect_recorder_track_lifecycle.py` (497 lines) and
`test_new_track_persistence_gate.py` (394) are dense enough to make the `Recorder` split
safe; write characterisation tests for `VideoWriter`'s drawing before extracting
`overlay.py`, which has none.

---

## 3. Config ↔ UI wiring — the core of this refactor

### 3.1 The gap, measured

**Measure against `your_config.yaml`, not the template.** It is the newest config
in the repo, added whole in HEAD alongside the four newest tuning features, and it is the
only file that describes what the code currently does. `config/config.yaml` is a lagging
document, not the specification.

| Config | Leaf keys | Unwired | |
|---|---:|---:|---|
| `your_config.yaml` (**reference**, HEAD) | 133 | **46** | Only multi-class config (3 species); only user of `missing_jump_scale_by_class`, `allow_fgbg_new_tracks`, `dl_rescue_require_species_match`, `new_track_pending_max_age_frames` |
| `config/config.yaml` (template) | 122 | 42 | Missing all four of the above |

The 42 template keys below are unwired in every config. The reference config adds six
more on top — the four new features, plus `class_id_offset` on both the insect and flower
detectors — and omits `new_track_pending_speed_multiplier` and
`flower_tracking.detector_properties.optimize_for_inference`, both of which it never set
because neither is wired to the UI that wrote it.

<details><summary>All 42 unwired keys</summary>

```
source.compression_info
output.compressed_time_as_filename
insect_tracking.detectors                     (only secondary_verification is toggleable;
                                               dl_detection and fgbg_detection cannot be
                                               switched off from the UI at all)
insect_tracking.insect_boundary_extension
insect_tracking.iou_threshold
insect_tracking.max_occlusions_on_flower
insect_tracking.new_track_pending_speed_multiplier
insect_tracking.record_yolo_bbox
insect_tracking.trait.threshold               (trait.enabled IS wired — you can turn TRAIT
                                               on but not set its decision threshold)
insect_tracking.compressed_video_time_jump
insect_tracking.edge_analysis.{edge_pixels, max_edge_occlusions,
                               continious_analysis, compressed_video_time_jump}
insect_tracking.detector_properties.dl_detection.iou_threshold
insect_tracking.detector_properties.secondary_verification.{black_pixel_threshold, image_size}
insect_tracking.detector_properties.fgbg_detection.{downscale_factor, detect_shadows, show,
    clean_detections, clean_distance_thresh, clean_area_ratio_thresh, max_fgbg_candidates}
insect_tracking.spatial_filtering.{use_exclude_zone, exclude_zone_coord}
                                               (include zone IS wired; exclude zone is not)
flower_tracking.show_border_extension
flower_tracking.prediction_method
flower_tracking.detector_properties.{use_fp16, iou_threshold, optimize_for_inference}
stitching.*                                    (all 11 keys — the entire stitching stage
                                               has no UI)
```
</details>

Two more that the coarse count hides:

- `insect_tracking.jump_distance` is a 2-element list `[DL, FGBG]`. The UI binds index 0
  only. **The FGBG association distance cannot be set from the UI**, and worse, `_collect()`
  writes back `[value]` for `num_list` kinds — check whether saving from the UI truncates
  this list.
- `image_size` is `[w, h]` for all three detectors; the UI binds index 0 and labels it
  "Inference image width". Non-square inference sizes (`640x1024` in
  `your_config.yaml`) are unreachable and silently unpreserved.

### 3.2 The deeper problem: keys with no home, and a widening gap

18 keys are read via `getattr(config, "name", default)` and exist in **no** template. The
git history shows the failure mode sharpening over three months:

| Feature landed | Reached the code | Reached the template | Reached the UI |
|---|:--:|:--:|:--:|
| `kalman_*`, `new_track_pending_match_distance` (Jul, `dcdfbbd`) | ✓ | commented-out only | ✓ |
| `class_id_offset`, `rfdetr_variant` (Aug, `98e79b7`) | ✓ | commented-out only | `rfdetr_variant` only |
| `allow_fgbg_new_tracks`, `dl_rescue_require_species_match`, `missing_jump_scale_by_class`, `new_track_pending_max_age_frames` (**Sep, HEAD**) | ✓ | ✗ | ✗ |

Each is tested — all four new features have test coverage in HEAD — so this is not
carelessness about correctness. It is that adding a config key currently costs four edits
in four unrelated places, and under time pressure the two that no test enforces get
dropped. A schema makes it one edit (§3.4), which is the only durable fix.

The full list of keys with no home:

| Key | Read at | In which site configs |
|---|---|---|
| `insect_tracking.kalman_{initial_covariance,process_noise,observation_noise}` | `insect_tracker.py` | all 6 |
| `insect_tracking.new_track_pending_match_distance` | `insect_recorder.py` | all 6 |
| `insect_tracking.new_track_pending_max_age_frames` | `insect_recorder.py` | SiteC_TRAIT |
| `insect_tracking.allow_fgbg_new_tracks` | `insect_recorder.py` | SiteC_TRAIT |
| `insect_tracking.dl_rescue_require_species_match` | `insect_tracker.py` | SiteC_TRAIT |
| `insect_tracking.missing_jump_scale_by_class` | `insect_tracker.py` | SiteC_TRAIT |
| `insect_tracking.{low_confidence_floor, fg_proximity_distance, small_box_area_thresh, small_box_match_distance}` | `insect_tracker.py` | none |
| `*.detector_properties.{rfdetr_variant, class_id_offset}` | `insect_tracker.py`, `flower_tracker.py` | 4 |
| `*.detector_properties.{num_windows, patch_size}` | `detection_backends.py` | none |
| `insect_tracking.model_path` (trait) | `insect_recorder.py` | none |
| `flower_tracking.flower_annotation_file` | `main.py` | none |

The Kalman trio and `new_track_pending_match_distance` are commented-out in the template
but live in every real config — so the "documented" config and the "actually used" config
have been different for a while. Several others exist only as a `getattr` default with no
documentation anywhere.

### 3.3 A bug this refactor should fix — and one it should clean up after

`SetupScreen._collect()` (`polytrack_ui.py:837`) writes **every** binding's widget value
into the config unconditionally, regardless of whether the loaded file had that key.
`_populate()` (`:797`) leaves a widget at its *constructor* default when the key is
absent — and wraps the whole binding loop in `except Exception: pass`, so nothing about
this is visible. Net effect: opening a config in the UI and pressing Save silently
materialises every optional key at whatever value the widget was constructed with. The
UI cannot express "leave unset, use the code default".

I simulated `_populate()` + `_collect()` over every config in the repo (load, touch
nothing, save). Results:

| Config | Keys materialised on first save |
|---|---:|
| `config/config.yaml` (template) | 7 |
| `your_config.yaml` | 2 |
| `your_config.yaml` | 38 |
| `your_config.yaml` | **0 — clean** |

`your_config.yaml` round-trips clean not because it is exempt, but because it has
**already been through the UI** — it is flat, comment-free, alphabetically reordered
within blocks, and carries `secondary_verification.rfdetr_variant: ''`, which is exactly
this bug's fingerprint (the code contract is `None`; `flower_tracker.py:292` and
`insect_tracker.py:579` pass the empty string straight through). So the bug is
**one-shot**: it fires the first time a config passes through the UI and is stable
thereafter. That makes it easy to miss and means the damage is already done.

**The damage, concretely.** `new_track_pending_match_distance` is bound to
`Stepper(5, 0, 5000, 1, unit="px")` at `polytrack_ui.py:541`. The template's own comment
is explicit that this key must *not* default to a tight value:

> Defaults to `jump_distance[0]` (the DL association budget) if unset — NOT
> `new_track_distance_thresh`, which is a much tighter check […] A real insect can move up
> to `jump_distance` px/frame, so a tighter default here would make the persistence gate
> select for stationary debris.

The widget default is 5. Five of the six site configs now carry it:

| Config | `jump_distance[0]` (intended default) | `new_track_pending_match_distance` | |
|---|---:|---:|---|
| `your_config.yaml` | 50 | 5 | ← 10× too tight |
| `your_config.yaml` | 50 | 5 | ← 10× too tight |
| `your_config.yaml` | 50 | 5 | ← 10× too tight |
| `your_config.yaml` | 50 | 5 | ← 10× too tight |
| `your_config.yaml` | 35 | 5 | ← 7× too tight |
| `your_config.yaml` | 70 | 220 | deliberate |
| `your_config.yaml` | 50 | *(absent)* | never opened in the UI |
| `your_config.yaml` | 50 | *(absent)* | never opened in the UI |

The two configs that were never opened in the UI are the two that are correct. Every
site A run has been matching pending candidates within 5 px of their previous position —
selecting for stationary debris, precisely as the comment predicts, while a real insect
moving faster than 5 px/frame fails to re-match its own pending entry and never
graduates.

The reference config settles what the value should be. `your_config.yaml` sets it
deliberately to **220** against a `jump_distance[0]` of 70 — a gate **3.1× wider** than
the DL association budget, not tighter. So current best-known practice is not merely "50
rather than 5"; it is that this gate should be several times the jump distance. The site A
configs are running it roughly **44× below** the value the latest tuning arrived at. This
is worth re-checking before it propagates further into the verified-threshold tuning
work.

**One more, latent rather than fired.** `detection_confidence` and
`detection_confidence_floor` are genuinely per-class — `InsectTracker._normalize_conf_list`
(`insect_tracker.py:108`) pads or truncates them to `len(classes)`. The UI binds them as
`num_list`, which reads `val[0]` and writes back `[value]`. `your_config.yaml` is
the repo's only multi-class config (`labels: [honeybee, moth, hoverfly]`) and currently
sets `detection_confidence: [0.3]`, so it survives. The moment anyone sets a genuine
per-class list there, one trip through the UI collapses it to its first element. The same
`num_list` collapse applies to `jump_distance` — SiteC_TRAIT's `[70, 35]` (asymmetric
DL/FGBG budgets) is the only place in the repo where those two differ, and it is reachable
only because that key happens to be bound as `num_index` on element 0 rather than
`num_list`. Both are one schema field away from being expressed properly.

### 3.4 The fix: one declarative schema

Do **not** close the 42-key gap by hand-writing 42 more `_add()` calls. That reproduces
the drift. Instead:

**Seed the schema from `your_config.yaml`, documented from the template.** The
reference config has the correct *key set and values* but no comments (the UI stripped
them); the template has the correct *documentation* but a stale key set. Neither alone is
sufficient; the union is. Then regenerate `config/default.yaml` from the schema, which is
what finally brings the template back in step.

`src/polytrack/config/schema.py` declares every key once:

```python
Field(
    path=("insect_tracking", "verified_confidence_ratio_threshold"),
    type=float, default=0.25, range=(0.0, 1.0),
    label="Verified confidence ratio",
    help="Fraction of a track's dl+fgbg evidence that must be DL for it to save as verified.",
    section="Insect tracking", group="Verification",
    widget="slider", advanced=False,
    optional=False,          # optional=True → omitted from YAML unless explicitly set
)
```

Four consumers, all derived, none hand-maintained:

1. **`config/default.yaml`** is generated from the schema (`python -m polytrack.config
   --emit-template`), comments and all. A test asserts the committed file matches.
2. **`validate_config()`** checks types, ranges, and required-paths from the schema
   instead of the current ad-hoc `if` chain — and errors on *unknown* keys, so a typo in
   a site config is caught at startup rather than silently taking a `getattr` default.
3. **`ui/forms.py`** renders the Setup screen by walking the schema, mapping
   `widget=` to the existing `uikit` controls (`Stepper`, `Slider`, `Segmented`,
   `ToggleSwitch`, `PathPicker`). Sections and groups come from the schema, so the rail
   stays the four current sections plus a fifth for Stitching, with `advanced=True`
   fields behind a collapsed "Advanced" disclosure inside each group — that keeps the
   42 newly-exposed knobs from burying the ten that matter.
4. **The code** reads config through the schema's typed accessors, so the 18 orphaned
   `getattr` defaults become declared fields with documented defaults.

`optional=True` is what fixes §3.3: a field the user never touched is omitted on save
rather than materialised at its widget default. The renderer tracks per-widget "dirty"
state to make that decision.

**The regression test that makes this stick:**

```python
def test_every_schema_field_is_rendered_in_the_ui(): ...
def test_every_key_in_default_yaml_is_declared_in_the_schema(): ...
def test_every_getattr_config_read_in_src_matches_a_schema_field(): ...   # AST scan
def test_round_trip_load_save_is_byte_identical_for_every_config_in_config_dir(): ...
def test_saving_an_untouched_config_never_materialises_an_absent_optional_key(): ...
def test_per_class_lists_survive_a_ui_round_trip_for_a_three_class_config(): ...   # §3.3
```

The third one is the ratchet — it fails the build the moment someone adds a new
`getattr(config, "thing", default)` without declaring it.

### 3.5 Run options the UI can't reach

Separate from the YAML: `main.py` accepts `--num-workers` and `--gpu-ids` (the parallel
batch feature, the thing that makes a 1,000-hour study tractable), and the UI never passes
either. `ProcessingScreen.start_run` builds `[main.py, --config, …, --skip-existing]` and
stops. Add a "Parallelism" group to the Processing screen — workers, GPU ids — and a
Stitching toggle that runs `polytrack-stitch` on the output when the run finishes, since
`stitching.enabled` is currently documented as "informational for now".

---

## 4. README

Rewrite. The current one is accurate only in its Introduction and References.

Proposed structure:

1. **What Polytrack does** — keep the existing intro and the v1/v2 pointers, fix "v3" → v5.
2. **Install** — `pip install -e .` (headless) / `pip install -e ".[ui]"` /
   `".[dev]"`. Drop the `environment_polytrack.yml` reference.
3. **Quickstart** — copy `config/default.yaml`, set four paths, `polytrack --config …`.
4. **The three-stage UI** — Setup / Processing / Validation, one screenshot each.
   (This is the project's best feature and gets one paragraph today.)
5. **CLI** — replace the `PolyTrack.py` / `config.json` section, which describes software
   that does not exist, with the real `polytrack` flags including `--num-workers` /
   `--gpu-ids`, and a cluster section pointing at `run_tracking.slurm`.
6. **Configuration** — link to a generated `docs/configuration.md` (emitted from the
   schema, so it cannot go stale), not a prose duplicate.
7. **Output files** — what each CSV column means. Currently four bullets with no schema;
   `verification_Info.csv` in particular is central to the Validation stage and is
   documented nowhere.
8. **Post-processing tools** — one line each for the seven `tools/` scripts. None are
   mentioned in the README today.
9. **Detection backends** — keep, it's the one current section.
10. **Development** — layout, `pytest`, `ruff`, how to add a config field (one place: the
    schema).
11. **Contact / References** — keep verbatim.

Also fold `docs/tuning-plan.md` into a `docs/` index so it's discoverable.

---

## 5. Phasing

Each phase ends green on `pytest` and is independently revertible.

| # | Phase | Risk | Notes |
|---|---|---|---|
| 1 | Hygiene: untrack `__pycache__`/`.DS_Store`/`.pytest_cache`, fix `.gitignore`, delete `polytrack_app.py`, `run_yolov8.slurm`, `runs/`, move 7 site configs to `config/sites/`, promote `your_config.yaml` to a tracked `config/example.yaml` | none | Pure deletion, no behaviour change. Do it first — it removes 2,200 lines and 109 files before anyone has to read them |
| 1b | **Audit the five configs the UI mis-tuned** (§3.3): decide the correct `new_track_pending_match_distance` per site and either delete the key (take the `jump_distance[0]` default) or set it deliberately. Re-check any conclusions drawn from site A runs made with it at 5 | none | Independent of the refactor — do it now, it is a live correctness issue, not a code-quality one |
| 2 | Fix the 3 failing `test_start_frame.py` tests (stale `_StubRecordTracks` missing `close_video_output`) | none | Get to a green baseline before restructuring |
| 3 | Add `pyproject.toml`, src-layout package, entry points, ruff, CI. Pure moves + import rewrites | medium | Biggest diff, zero logic change. One commit for moves, one for imports |
| 4 | Write `config/schema.py` declaring the union of `your_config.yaml` (key set + values) and the template (documentation) — ~140 fields. Regenerate `default.yaml`, switch `validate_config` to it, add the ratchet tests | medium | The keystone. Do it before touching the UI. Seeding from the reference config, not the template, is what stops phase 8 documenting a stale key set |
| 5 | Rewrite `SetupScreen` as a schema-driven renderer (`ui/forms.py`). All ~140 keys wired; fix the `_collect()` optional-key bug and the swallowed exceptions | medium | UI tests are thin here — budget manual verification, round-tripping `config/example.yaml` as the acceptance case since it exercises the most fields |
| 6 | Expose `--num-workers`/`--gpu-ids` and a post-run stitch step in Processing | low | |
| 7 | Split `Recorder` → `recording/{insect,candidates,verification,overlay,plots}.py`; split `InsectTracker`'s detector inheritance into composition; vendor-fence `trait_features.py` | high | Existing tests are the contract. One class per commit |
| 8 | Rewrite README + generate `docs/configuration.md` | none | Last, so it documents what actually shipped |

Phases 1–2 are a couple of hours. Phase 3 is mechanical but touches everything. Phases 4–5
are the substance of the refactor and where the real value is. Phase 7 is the one to defer
or drop if time runs short — it is the only phase that can silently change tracking
behaviour.

---

## 6. Two decisions I'd want your call on before phase 4


1. **`config/custom/`** — 7 of the 8 site configs are personal run records and should
   become gitignored `config/sites/`. `your_config.yaml` is the exception: as the
   newest config and the only one exercising the current feature set, it should be
   promoted to a tracked `config/example.yaml` with its absolute paths replaced. Flag if
   any of the other seven is a published/cited configuration for a paper and needs to stay
   tracked with paths sanitised instead.
2. **The 4 fully-orphaned keys** (`low_confidence_floor`, `fg_proximity_distance`,
   `small_box_area_thresh`, `small_box_match_distance`) appear in no config file and no
   documentation — only as `getattr` defaults in `insect_tracker.py`. Declare them as
   tunable schema fields, or hardcode them as module constants and delete the config read?
