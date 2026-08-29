# Tuning Polytrack for a 1,000-hour pollination study

A staged plan to take the tracker from "it runs on our footage" to "we can state, with
measured uncertainty, how many times each flower was visited and for how long" — across
30+ sites we will never annotate.

**Scope** 1,000+ h · 30+ locations · honeybee–flower interactions
**Compute** GPU cluster, offline batch
**Sites** Same camera, varied geometry
**Prepared against** Polytrack v5.1 (branch `v5.1`, commit `db8b801`), including the two
uncommitted site A 2026 config edits.

---

The tuning phase has one job: produce a **single configuration policy** that generalises to
sites you have no ground truth for, plus an **honest error bar** on each reported quantity.

The binding constraint is not parameter search — it is that Polytrack currently has **no way
to score itself** against truth at the level your study reports. `tools/analyze_run.py`
computes proxies only (its own docstring says so), and `tools/evaluate_annotations.py`
measures false positives on tracks but cannot see a single missed bee. Three of your four
accuracy targets are recall-sensitive. So the first engineering deliverable is measurement,
not tracking improvements.

---

## 1. What I found in the repo that changes the plan

**[BLOCKING] Flower tracking is switched off in both current site A 2026 configs.**
`flower_tracking.track: false` in `your_config.yaml` and
`your_config.yaml`. No flowers means no visits — the study's primary
endpoint is not currently being produced. Turning it on is trivial; deciding *how* flower
positions are established at 30 sites is not.

**[BLOCKING] Flower identity does not persist across videos.**
Flower IDs are assigned per output directory. A 15-minute video boundary restarts them, so
"flower 7" in the 09:00 clip is not "flower 7" in the 09:15 clip. Per-flower visit counts —
your headline number — cannot be aggregated over a day, let alone a season, until a
site-level flower registry exists.

**[RISK] Throughput has never been measured.**
`run_tracking.slurm` says so in a comment: the 23-hour walltime is a guess copied from
another job. 1,000 h at 30 fps is ~108 million frames. Until you know GPU-hours per
video-hour, you cannot tell whether the full run is 4 days or 4 months of cluster time — and
that number decides how expensive a config you can afford.

**[DIVERGENCE] The two site A configs already disagree on parameters that affect results.**
`image_size` is 1024×1024 in one and 640×1024 in the other; `wind_dispersion_grid` is 12 vs
8; `wind_excess_blob_margin` is 3 vs 5; `trait.enabled` is false vs true; flower
`position_source` is *detection* vs *annotation*. At 30 sites this drift becomes uncontrolled
between-site variance that will look like ecology.

**[GAP] The stitcher is disabled and was tuned on someone else's data.**
`stitching.enabled: false`, run manually via `tools/stitch_tracks.py`. Its defaults were
tuned by `tools/stitch_eval.py` against the Motion-Classification dataset with *synthetic*
fragmentation. Your "continuous individual trajectories" target depends entirely on this
stage, so it needs re-tuning on real site A fragmentation and folding into the standard
pipeline.

**[QUESTION] The detector is single-class: `labels: [bee]`.**
If syrphids, bumblebees or blowflies visit these flowers, they are currently either missed or
silently counted as honeybees. A honeybee-specific claim needs at least a second class, and
syrphids in particular are hard to separate at low resolution — this is a detector-training
decision, not a tuning one.

---

## 2. Ground truth: what to annotate, and what each tier buys you

Throughput figures below are typical for sparse-target outdoor footage with
interpolation-assisted tooling (CVAT or equivalent); they are estimates, not measurements on
your data. Treat them as ±40% until you time a pilot batch of five clips.

| Tier | Unit of truth | Throughput | Useful size | Cost | Enables | Blind to |
|---|---|---|---|---|---|---|
| **A · Frame-level** | Box + persistent ID for every insect in every frame | 20–40 min per video-minute | 40 clips × 90 s ≈ 1 h footage | 35–45 h — **6–8 days** | Detection AP/PR, MOTA, **IDF1, HOTA**, ID switches, fragmentation rate | Whether the ecological numbers are right |
| **B · Event-level** | "Insect landed on flower *f* at *t₁*, departed *t₂*" | ~3× realtime | 20 h footage, ≥ 12 sites | ~60 h — **8–10 days** | **Visit precision/recall, duration bias + limits of agreement, per-flower count error, abundance correlation** | Why a failure happened |
| **C · Track-level** | insect / not_insect per saved track | ~5 s per track | 3,000 tracks | ~4 h — **0.5 days** | False-positive rate; threshold tuning via the existing Validation UI | **Recall — every miss is invisible** |

Person-hours assume one trained annotator plus a QC pass. Frame-level cost scales with
insect-seconds, not wall-clock, so busy clips cost far more than empty ones.

### Recommendation

**A + B, with C running continuously for free.** Because you selected all four accuracy
targets, no single tier is sufficient: A is the only thing that can *tune* (it gives a scalar
objective and diagnoses *which* stage failed), B is the only thing that can *validate* the
numbers the paper reports, and C is nearly free and doubles as ongoing QA during the
production run.

Total ≈ **15–19 annotator-days ≈ 3–4 weeks for one person**, running in parallel with the
software work below. Do *not* annotate more up front — annotate A first, tune, then annotate
B against the tuned system so the event log covers the failure modes that actually survive.

### Annotation protocol details that matter for a paper

- **Double-annotate 10%** of both tiers with a second person and report inter-annotator
  agreement. Reviewers ask. It also sets the ceiling: your tracker cannot be shown to beat
  human disagreement.
- **Define "on flower" once, in writing, before annotating.** Tarsi contact? Body centroid
  within the corolla? Within the flower's bounding circle? This definition must match what
  `flower_recorder.py` computes, or you will be measuring definition mismatch and calling it
  tracker error.
- **Log departures and re-entries explicitly**, including the case where a bee leaves and
  returns to the same flower within a few seconds. That single case decides whether visit
  counts inflate.
- **Annotate in source time, not frame index**, so event GT survives you changing
  `skip_frames` or re-encoding.

---

## 3. The sample dataset

Sample the **nuisance factors that break the tracker**, not hours uniformly. A random 1% of
1,000 h would be mostly empty midday footage and would tell you almost nothing.

Your own measurements already show why: at site A 2026, wind frames are 11.2% of the video but
carry ~25× the blobs of a calm frame, and un-gated FGBG registers 74.9% of all pixels as blob
area. A uniform sample under-represents the single condition that generates most false
detections.

### Stratification grid

| Factor | Levels to cover | What it stresses |
|---|---|---|
| Camera geometry | Highest / lowest mount; steepest / shallowest angle; widest / tightest crop | Pixel scale of a bee → `min_blob_area`, `jump_distance`, `new_track_distance_thresh` |
| Wind | Calm · breezy · gusting | `wind_yolo_only` heuristics; false-positive rate; the dominant FP source |
| Illumination | Overcast · full sun · dappled/moving shade · low sun with long shadows | MOG2 shadow response; detector confidence; specular highlights on petals |
| Time of day | Early morning · midday · late afternoon | Bee activity level; exposure and auto-white-balance shifts |
| Insect density | Zero · 1–2 · ≥ 4 simultaneous | ID switches, association gating, occlusion handling |
| Flower density | Isolated flowers · dense overlapping cluster | Visit attribution ambiguity; flower ID stability; `border_extension` |
| Nuisance events | Rain on lens · condensation · spiderweb · camera shake · a person walking through | Robustness; these are what produce a bad site-day in a 30-site deployment |

Aim for every cell to be non-empty rather than balanced — some conditions are rare but are
exactly where the system fails. Clip length: 90 s for Tier A (long enough to contain a
complete flower-to-flower sequence), full sessions for Tier B.

### Two rules that determine whether the tuning generalises

**Split by site, never by clip.** Tune on 5–6 sites; hold out 3 sites the tuning never
touches. Random clip-level splits leak site-specific background and geometry into the tuning
set and will make you overestimate accuracy on the 22 sites you never annotate. The
held-out-site number is the one you publish.

**Include empty clips.** Ten 90-second clips containing no insects at all, half of them
windy. They cost essentially nothing to annotate and are the only clean measurement of
false-positive rate per hour — which directly bounds your abundance estimates. Mine them with
`tools/fgbg_keyimage.py`: its `09_visitor_trail_composite.png` shows every gated blob in one
image, so a clip with no visitor trail is a confirmed empty.

### Target composition

| Set | Sites | Content | Purpose |
|---|---|---|---|
| **Tune-A** | 5–6 | 30 clips × 90 s, frame-level GT, stratified as above | Parameter sweeps; detector threshold selection |
| **Test-A** | 3 unseen | 10 clips × 90 s, frame-level GT | Generalisation check; reported tracking metrics |
| **Tune-B** | Same 5–6 | ~8 h of full sessions, event GT | Visit-layer tuning: dwell, radius, refractory |
| **Test-B** | 3 unseen + 3 more | ~12 h of full sessions, event GT | **The paper's validation table** |
| **Detector set** | All available | Frames sampled for YOLO training, incl. hard negatives from wind frames | Model retraining; kept strictly disjoint from Test-A/B |

---

## 4. Software work, in priority order

P0 items block the study. P1 items determine whether the accuracy is good enough to publish.
P2 items reduce cost or risk. Effort is engineering days, excluding annotation. Several P0
items are small; they are P0 because nothing downstream is meaningful without them.

| # | Pri | Change | Why it matters here | Effort |
|---|---|---|---|---|
| 1 | **P0** | **Visit-level evaluator** — new `tools/evaluate_visits.py`: match predicted visit events to event GT by temporal IoU, report visit precision/recall, duration bias with 95% limits of agreement, and per-flower count error. | This computes the numbers your paper reports. Nothing in the repo does it today. | 3–4 d |
| 2 | **P0** | **MOT evaluator** — new `tools/evaluate_tracking.py`: HOTA / IDF1 / MOTA / ID-switches / fragmentation against frame-level GT, with a CVAT-or-MOT importer. | The scalar objective every parameter sweep optimises, and the only tool that distinguishes a detector miss from an association break. | 3–4 d |
| 3 | **P0** | **Detection cache + replay mode** — persist per-frame YOLO detections and FGBG blobs to disk, and let the tracker run from the cache instead of decoding video and re-running inference. | The highest-leverage change on the list. Turns a parameter sweep from hours per iteration into seconds, which is what makes principled tuning possible at all. Note `detection_interval: 300` means YOLO is sparse today — caching needs a dense-detection mode. | 4–6 d |
| 4 | **P0** | **Cross-video flower registry** — stable flower IDs per site/session, carried across video boundaries and re-detection cycles, with a canonical `site_flowers.csv`. | Without it, per-flower visit counts cannot be aggregated beyond one 15-minute file. | 3–5 d |
| 5 | **P0** | **Provenance stamping** — write git commit, config hash, model file hash, library versions and a runtime record into every output directory. | Over 1,000 h you *will* re-run subsets. Without provenance you cannot tell which results came from which configuration, and the dataset becomes unpublishable. | 1 d |
| 6 | **P0** | **Throughput + storage benchmark** — measure frames/s and GPU-hours per video-hour on the real cluster with the real config; project total cost and disk. | Decides feasibility and how expensive a config you can afford. Also: turn off `output.save` and `save_insect_snapshots` for production — at ~4.4 GB/h of source, annotated video output roughly doubles a multi-terabyte footprint. | 1 d |
| 7 | **P1** | **Per-site auto-calibration** — new `tools/profile_site.py`: run the detector over sampled frames, measure the bee bounding-box area distribution and inter-frame displacement distribution, and emit the scale-dependent config block (`min_blob_area`, `max_blob_area`, `jump_distance`, `new_track_distance_thresh`). | This is the answer to "same camera, varied geometry". It converts 30 hand-tuned configs into one tuned *policy* plus 30 measured site profiles — reproducible, and defensible in a methods section. | 4–5 d |
| 8 | **P1** | **Sweep harness** — declarative parameter grid → parallel replays over the cache → results table with the chosen metric, plus sensitivity ranking. | Makes the tuning auditable and reveals which parameters actually matter, so the other 22 sites can be left at defaults with justification. | 2–3 d |
| 9 | **P1** | **Visit definition rework** — replace centroid-in-radius with an explicit, documented on-flower criterion (insect box vs. flower region overlap), and add a re-entry refractory window. | Current logic is centroid-in-circle with `border_extension: 2.5` — a large inflation of the flower's true extent. Duration accuracy and count inflation both live here. | 2–3 d |
| 10 | **P1** | **Fold stitching into the pipeline** and re-tune it against real site A fragmentation using the new MOT evaluator instead of synthetic cuts. | Your "continuous trajectories" target depends on it, and it is currently off by default and tuned on a different dataset. | 2–3 d |
| 11 | **P1** | **Detector retraining with mined hard negatives** — wind frames, shadows, moving leaves and petal highlights harvested via `tools/fgbg_keyimage.py`; add a second insect class if non-*Apis* visitors are present. | Detector recall sets the ceiling for every downstream metric. No tracker tuning recovers a bee YOLO never saw. | 5–8 d |
| 12 | **P2** | **Fleet QA dashboard** — aggregate `tools/analyze_run.py` proxies into a site × day view with outlier flagging (detection rate, tracks/hour, wind fraction, dropped frames, focus proxy). | Catches the camera that went out of focus on day 12 of 30 — before you have processed the other 18 days. | 3–4 d |
| 13 | **P2** | **Config unification** — one base config plus per-site overlays generated by item 7; assert at startup that no site diverges on a non-scale parameter. | Removes the drift documented in §1 as a source of between-site variance. | 1–2 d |
| 14 | **P2** | **Determinism check** — fix seeds, verify a repeated run is bit-identical (watch `use_fp16: true` and MOG2's statefulness). | A study that cannot reproduce its own output cannot answer a reviewer who asks you to re-run it. | 1 d |

---

## 5. Sequence

Annotation and engineering run in parallel. Each phase has an exit gate — do not proceed past
a gate that fails, because everything downstream inherits the error.

### Phase 0 — Feasibility and freeze (Week 1, both tracks)

Benchmark throughput and storage on the cluster (item 6). Add provenance stamping (item 5).
Verify determinism (item 14). Turn flower tracking on and decide detection vs. manual
annotation for flower positions. Pull the site inventory: resolution, fps, mount geometry,
date coverage per location.

> **Gate** — A projected total GPU-hour and terabyte figure you are willing to commit, and a
> repeated run that reproduces exactly.

### Phase 1 — Select and pilot the sample (Weeks 1–2, annotation)

Draw the stratified clip list against the grid in §3. Pilot-annotate five Tier-A clips end to
end, time them, and revise the throughput estimates above with real numbers. Write the
on-flower definition and the annotation guide before the pilot, not after.

> **Gate** — Measured annotation cost, and inter-annotator agreement on the pilot above your
> intended accuracy claim.

### Phase 2 — Build measurement (Weeks 1–3, engineering)

Items 1–3: the two evaluators and the detection cache. These are prerequisites for every
tuning decision, so they come before any change to tracking behaviour.

> **Gate** — Both evaluators reproduce a hand-computed metric on a small synthetic case, and a
> cached replay reproduces the live tracker's output exactly.

### Phase 3 — Baseline and detector (Weeks 3–5)

Run current config against Tune-A and record the baseline — every later claim is relative to
this. Then retrain the detector with mined hard negatives (item 11) and re-measure. Establish
the detector operating point on the PR curve, not by intuition: the current
`detection_confidence: 0.5` and the divergent `image_size` settings should both fall out of
measurement.

> **Gate** — Detection recall high enough that tracker tuning is worth doing — if bees are
> being missed at the detector, stop and fix the detector.

### Phase 4 — Tracker tuning (Weeks 5–7)

Sweep association and lifecycle parameters against Tune-A using HOTA/IDF1 (items 7–8, 10):
`jump_distance`, the adaptive gate family, `max_occlusions`, `min_track_length`, the new-track
persistence gate, the wind-mode thresholds, and the stitcher. Build the per-site calibration
from measured bee scale rather than fixing values by hand.

> **Gate** — A sensitivity ranking showing which parameters matter, and a config that beats
> baseline on Tune-A without degrading the empty clips' false-positive rate.

### Phase 5 — Visit-layer tuning (Weeks 6–8)

With tracking frozen, tune the visit layer against Tune-B (item 9): `border_extension`,
`visit_dwell_open_seconds` / `visit_dwell_close_seconds`, `max_occlusions_on_flower`, and the
re-entry refractory. Report duration error as bias plus limits of agreement, not as a single
mean — a tracker that is unbiased on average can still be wrong on every visit.

> **Gate** — Visit precision/recall and duration agreement that you would be willing to print
> in a methods section.

### Phase 6 — Held-out evaluation, then freeze (Week 9)

Run Test-A and Test-B **once**. This is the number you publish, and the gap between it and the
tuning-set number is your honest estimate of how well the config transfers to the 22
unannotated sites. Then tag the repo, freeze the config, and stop changing things.

> **Gate** — Held-out performance close enough to tuning-set performance that site transfer is
> credible. A large gap means go back to §3 and widen the sample, not re-tune.

### Phase 7 — Production run with live QA (Weeks 10+)

Process in site-day batches with the fleet dashboard (item 12) reviewed after each batch.
Track-level labelling (Tier C) runs continuously against new output as a cheap drift monitor.
Re-annotate a 2–5% audit sample drawn from the production run at event level, so you can show
accuracy held on the real corpus rather than only on the tuning sample.

> **Gate** — Audit-sample accuracy consistent with the frozen held-out estimate. If a site
> fails, quarantine that site's data rather than re-tuning globally.

---

## 6. What to report

Decide the validation table now, so the annotation is designed to fill it rather than the
other way round.

| Your target | Primary metric | From |
|---|---|---|
| Visit counts per flower | Visit precision / recall / F1 at a stated temporal-IoU threshold; per-flower count error with confidence interval | Test-B |
| Visit duration | Bias and 95% limits of agreement (Bland–Altman) vs. human timing; correlation | Test-B |
| Continuous trajectories | HOTA and IDF1; ID switches and fragmentations per insect-minute | Test-A |
| Abundance / activity rate | False positives per hour on empty clips; correlation of predicted vs. observed insect-minutes per session | Empty clips + Test-B |
| Transferability | Tuning-set minus held-out-site performance gap, per metric | Tune vs. Test |

---

## 7. Open questions

Only the first two are urgent — the rest can be answered during Phase 0.

1. **Are honeybees the only visitor, or do other insects visit these flowers?** The detector
   is single-class `bee` today. If syrphids or bumblebees are present, abundance is inflated
   and a honeybee-specific claim needs a multi-class model — that is a detector-training
   decision to make before Phase 3, not after.
2. **How are flower positions established at 30 sites?** Your two configs disagree: one uses
   `position_source: detection`, one uses manual `annotation`. Manual annotation of flowers at
   30 sites × many days is a large hidden cost; detection needs a flower model validated per
   site. This decision drives the flower-registry design (item 4).
3. **Are flowers static within a session?** The config already smooths position with a
   60-second half-life for wind and solar tracking. If flowers are picked, added, or move
   substantially between days, the registry needs an identity-over-time model, not just
   per-session IDs.
4. **What is the video unit — 15-minute files, continuous days?** A visit that straddles a
   file boundary is currently lost or split at every boundary. At 15-minute files over 1,000 h
   that is a systematic, countable bias worth quantifying.
5. **Do you already have any labelled tracking data** beyond the Motion-Classification dataset
   used by `tools/stitch_eval.py`? Anything reusable reduces the annotation budget directly.
6. **What accuracy would make the study fail?** Naming the threshold in advance — e.g. "visit
   recall below 0.85 is not publishable" — converts Phase 6 from a judgement call into a
   decision, and stops the temptation to re-tune on the held-out set.
