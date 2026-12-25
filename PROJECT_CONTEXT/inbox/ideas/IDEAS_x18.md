# Ideas of X18 (lens: metric information sources: calibration, EXIF, labels, sensors, test-time scale)

## Cycle 1, filed 2026-12-24 23:50 EST
- **Method.** Five specialists, one sub-angle each: lens and intrinsics metadata; focus and exposure metadata; mounting geometry and gravity; labels and calibration protocols; sparse per-frame metric sensors. They proposed 10 ideas. One adversarial filter killed 8 against the files and merged 1, so one idea is left.
- **Checks.** Nothing has run. No error value was read to make these ideas, only field names, counts and committed results. The builder checked the facts the survivor rests on.
- **The bar.** X18's SCOPE_MEMO sets it: per-drive anchors are dead, the useful part of a same-camera source is a one-off per-camera calibration, and a per-frame metric source was not bounded.

### X18-S1. The per-frame rung: how many metric readings per frame beat the true camera and a per-camera calibration (truth-sampled, CPU only)
- **Question.** On stored exposed records, how much does a per-frame metric reading cut MoGe-2's size error, with unknown and with true camera, beyond X18's rungs? The rungs: R4, the true camera; R5\*, plus a perfect per-camera offset; R7, plus a perfect per-place offset. The readings come in several kinds: one beam, one ToF zone, an 8x8 zone grid, a 24x24 grid, or k random points.
- **Why new.**
  - X18 left exactly this open: "A per-frame metric source is not bounded here" (RESULT.md l.126; SCOPE_MEMO (c)). Its anchors were per drive.
  - E62 (sparse LiDAR/ToF anchor; REASONED_IDEAS l.2703) was eliminated on scope only and measured no k. This is therefore scope input for the team lead, not a reopened method; neither E62 nor the rangefinder idea is a PA1 unit.
  - The closest prior work prices one sub-case: R3_explore/rangefinder (a). That is a window-median reading with the true camera, for the four-model average as a training label: r−e sd .079 (ETH3D) and .099 (ARKit), against base |e| .0920 / .1153.
  - New here is everything else: the camera-unknown arm; MoGe-2; the heavy tails of a single beam (one random window point had sd .27, robust .07, on dev); the k-curve; zone and nearest-echo classes; AV2 as a do-no-harm set; and scoring on matched photos against X18's rungs.
  - From the merged X18-F2: the noise grid up to .30 with coarse focus steps, printing σ\*, the reading noise at which the gain vanishes; an other-frame-of-the-same-place placebo, to split per-frame from per-place value; and one fusion arm whose weights are fitted on the dev half only.
- **Decision it would change.**
  - Scope (c) and VO-Depth via FOR_VO_DEPTH.md item 4: it gives a per-frame number where today there is only "per-drive anchors buy ≤ .0073 ln".
  - A PASS would make an "RGB + one cheap range reading per frame" track a candidate separate track. That is the team lead's scope call; the RGB-only goal is unchanged.
  - A KILL keeps the focal as the only live metadata channel and records k\*, the minimum reading density, for any sensor track.
  - Either way it adds the missing per-frame rung to the paper's information ladder.
- **Cheapest decisive test.**
  - **Data, all exposed.** *Arm P (primary):* the R3 devpack, 1,972 frames: ARKit video 20 visits, AV2 20 drives, ETH3D 10 unlocked scenes (checked by name: courtyard, electro, facade, kicker, meadow, office, playground, relief, relief_2, terrains). It holds per-frame truth points and MoGe-2 U/K maps. It sits in another session's volatile scratch, so it is copied first with sha256 into a scratch this session owns; if it is gone, only Arm W runs. *Arm W (secondary):* X22's committed whole-photo records, 6 sets, 352 places. They give a random-k curve through each photo's stored quantiles; k < 9 only as bounds, and gated to X18's out_whole.txt rungs before any k-score is read.
  - **Estimator,** fixed before scoring: correction = median of the k reading ratios, a one-number per-frame log shift on a frozen model.
  - **Sensor classes,** fixed before scoring:
    - B1, a single beam nearest the image centre. "No return" falls back to the rung and is counted.
    - Z1, the central zone of side .15: median, or 10th percentile as the nearest echo.
    - Z64, 8x8 zones.
    - G576, a 24x24 grid.
    - A stereo-class arm.
    - Noise σ in {0, .02, .05, .10, .20, .30}.
    - Each class with K and with U.
  - **PASS** (MoGe-2, Arm P, Z1 median, σ .02). Both: (i) K+Z1 beats R5\*, with the upper end of the pooled paired difference < 0 and a point gain ≥ 10% in ≥ 2 of 3 families; (ii) U+Z1 beats R4, upper end < 0.
  - **KILL.** The pooled upper end of the gain of K+Z1 over R4 is < 5%, and the same for B1 with K. Else "between": it beats the camera but not the calibration, described with the numbers.
  - **Controls.**
    - Oracle reading (k = ∞): scores 0 and must fire PASS.
    - Junk reading (σ .50): must fire KILL in every family.
    - A planted per-frame offset of known size must be recovered: power, from the merged F2. It is stated per family, because ETH3D-indoor has only 5 scenes.
    - Equivariance check to 1e-9.
    - Arm W's quantile method must match Arm P's exact Monte Carlo within 15% at k ≥ 9.
    - X18's rungs must reproduce before any score is read.
  - **Labels.** Every number is a truth-sampled ceiling: no registration error, drift or sensor physics, and it absorbs truth error. No hardware claim; real-sensor questions stay with X28.
- **Cost.**
  - 0 GPU h, under 1 CPU h, 0 bytes downloaded, about 0.9 GB temporary copy of the devpack.
  - About 4-5 agent h: rules with forecast, builder, one reviewer, one blind recount.
  - Nothing owner-only: exposed sets, no model run, no download.
- **Odds.**
  - Clean run with a k-curve 85-90%. PASS about 55% (near-field with K, given R3's price); decisive KILL under 10%; "between" the rest.
  - Changes a written line (scope memo (c), FOR_VO_DEPTH item 4) about 50%. Changes the RGB-only method about 0%.
  - **Expected value:** about one CPU hour and an agent afternoon close the one rung X18 left open. The likely answer, "one zone reading ≈ or > any per-camera calibration where the shape is good, harmful on AV2-like sets", corrects a "metric sources buy nothing" reading of X18 before VO-Depth plans around it.
- **ONLINE.**
  - Do sparse-guided or prompted depth methods report error against k ≤ 64 points per frame? Does any use a frozen metric model with only a per-frame scale, against a known-intrinsics or per-dataset-calibrated baseline?
  - Which consumer devices carry a per-frame range sensor (single-zone vs 8x8 ToF for laser autofocus, iPhone/iPad LiDAR), with what accuracy at 0.2-10 m? Does any photo metadata store the reading?
  - Do multizone ToF sensors report the nearest echo, the strongest, or a histogram? What boresight error is typical between a cheap single-beam module and a camera?

### Killed or merged in this cycle, so that nobody repeats them (adversarial filter; facts checked in the files)
- **X18-F2** (per-frame focus-tag reading on the ladder): merged into S1. Same devpack, same truth-sampled reading; its σ\*, placebo and fusion arms live on in S1.
- **X18-L1** (the best true-camera system against the best camera-unknown system, model chosen leave-one-set-out): the system-level number can already be read from X18's out_whole.txt. Best R4: UniK3D K, .0900. Best R2: MetricAnything U + own constant, .1121. So K is worth about 20% in-sample even with model choice, and the KILL premise is very unlikely. Only a wording note remains: "the focal is a large lever" holds within a model; MetricAnything's K mode is weak (+2.0), and that is no counter-example.
- **X18-L2** (lens type vs camera unit on DDAD's 48° and 85° cameras): X20's step 0 shows the narrow lens is DDAD's front camera only (217 photos), against side cameras cut in height. Lens type is confounded with viewing direction, content and crop.
- **X18-F1** (focus-tag census on open camera-original sets): a census of research releases, often re-encoded or stripped, cannot speak to deployment photos. E57 stays parked until the owner's photo sample.
- **X18-G1** (a perfect known-height anchor with unknown camera): set by an exact identity (error = ln(f̂/f), REASONED_IDEAS l.1115) on a branch nobody opened. The judge's vo3 drop reasoning applies.
- **X18-G2** (a mount-height anchor fitted on predicted maps, AV2): reopens the judge-dropped vo3 without its trigger (a fixed-rig track or VO-Depth asking). It sits in VO-Depth's GPA-K/E007 territory, and AV2 is MoGe-2 training data.
- **X18-B1** (site budget for a per-camera label calibration): bounded above by X18's own per-set R5\*. On whole photos the per-set offset ceiling is under 3% on NYUv2, ETH3D, iBims-1, DDAD and DIODE, and large only on KITTI, so its outcome is already readable.
- **X18-B2** (one fixed camera, one tape, transfer between sites, Pumpire-6k): spends a fresh set the dataset scout holds for its tape-vs-D435 two-truth audit, and needs a model run on a fresh candidate.
- **X18-S2** (iPad LiDAR against Faro, a real-sensor S1): conditional on S1. It falls in X28's and the scout's two-truth lenses, and needs a download and a model run.

No other cycle is planned until the team lead triages this one.

---
**Team lead triage (2026-12-24 23:53 EST):**
- **X18-S1: APPROVED**, in the X18 session AFTER ML-2 step 0, folder research_autonomy/experiments/X18S1_per_frame_rung/.
  - Caps: ≤1 CPU h, 0 GPU, 0 download; the ~0.9 GB devpack copy into its own scratch is OK.
  - Rules first with the stated PASS/KILL marks and controls; one reviewer; blind recount.
  - Every number labelled a truth-sampled ceiling.
  - Literature routed to the lookups chat (Q-X18S1).
- Killed/merged list: accepted as filed.
