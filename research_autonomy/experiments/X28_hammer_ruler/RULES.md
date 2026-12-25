# X28 rules: is HAMMER's ruler wrong, or is the +.17 to +.26 the models' own?

Version 2. Version 1 was written 2026-12-24, 23:00-23:15 EST, by the X28 session. Version 2 (2026-12-24, about 23:50 EST) takes in two fresh reviews, each checked by an adversarial agent (section 8). No number of this test had been computed for either version. The brief (`BRIEF.md`, from the team lead) is the task, and these rules make it exact. A rule that adds to the brief, or departs from it, says so ("added", "departs"). Departures that need the team lead's OK are listed in section 7. Every mark, control and seed of steps 0 to 2 is fixed here and is reviewed before the step it governs is read or run (brief, Steps).

**Labels on every number.**
- [E]: HAMMER, NYUv2, iBims-1 and ETH3D are exposed sets. Nothing here can establish a claim; it can only limit one.
- Frame W: the whole photo as the benchmark stores it (X22's "whole").
- K: true camera. U: camera unknown.
- Raw: unaligned.
- Places: HAMMER's 7 scenes, counted equally.

## 0. What was seen before these rules (so nothing below is blind)
- **X22's HAMMER means, with K, whole photos.**
  - All five models are +.174 to +.258 (judge.out.txt l.259).
  - MoGe-2 per scene (after.out.txt §7): scene10 +.406, scene5 +.426, scene3 +.146, scene4 +.093, scene2 +.052, scene9 +.052, scene8 +.040.
  - With U: MoGe-2 +.015, FoundationGeo +.007, MetricAnything +.095, UniK3D-L +.177, UniDepthV2-L +.291.
- **X16:** the focal file is right. 342 usable pairs, 89% within 5%, every scene +.00 to +.02.
- **ANSWERS.md:** read only the HAMMER part behind D149 (l.116-138). The new answer to QUESTION_0.md has NOT been opened. Its heading has existed since about 23:14 EST; only its presence was checked.
- **Premise correction from the team lead** (A2 code audit, 2026-12-24 about 23:25 EST). This is a fact about stored data.
  - "All 23 published true-camera runs are too far on HAMMER" (paper S8) is really 24 of 25. Two published runs had the true camera without the `_withK` suffix.
  - `metricanything_depthmap` is too near on all 7 HAMMER scenes. Per the message: −.027 to −.235 by scene, and the smallest of the 25 run means is −.144. The middle of the 25 stays +.242.
  - The brief's premise for X28 is unaffected ("all five models +.17 to +.26 too far", X22's five).
  - This was seen before D8 was written.
- **Structure of the inputs, without any value of e.**
  - `records.jsonl.gz` has 775 HAMMER photos per model and camera in frame W. Places: scene2 (110), scene3 (126), scene4 (33), scene5 (122), scene8 (122), scene9 (142), scene10 (120).
  - There are 29 recordings. 14 are "naked": the same robot path with an empty table. Each pairs `sceneX_trajY_naked_Z/NNNNNN` with `sceneX_trajY_Z/NNNNNN`, with identical frame lists (371 pairs). scene4 has no naked recording.
  - The HAMMER and ETH3D folders of `data/moge_eval` hold `depth.png`, `image.jpg` and `meta.json` (intrinsics only); ETH3D also has `segmentation.png`. There are no poses.
  - TB1's eligibility table excludes none of the five models on NYUv2 or iBims-1 (PREREG.md l.31-38; code/train_overlap.md l.31-40).
- **How the depth PNGs are read.** MoGe's `read_depth` decodes log-coded 16-bit values between the PNG's `near` and `far`, times a legacy `unit` if the PNG carries one. A smoke test read one photo per set: HAMMER's and NYUv2's PNG carry a `unit`, iBims-1's does not. No value was printed.
  - X22 built its loader without a `depth_unit`, for cut and whole frames alike, and its cut frame gives the published errors back (C1). So W and the published numbers share one ruler. Whether that ruler is the makers' is the question.

## 1. Step 0, desk question (QUESTION_0.md, sent to the team lead 2026-12-24 23:05 EST)
The answer is read only after this file is committed, and it is read once, against these marks. Only UNALIGNED errors count: an error measured after a per-frame or per-sequence scale or shift fit cannot see a scale error.

**Definitions.**
- *Independent sensor:* a depth sensor (I-ToF, D-ToF, active or passive stereo) that meets all of these:
  - The makers did not use its depth to fit, place, align or refine any mesh, or to calibrate the poses.
  - Its own depth calibration (offset or scale) and its extrinsic registration were not fitted against the GT or the meshes (added after review A, m5).
  - If the papers do not say either way, it counts only if the mesh and pose pipeline they describe uses no sensor depth at all. Otherwise it is "not shown independent" and does not count (added).
- *Unaligned:* either the source states that no scale or shift was fitted between sensor and GT before the error was computed, or the error is stated in mm or m of raw depth with no alignment described anywhere in the evaluation protocol. If the protocol mentions an alignment that may apply, the number does not count (added: an unclear case counts against RULED OUT).
- *Qualifying error:* signed bias (absolute value), MAE or RMSE in mm, or AbsRel (or another mean relative error) in %, over the whole frame or the table and/or background.
  - Not qualifying: object-only regions, delta thresholds, errors truncated at an outlier cutoff (added, m5), and errors on other sets.
  - Each qualifying metric bounds a common offset from ABOVE (|mean| <= MAE <= RMSE). So a small value of any of them caps a shared GT error, unless the sensor shares it, or the sensor's own bias has the same sign and cancels it.
  - Every reported sensor is listed. If two sensors disagree by more than 25 mm, that is noted.

**Marks (the brief's).**
- **RULED OUT:** at least one independent sensor's qualifying, unaligned error against the GT is under 25 mm, or under 3% of range, at the scenes' range (.39-.99 m; errors reported for HAMMER's own recordings count as at that range).
  - Then a common GT error of .08 ln or more on the table or background is excluded. It would show as 30-76 mm of disagreement (.39 x (1 − e^−.08) = 30 mm; .99 x (1 − e^−.08) = 76 mm), more than any of these bounds.
- **CANNOT SAY:** anything else, including object regions only, aligned errors only, or every reported error at 8% of range or more.

**Coverage labels on a RULED OUT** (added after review A, B1 and M6). Each is printed with the mark.
- *Per-scene coverage.* A truth error confined to the two offset-carrying scenes is diluted in a table that pools all scenes. A .08 error in 2 of 7 equal scenes gives 2/7 x (30-76 mm) = 9-22 mm pooled, under the 25 mm bar.
  - The RULED OUT covers a two-scene error only in one of two cases:
    - (a) The error is reported per scene for both offset-carrying scenes (step 0 (ii) maps the scenes).
    - (b) It is pooled but passes the bar corrected for dilution: MAE < 25·f mm, or RMSE < 25·√f mm, where f is the share of the pooled frames from the two scenes. With f = 2/7 that is 7.1 mm and 13.4 mm. A signed bias does not count here: it can cancel across scenes (v2 check S0-DILUTE).
  - Otherwise it is labelled "RULED OUT for a common error only; a two-scene error not covered".
- *Region* (v2 check S0-DILUTE). A whole-frame figure covers a truth error confined to the table or background only if MAE < 25·(1 − o) mm, where o is the share of object pixels (stated, or bounded by the source). Otherwise it is labelled "a table/background-only error not covered".
- *Benchmark camera.* The label is "the benchmark camera covered" only if the comparison involves the benchmark camera's own GT: sensor depth registered into the benchmark camera, or GT rendered for it. Otherwise it is "meshes and placement only".
  - An error in the benchmark camera's own extrinsic along its axis (τ) gives GT = z − τ for that camera only. Reaching .08 needs τ >= 3.0 cm at .39 m.
- *The copy.* RULED OUT covers the makers' rendered GT. It covers MoGe's copy (`monocular-geometry-evaluation`, 1856x832) only as far as step 0 (ii) ties that copy to the same GT without a stated re-scaling. A conversion error made when the copy was built is not seen by the makers' tables in any case (C4, section 7).
- *Size.* RULED OUT excludes a truth error of .08 or more. That is about a third to a half of HAMMER's offset with K (+.17 to +.26). An error under .08 is not excluded (added after review A, M7). RESULT.md words it so: "no truth error of .08 or more".

**Stop rule.** The brief says: if step 0 reads RULED OUT, X28 stops after step 1, with no download.
- Departs (approved by the lead, C5): if the RULED OUT is labelled "common error only", and step 1 shows the offset concentrated in two scenes (PER-SCENE criteria met, or a 2nd-3rd gap of c_j of at least .1), step 0 counts as CANNOT SAY for the two-scene hypothesis. Step 2 may then run on those scenes, after the lead's OK for the download.

## 2. Step 1, CPU, no download (a pointer, not a paper verdict)
### 2.1 Inputs and input checks
- **Records:** `research_autonomy/results/x22/records.jsonl.gz`, sha256 `ea51f211e1df9ee66736a1b2a53c665c96d680c0e442d9f4a79bbc7cefa2277d` (results/x22/SHA256.txt; commit 9063825).
  - It is read from a byte-identical copy in the session's scratch folder. The uncommitted per-model `*.jsonl` beside it are never read.
  - Rows used: frame W; models `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2` (not `moge2_normal`); camera K for the marks and U for the descriptions.
  - Field `e` = median over measured pixels of ln(predicted / true depth); positive = too far.
- **z_med** per photo, from `code/step1_zmed.py` on iLab (`/common/users/$USER/vo`, its own environment `env/`).
  - It reads the stored truth of the whole photo exactly as X22 read it: `EvalDataLoaderPipeline._load_instance` of the pinned MoGe loader, truth = depth where `depth_mask` and finite, else 0.
  - The map is checked by `require_saved(d, photo height x width)` (DEPTH_GUARD). Then z_med = median of d over pixels with d > 0, in metres.
  - Sets: HAMMER (775), NYUv2 (654), iBims-1 (100), with the photos and places of `code/x22/list.json`.
  - x = ln z_med.
- **Checks before any e is used** (added after review B, P3 and P11). If any fails, the run stops, as a program or input error recorded in RESULT.md.
  - All input hashes, including the PMCN and DIMED files, are checked first.
  - For every frame-W row of the three sets (5 models, K and U), z_med's `n_valid` must equal X22's `n_truth`, and the places must agree.
  - There must be exactly 3,875 HAMMER frame-W rows per camera, with no duplicate.
  - Every e of the 15,290 rows used (three sets, five models, K and U) must be finite (v2 check P6).
  - A stop prints its traceback into `step1.out.txt`.
  - A photo with no positive truth stops `step1_zmed.py` (BadDepth).
- **Order** (added, m7 and P1):
  1. Hashes.
  2. The parts that use z_med alone: C3(a), D6, the naked pairing check, the cross-set gate.
  3. Only then are the records read.
- Every output line is printed and appended to `step1.out.txt` at once.

### 2.2 Quantities (per model m, camera K, frame W; scene j = 1..7 with n_j photos)
- **Scene mean** ē_mj = mean over the scene's photos. **Grand mean** ē_m = mean over the 7 scenes (places equal).
- **Variances:** between B_m = (1/7) Σ_j (ē_mj − ē_m)²; within W_m = (1/7) Σ_j (1/n_j) Σ_i (e_mij − ē_mj)². B_m + W_m is the places-equal variance of e around ē_m. Both are printed per model (added, P7).
- **Between-scene share** S_m = B_m / (B_m + W_m), and **S = median of S_m over the five models** (added: the brief names one share; the median of the five is that one number).
- **Within-scene slope** b_m: weighted least squares of e on x, with one intercept per scene and weights 1/n_j (added: places equal, as X22).
  - b_m = Σ_j Sxy_mj / Σ_j Sxx_j, with Sxy_mj = (1/n_j) Σ_i (x_ij − x̄_j)(e_mij − ē_mj) and Sxx_j = (1/n_j) Σ_i (x_ij − x̄_j)².
  - Unit: ln error per unit of ln depth.
- **Interval of b_m** (the one the mark uses): scene-cluster bootstrap, 10,000 draws of 7 scenes with replacement, seed 20261225, percentile 2.5 and 97.5.
  - One numpy `default_rng` generator; the draws are shared by the five models and by every plant.
  - A draw with multiplicities c_j gives Σ c_j Sxy_mj / Σ c_j Sxx_j.
  - Also printed per model: the exact interval from all 7^7 = 823,543 ordered draws, and the leave-one-scene-out (LOSO) range.
  - A slope that counts toward "4 of 5" is printed **fragile** next to the mark if its interval loses its side when one scene is left out. Fragile is only a label (changed after review A m1 and B P9: exact and Monte Carlo intervals differ only by draw noise).
- **Scene-offset agreement** r = median over the 10 pairs of models of the Pearson correlation of their 7 scene means ē_mj (K).
- **Offset-carrying scenes.**
  - For each scene, c_j = median over the five models of ē_mj (K). The two scenes with the largest c_j carry the offset.
  - Printed with all seven c_j, the gap between the 2nd and 3rd, and the decomposition of each model's set mean into 2/7 x (carrying) + 5/7 x (others) (added, m4).
  - Step 2's per-scene branch uses them only if the PER-SCENE criteria are met or the gap is at least .1 (added, m4).
  - Expected (not blind): scene5 and scene10.

### 2.3 Marks (step 1)
- **PER-SCENE:** S >= .7 and r >= .9.
- **DISTANCE:** the bootstrap interval of b_m excludes 0 with the same sign in at least 4 of 5 models, and S <= .4.
- **OPEN:** neither.

**What the marks can and cannot say** (added after review A, M2 and M3).
- PER-SCENE says the offset sits in some scenes and all five models share it there. It cannot tell an error of the truth in those scenes from scene content that misleads all models alike.
- DISTANCE cannot separate a near-range bias of the models from an additive truth offset. An offset of δ metres gives e ≈ δ/z and a slope b ≈ −ē. So the brief's "step 1's DISTANCE mark names [the model side]" does not hold as written (C7).
- With the scene means already seen (MoGe-2's B ≈ .0246), DISTANCE needs W >= 1.5 B ≈ .037, a within-scene sd of at least .19. **DISTANCE is practically out of reach on these data.** The SLOPE description (2.5) reads the slope without the S condition.

**How the controls gate the marks.** This departs from the brief; approved by the lead (C6).
- The brief has two rules that disagree here: "If a positive control fails, step 1 gives a description and no mark" (Step 1), and "A failed positive control voids only the verdict it protects" (Stop rules).
- These rules follow the second, read as in PA1. A positive control (a plant that must be found) protects the negative reading, "that effect is not there". A null control protects a positive reading.
- So:
  - PER-SCENE criteria met → **PER-SCENE**, whatever C1 says. C1 is printed beside it, with the data's own B_m against the plant's .0184.
  - DISTANCE criteria met and its null N2 holds (at most 10 of 200 nulls read DISTANCE) → **DISTANCE**. If N2 fails: "no mark (DISTANCE criteria met, but its null read DISTANCE too often)".
  - Neither met → **OPEN** only if both powers pass (C1, and C2 for DISTANCE). Otherwise "no mark, description only", naming the failed control.
- The brief's literal rule (any failed positive control gives no mark) is printed beside it.
  - Because C2 now runs on the real scene means (2.4), the literal rule will almost surely give "no mark", which is why C6 matters.
- The code prints both lines; the lead approved the gating above (C6), so the literal line is a description.

### 2.4 Controls (step 1)
200 plants each. Each plant adds a shift to e of all five models alike, as an error of the truth would: a truth error moves every model's e by the same amount.
- **C1, the power for PER-SCENE, seed 28001.**
  - Background without a shared scene offset: e⁰_mij = e_mij − (c̄_j − c̄), where c̄_j = mean over the five models of ē_mj and c̄ = mean of c̄_j over scenes. This keeps each model's own scene deviations and all within-scene variation (added: a background, because a plant on data that already read PER-SCENE could not fail).
  - Each plant draws 2 distinct scenes uniformly and adds +.3 to every photo of those scenes, all five models. A plant reads PER-SCENE if S >= .7 and r >= .9.
  - **It passes if at least 160 of 200 plants read PER-SCENE.**
  - What it really tests: the plant's B is .0184 for every pair of scenes. So C1 is close to a threshold: it passes when the five W_m are at most about .43 x (.0184 + the background's B), about .008 (reviews A M1, B P7). W_m and B_m are printed.
  - Also printed:
    - The background alone. It cannot read PER-SCENE in practice: the five models' deviations sum to 0, so its r is near −.25. It is not part of the pass rule (changed, M1).
    - The brief's literal plant on the real data, as a description.
- **The split used by C2 and N2** (v2 check P1, P2). Per model and scene: e = ē_j + b_m (x − x̄_j) + D + V + U.
  - D is the scene's own structured slope, minus the common slope b_m (x − x̄_j). It combines a between-recording slope bb_j (on the recording means, weighted by their photo counts) and a within-recording slope bw_j.
  - V is the recording means, net of the between-recording line.
  - U is the within-recording residuals, net of the within-recording line.
  - With one recording in a scene (scene4), bb_j = 0. A scene's slopes are 0 if x does not vary there.
  - Why: a shift inside a recording keeps its mean. Recordings sit at different mean distances, so a recording offset would otherwise become a slope that survives every shift. The checker's made-up data showed C2 recovering −.07 to −.23 for −.15, and N2 reading SLOPE up to 48 of 200 with no slope at all.
- **C2, the power for DISTANCE and SLOPE, seed 28002.**
  - Background: ē_j + D + V + shift(U). The common slope is removed; the real scene means, each scene's own slope deviation and the recording offsets are kept.
    - Departs from version 1, where the scene means were removed. With them removed, C2 never tested the S half of DISTANCE (review A, M3; its checker found C2 passing 200 of 200 while DISTANCE was unreachable). Planting on the real scene means is the brief's literal C2.
    - Keeping D also keeps the real spread of slopes between scenes, which widens the 7-scene interval (v2 check P1).
  - Each plant shifts U by a random circular shift along each robot path (photos in frame order; the same for all five models).
    - A with-objects recording and its naked twin share the shift, because their frame lists are identical (added after review B, P2).
  - Then +.15 x (ln 1 m − x_ij) is added to every photo, all five models: a near-range bias of .15 more "too far" per unit of ln depth nearer.
  - **C2-DISTANCE passes if at least 160 of 200 plants read DISTANCE. C2-SLOPE passes if at least 160 of 200 read SLOPE** (added: SLOPE is the new description).
  - Also printed: the median recovered b_m (expected −.15), the plants' median S, and the mean common slope of the unplanted background over the shifts (expected 0).
- **N2, the null for DISTANCE and SLOPE, seed 28006** (added after review A, M3 and its checker's note on m1: with 7 scenes the percentile bootstrap is anti-conservative when the models share scene-specific slopes).
  - Background: ē_j + V + s_j·D + shift(U). s_j is a random sign per scene, the same for all models; U is shifted as in C2.
  - This gives a common slope of 0, with the scenes' real spread of slopes, the recording offsets and the noise. There are only 2^7 = 128 sign patterns.
  - A reading (DISTANCE, SLOPE) is void if more than 10 of 200 nulls read it. The mean slope of the nulls is printed.
  - What it checks (v2 check): the false-alarm rate of the reading on data like these, not whether this particular reading is a false alarm. With a true rate of 5%, chance alone takes N2 above 10 of 200 about 4 times in 10, so a void near the bar says little.
- **C3, mechanics** (cannot fail for correct code).
  - (a) On iLab, for every photo, z_med of 1.10 x truth must equal 1.10 x z_med: |ln ratio − .0953102| < 1e-6.
  - (b) On the Mac, everything in 2.2 is recomputed with e − ln 1.1 and x + ln 1.1.
    - Every scene mean must move by exactly −.0953 (|difference| < 1e-9); S_m, b_m and r must be unchanged (< 1e-9), and so must the readings.
    - Because e is a median of ln(pred/true), truth x 1.10 shifts every e by exactly −ln 1.1. With no stored predictions, this is the brief's check made exact.
  - If C3(a) or C3(b) fails, the mark is withheld: the program has an error. Fix it, record the repeat in RESULT.md, and run again (v2 check P5).

### 2.5 Descriptions in step 1 (no mark; fixed here so that none is picked after seeing)
- **SLOPE.** The bootstrap interval of b_m excludes 0 with the same sign in at least 4 of 5 models, without the S condition.
  - As in C6: when met, it reads if its null N2 holds (at most 10 of 200), and is void otherwise. When not met, the line says whether C2-SLOPE (its power) passed; if it failed, "not met" is "not powered" (v2 check P4).
  - It cannot say which side the slope comes from: the model side, or an additive truth offset.
- **D1.** Per scene: photos, z_med (median, 5th and 95th percentile), the five models' ē_mj and c_j. For K and for U (added after review B, P10: U per model too).
- **D2.** Camera U: S, B_m, W_m, b_m with intervals, r.
- **D3.** Scene offsets net of distance: a_mj = ē_mj − b_m x̄_j; share Var(a_mj)/(Var(a_mj) + residual within variance), median over models.
- **D4.** Between scenes: least-squares slope of the 7 ē_mj on the 7 x̄_j, per model, next to b_m.
- **D5.** Naked against with-objects.
  - For each with-objects photo with a naked partner (same scene, path and frame number): d = e(with objects) − e(naked), K and U.
  - Mean of d per scene, then over the 6 scenes that have pairs (places equal). Interval: 10,000 draws of those 6 scenes, seed 28004 (added: RULES version 1 named the wrong draws, P8).
  - Also printed (added after review A, m2): scene means from naked photos only and from with-objects photos only, and per scene the median ln z_med(with) − ln z_med(naked). Before any e, a pairing check prints the spread of that difference.
  - Limit: the median pixel of a with-objects photo is mostly table or background too, so a table error enters both photos and d ≈ 0 under both hypotheses. D5 can only show a response of the models to the objects.
- **D6.** PNG metadata of HAMMER's `depth.png`, per scene (added after review B P6 and review A m3: near and far are per image).
  - Number of distinct `near` and `far` values, with their min, median and max.
  - The `unit` values with counts.
  - Scenes whose set of unit values differs from the most common one are named. This is the cheapest pointer to a conversion difference in the copy (C4).
- **D7.** LOSO: S, r, the slopes and the mark with each scene left out. Draws: 10,000 draws of 6 scenes, seed 20261225, drawn once and shared by the seven cases.
- **D8** (added 2026-12-24 about 23:30 EST, after the team lead's premise correction, before any run). The 25 published true-camera runs on HAMMER.
  - Runs: the 23 `_withK` runs, plus `metric3d_v2` and `metricanything_depthmap`, which DIMED has only with the true camera (code/x4_constant.py l.20 HAD_CAMERA; A2 audit L05).
  - Source: `research_autonomy/results/dimed_errors/errors_44runs.npz` (sha256 3a4c1fb5…ce04e). These are the loader's CUT photos, another feeding than X22's W.
  - Per run: the places-equal mean, the 7 scene means, and the **lift** = mean of the two offset-carrying scenes minus the mean of the other five. The lift's 95% interval comes from 10,000 draws of recordings within each scene (seed 28005).
  - Also printed: runs too far on average, runs with a lift above 0, the smallest lift and its run, and, for the two runs without the suffix, the correlation of their scene means with the median of the five X22 models' `_withK` scene means.
  - Reading (fixed now; a description, no mark):
    - A truth error confined to the two scenes adds the same T to every run's lift. A uniform error leaves every lift unchanged and moves every mean alike.
    - If no run's own lift is below 0, T is at most the smallest lift.
    - A run that reads HAMMER from the near side on average still carries T in its lift, so its lift is the sharpest contrast.
- **D9.** Rigid-offset signature (added after review A, M2).
  - For each model and scene: the scene's own slope b_mj (all photos, and naked photos only).
  - In each carrying scene: ρ_mj = −(b_mj − median of the other five scenes' b) / (c_mj − median of the other five scenes' c), with its leave-one-recording-out range.
  - Physics, written before the run:
    - If a table or background in that scene sits Δ too near along its normal, its depth is scaled by (1 − Δ/d⊥) in each photo. Then e = −ln(1 − Δ/d⊥), and within the scene de/dln z ≈ −(e^e − 1). For the excess seen (.3 to .4) that is ρ ≈ 1.2.
    - An error that is a constant ratio within the scene (a scale error of the truth or of the model) gives ρ ≈ 0.
  - Reading (computed and printed; v2 check P3):
    - ρ >= .5 in both carrying scenes for at least 4 of 5 models: "rigid-offset signature", a depth offset constant in metres within the scene. That points to a misplaced table or background, or another additive cause.
    - ρ <= .2 in both, for at least 4 of 5: "scale-like".
    - Otherwise: "unclear".
  - Limits: z_med stands in for d⊥, and a model that errs more at close range in those scenes would also make ρ > 0.
- **D10.** Within-scene slope with one intercept per recording (29), places equal, with the 10,000-draw scene bootstrap (added after review B, P15: twins sit at different z_med).

### 2.6 Gated cross-set description (no mark)
- First, from z_med alone, before the records are read: per set (NYUv2, iBims-1, HAMMER), the number of photos and of places with z_med in [0.7, 1.2] m (both ends included). Places come from the place field of `list.json`.
- **Gate:** if NYUv2 and iBims-1 together have fewer than 30 photos, or these come from fewer than 8 places, print "cannot be read" and stop this description. The bin is never widened.
- Otherwise, for K and frame W, for each of the five models (all eligible: TB1's table excludes none of them on NYUv2 or iBims-1):
  - Δ_m = (places-equal mean of e over HAMMER's in-bin photos) − (places-equal mean over NYUv2 and iBims-1 in-bin photos, their places pooled).
  - Interval: 10,000 draws, with HAMMER's in-bin scenes and the other in-bin places resampled separately, seed 28003.
  - Printed for all 7 scenes and for HAMMER's 5 scenes that do not carry the offset (added, m4). U is printed beside it.
- **TransCG and T-LESS** (another protocol, another loader; a description).
  - Source: stored PMCN per-frame records of plain MoGe-2 ViT-L (weights 280741fd…, normal head dropped, 1,800 tokens) given the true focal. Column `log_bias` = median over up to 24,000 pixels of ln(pred/gt) (research_pmcn/continuation/run.py l.120-126; positive = too far). All files committed in 45be3fd.
  - Files:
    - `research_pmcn/continuation/runs/H62-ee73379c4a13da7e/per_frame.csv` (sha256 67925d6b…5773): split `TLESS` (20 frames, 10 groups) and split `TransCG` (12 frames, 6 groups), arm `known_focal`, beside arm `baseline` (no camera, same forward pass). Short side 256 px.
    - `research_pmcn/continuation/runs/H61-02ef0a036cae0029/per_frame.csv` (sha256 0768420f…aebba268d10bd): split `TransCG_full_true_label`, arm `known_K`, beside `baseline`. Short side 384 px.
  - Not used: H44 (the same 20 T-LESS frames as H62, not independent), H33/H36/H39/H40/H55 (ViT-B), S12 (no TransCG or T-LESS). A search agent found these; the session checked the arms and hashes.
  - Printed per file and split: frames, groups, mean and median of `log_bias`, and frames above 0, with and without the camera. Only the frame counts are known before the run.

### 2.7 Step 1 output
The mark (or "no mark"), both gating lines, the controls, the two offset-carrying scenes and whether step 2 may use them per scene, SLOPE, D1-D10, and the cross-set description. These go to the team lead with step 0's mark.

## 3. Step 2, the deciding step
It runs only if step 0 reads CANNOT SAY (or, with C5, CANNOT SAY for the two-scene hypothesis), and only with the team lead's written OK for the download. CPU only. The reference is chosen by what step 0 finds, in this order.

### 3.1 2a: robot or camera poses in metres
- **Pairs.** X16's usable HAMMER pairs (`results/x16/hammer.jsonl` on iLab, sha256 e0662e65e99d447ee018cbeca7218b8a93c5842c576135329c3fe19340b7d0d5; 342 usable of 1,463).
  - Matches, the depth check of A and the camera are exactly as in `code/x16/hammer_lens.py` (its sha256 9d5b55dc…59db3 is pinned and asserted): SIFT 6000, ratio .75 both ways, MAGSAC fundamental 2 px, 3x3 depth within 2%, at the file focal.
  - hammer_lens.load's equal-shape check on each truth map stands in for require_saved here (same effect).
  - The program refuses to run without the commit of these rules (X28_COMMIT). It prints the sha256 of a manifest of every HAMMER file it reads (depth.png, image.jpg, meta.json).
  - Every record carries its run: "main", "focal" or "desc".
- **Estimand.**
  - Lift A's matches with the GT depth, then solve B's pose by EPnP RANSAC (4 px, 300 iterations, seed 7) and LM refinement, as X16. |t_PnP| = distance between the two camera centres in metres of the GT.
  - |t_robot| = the same distance from the release's poses (with the hand-eye or camera calibration the release gives). Only pairs with |t_robot| >= 2 cm.
  - ln s_pair = ln(|t_PnP| / |t_robot|). Per scene: the median of ln s_pair.
- **Independence of the poses** (added after review A, M5). A 2a reading counts only if |t_robot| comes from robot kinematics plus hand-eye, with no refinement against the meshes, the GT, markers in the scan frame, or sensor depth.
  - Poses refined that way share the GT's scale, which would give ln s ≈ 0 by construction.
  - If the source does not say, the reading is labelled "may share the GT's scale", and its AGREE does not count (it reads CANNOT SAY). A follow-up question goes to the lookups chat through the lead (C8).
  - The amendment that adds the pose reader also adds a check of the reader's units, written with it.
- **Subsets.** Three per pair, PnP solved on each separately:
  - all matches;
  - dominant-plane points (RANSAC plane on A's lifted matches, inliers within 1 cm, 1,000 iterations, seed 7; at least 12 points);
  - off-plane points (more than 2 cm from that plane; at least 12 points).
  - Per pair, these are printed: the plane's share of matches, its distance from the camera, and the angle between its normal and the camera axis.
- **Readings.**
  - "Global" = all matches.
  - "Table" = dominant-plane points, only in pairs whose plane normal lies within 30° of the scene's median plane normal (added after review B, P13). This guards against a wall or a box face being taken for the table.
    - The normals are compared in the world frame when the release gives camera rotations, and in camera A's frame otherwise (v2 check S2-30DEG).
    - Each scene's median angle is printed.
  - The off-plane subset is a description (departs: the brief named the off-plane points as a computation; C11).
- **Size of the threshold** (added, m6). A rigid table shift Δ along its normal gives ln s ≈ −Δ/d⊥. So −.08 is a placement error of about 3.1 cm at d⊥ = .4 m and 6.2 cm at .8 m.
- **Focal length** (added after review B P5; wording corrected after the v2 check, S2-FOCAL).
  - X16's per-scene focal is +.00 to +.02 off the file, on a .02 grid. Lifting at the file focal adds a bias of 0 to +ε to ln s, for sideways motion only.
  - If the ruler is right, this pushes the medians toward AGREE's +.03 edge. If the truth is too near, it pulls a reading slightly toward 0. The forward-backward check cannot see it, because it cancels there.
  - Description: the run repeated with each scene's median X16 focal (the median `ln` of its usable pairs), for scenes whose median is not +.00. For the others the main run is the same.
- **Further descriptions** (added):
  - the same on the X16 pairs that were not usable for focal but have at least 60 matches with depth (run "desc");
  - naked pairs apart from with-objects pairs (all matches). The naked pairs read the hand-placed table and background directly (B P14);
  - per scene, the explained share −median ln s_j / c_j (A M7).
- **The pose reader.** The reader of the release's pose files is written after the files are known and before any pose is compared with a PnP result. A fresh agent reviews it, and it is committed first (an amendment; the marks below do not change). Every other part of run mode is written and tested now, with a made-up pose reader (v2 check S2-RUN).

### 3.2 2b: independent sensor depth registered to the benchmark camera
- **Per frame:** the median over table and background pixels of ln(GT / sensor). It excludes the makers' object masks, transparent and specular regions, and pixels without sensor depth.
- **Per scene:** the median over frames. Only frames that map to the benchmark's photos (step 0 (ii)) are used.
  - Departs: the brief says the median over pixels per scene. A median of per-frame medians keeps frames equal (C11).
- The sensor must be independent in the sense of section 1.
- **Its own precision** (v2 check S2-2B): SE_j = 1.2533 x 1.4826 x MAD(per-frame values) / √(n_frames / 5). Neighbouring frames are not independent; 5 is the assumed block length. The code takes the block as an argument (block = 5 for 2b, 1 for 2a).
  - 2b is not gated by the PnP forward-backward check, which does not measure it.
- A scene is read with at least 20 frames.
- 2b fetches only three scenes (3.5), so it is always read in the two-scene mode of 3.3.
- A TOO NEAR from 2b needs two independent references that agree (two sensors, or poses plus one sensor), each reading TOO NEAR on its own.
- Its reader is written after the files are known, in the same amendment as the pose reader.

### 3.3 Marks (frozen now, before any pose or sensor file is opened)
These apply to each reading (2a global, 2a table, 2b per sensor), with ln s = the per-scene estimand. The carrying scenes must be exactly two.
- **Floor** (the brief's reading, "fewer than 20 usable pairs in at least 4 scenes"; the v2 check S2-FLOOR). A scene is read only with at least 20 usable pairs (2b: frames). With fewer than 4 scenes read, the reading is CANNOT SAY (floor).
- **Precision gate** (added after reviews A M4 and B P4; per reading after the v2 check S2-SE). For each reading and scene:
  - SE_j = 1.2533 x 1.4826 x MAD / √n, computed from the forward-backward values ln(|t_AB|/|t_BA|) of the same pairs and the same subset that enter that reading's median.
  - A scene counts for AGREE only if SE_j <= .015, and for TOO NEAR only if SE_j <= .03.
  - This is a floor for the PnP noise, not the whole error of ln s: the robot's and the hand-eye's own errors are not in it, and pairs along a path are not independent.
- **AGREE:** |median ln s| <= .03 in at least 5 of the precise scenes, including both offset-carrying scenes of step 1.
- **TOO NEAR:** median ln s <= −.08 in at least 4 scenes (precise for TOO NEAR). Or the same in both offset-carrying scenes, labelled "per-scene". The per-scene branch is used only if step 1 allows it (2.2).
- **Two-scene mode** (C5, or 2b with its three fetched scenes; v2 check S2-2B). There is no 4-scene floor; each fetched scene needs at least 20 values, and the fetched scenes are named to the program (a fetched scene with fewer values is unread and blocks AGREE; re-check S2-TWO-SCENE-UNREAD).
  - "TOO NEAR (per-scene)" if both carrying scenes read <= −.08 (precise for TOO NEAR).
  - "AGREE (fetched scenes only)" if every fetched scene, the carrying scenes included, reads within ±.03 (precise for AGREE). It is weaker than AGREE and says so.
- **CANNOT SAY:** anything else.
  - If the median ln s is +.08 or more in at least 4 scenes (2 in the two-scene mode), it is printed as "TOO FAR" (a description; added, m6).
- **Step 2's mark** (code: `step2_mark`):
  - The 2a readings are void if the forward-backward check fails (3.4). A 2a AGREE does not count if the poses may share the truth's scale.
  - TOO NEAR if a 2a reading (global or table) reads TOO NEAR, or 2b meets its two-reference rule. It is named: which reading, which reference, and per-scene or not.
  - AGREE if every reading that was run reads AGREE ("fetched scenes only" if one of them does).
  - Otherwise CANNOT SAY.
  - The off-plane description never enters the mark.
- **Words for RESULT.md** (added, M7): the measured ln s and the explained share are given next to the mark. Whether the brief's consequences of TOO NEAR apply in full is the leads' call (C10).

### 3.4 Controls (step 2)
- **Must pass first: the forward-backward consistency check** (added after reviews A M4 and B P4; described after the v2 check S2-FB).
  - For every pair, also solve A's pose from B's GT at B's matched pixels (B's own 3x3 depth check): |t_BA|. A global truth scale cancels in ln(|t_AB|/|t_BA|).
  - The check passes if that median is within ±.02, with at least 5 pairs, in at least 5 of 7 scenes. If not, the 2a readings are void.
  - It can fail through noise, too few pairs, or truth that disagrees from frame to frame. It cannot fail on the pose side (reader units, hand-eye, timing). That is why the amendment adds a unit check of the reader.
  - The plant "A's depth x .90" read against |t_BA| is printed. It equals the forward-backward value plus ln .9, by construction.
  - It runs without poses, before any pose is read, and it gives the precision of 3.3.
- **Mechanics** (cannot fail for correct code; the brief's plant). Plant s = .90 on A's depth at the matched pixels, after X16's depth check on the unplanted truth:
  - all pixels, read by all matches;
  - table pixels only, read by the table subset.
  - Reference: the same pair on the unplanted truth. This departs from the brief's reference, |t_robot| (C11); against the robot, the control would mix in the truth's own error.
  - The brief's 80% line is printed for each: the number of the 342 usable pairs within −.105 ± .02. A pair without a value counts as a miss.
  - Also printed: the table plant read by all matches (how a table-only error shows in the global reading).
- **Negative:** ETH3D's non-locked control pairs from X16 with ETH3D's own metric poses, if those poses are in data/moge_eval. They are not (meta.json holds intrinsics only; checked 2026-12-24). So a TOO NEAR is reported "without negative control", and the lead decides.

### 3.5 Download rule (brief, unchanged)
- Before fetching anything, state the per-scene sizes found in step 0.
- Fetch only what decides the question:
  - poses for all 7 scenes, if they total 100 MB or less;
  - sensor depth only for the two offset-carrying scenes and one low-offset scene, at most 4 GB in total.
- Use a byte-capped fetch script that stops at the cap. Record sha256 and sizes in DOWNLOADS.md. Keep the data on iLab, in a new X28 folder outside the repo.
- A click-through licence, a registration or a login stops X28: ask the team lead.
- Never delete what was fetched.

### 3.6 Fallback (only if neither poses nor sensor depth can be had)
- A PnP table-vs-object split without poses. Objects are pixels at least 1 cm nearer than in the naked photo of the same robot pose (the benchmark has 14 naked recordings).
- The same controls apply.
- It can only say "table vs objects", never anything global, and it is a last resort (brief).

## 4. Forecast (NOT blind: X22's per-scene means of MoGe-2 with K and all five set means were seen before writing it; version 2 makes it fit the gating, review A m8)
- **Step 0:** RULED OUT 40% (of which "common error only" 30 of the 40), CANNOT SAY 60%.
- **Step 1, by the gating of 2.3:**
  - PER-SCENE 70%, "no mark" 25%, OPEN 3%, DISTANCE 2%.
  - By the brief's literal rule: "no mark" 95% (C2-DISTANCE on the real scene means almost surely fails).
  - Offset-carrying scenes scene5 and scene10: 90%.
  - C1 passes: 60%. The data meet PER-SCENE while C1 fails (the window W ≈ .008-.0106): 15%. C2-SLOPE passes: 60%. N2 holds for SLOPE: 85%.
- **Slope:** negative in at least 4 of 5 models: 55%. SLOPE description met and readable: 25%.
- **D9:** "rigid-offset signature" 20%, "scale-like" 45%, "unclear" 35%.
- **D8:** the smallest lift of the 25 runs is above .2: 70%.
- **Gate of the cross-set description:** "cannot be read" 70%.
- **D5:** |d| under .03 on average: 60%.
- **Step 2, if it runs:**
  - The forward-backward control passes: 75%.
  - AGREE 40%, CANNOT SAY 45%, TOO NEAR 15%.

## 5. Budget, stops, writing
- **The brief's budget:**
  - 0 GPU h;
  - iLab CPU at most 4 h (step 1 at most 1 h), at most 8 processes (step 1 uses 4, under `nice`);
  - Mac CPU at most .5 h, with `~/.venvs/orin/bin/python -I` and `OMP_NUM_THREADS=1 nice -n 15`;
  - downloads only in step 2, at most 4 GB, after the lead's written OK;
  - repo outputs at most 20 MB.
- **iLab host:** ilab1, the only host of the login.
  - It is a shared login machine, never idle: 64 cores, load 44 at 23:04 EST with 42 users. Slurm is full with X25's jobs.
  - Step 1 runs there under `nice -n 15` with 4 processes, after `uptime` shows a load under 56 (added; the brief's "idle" cannot be met on this host).
- **Runs and stops** (with C5 if approved):
  - One run per step. A repeat happens only for a program error and is recorded in RESULT.md.
  - If step 0 reads RULED OUT: stop after step 1.
  - If step 0's answer is not back by 2026-12-25 12:00 EST: run step 1 and report; step 2 waits.
  - Hard stop: 2026-12-25 18:00 EST.
- **Writes:** only `research_autonomy/experiments/X28_hammer_ruler/` and `/common/users/$USER/x28/` on iLab, plus the team lead's ideas inbox file `team_lead/inbox/ideas/IDEAS_x28.md` at the lead's own request (2026-12-24 about 23:40 EST). Commit only this experiment's folder.
- **Blind recount** (brief 7): fresh agents get RULES.md and the raw inputs (records copy, z_med file, list.json, the DIMED and PMCN files), but not X28's output or code. They recompute every mark, control count and value. Every mark must agree, and values must agree within .01.
  - Control counts out of 200 may differ by draw noise if a recounter draws differently. Recounters use the seeds and draw order stated here; otherwise the counts must agree within 10 of 200 and on the same side of each pass line.

## 6. Files
- `code/step1_zmed.py` (iLab): z_med of HAMMER, NYUv2 and iBims-1; C3(a); PNG metadata; n_valid. It prints the sha256 of every input file and of itself, and the commit given to it.
- `code/step1_join.py` (Mac): sections 2.1-2.6. It prints the sha256 of its inputs and the git HEAD, and streams to `step1.out.txt`.
- `code/step2_pnp.py` (iLab): sections 3.1, 3.3 and 3.4. Mode `control` (pose-free) is ready. Mode `run` needs the pose-reader amendment.
- `code/test_step1.py` and `code/test_step2.py` (iLab, OpenCV): made-up data only. They show:
  - that each mark can be read;
  - that C1, C2-SLOPE and the forward-backward control can fail;
  - that the gate can close;
  - the precision gate and every step-2 mark, and the run summary on made-up pose results.
- Outputs: `step1_zmed.jsonl`, `step1_zmed.out.txt`, `step1.out.txt`; for step 2, `step2_control.out.txt`, `step2.out.txt` and `DOWNLOADS.md`.
- Tests run before the commit pass. A smoke test of `step1_zmed.py` read 3 photos (one per set) and printed only sizes and whether values exist; no z_med value was printed.

## 7. Points for the team lead (sent with the request for the commit OK)
**Team lead's answer (2026-12-24 about 23:55 EST, verbatim in part): "YES to both departures."**
- C5 APPROVED. A pooled table rules out only a common error; it is labelled "common error only" unless per scene or under the dilution-corrected bar. If step 1 shows the scene5/scene10 concentration, step 0 counts as CANNOT SAY for the two-scene hypothesis, and step 2 may be requested for those scenes. Step 2 still needs the lead's written download yes, with sizes: "start from the zip's central directory by byte range, never the 170 GB whole".
- C6 APPROVED. Power controls protect negative readings only; the brief's literal mark is printed beside it.
- C7-C10 and D8 noted. C10's sentence ("even a −.08 truth error explains only a third to a half of the +.17 to +.26 offset, so the models carry most of it either way") stays in RESULT.md whatever the marks say.
- The commit is approved once the final code check passes (this folder by path, no push).
- **C4.** A RULED OUT in step 0 rules out a scale error of the makers' GT, not a conversion error in MoGe's copy. Only 2a (poses against the copy's depth) sees both. D6 (PNG metadata per scene) is the cheap pointer. The lead decides whether a copy error is worth the step-2 download even after a RULED OUT.
- **C5 (departs, needs the OK).** If step 0's RULED OUT is "common error only", and step 1 shows the two-scene concentration, step 0 counts as CANNOT SAY for the two-scene hypothesis, and step 2 may run on those scenes. Without this, the brief's main per-scene hypothesis could be stopped by a pooled table that cannot see it (review A, B1, a blocker confirmed by its checker).
- **C6 (departs, needs the OK).** The gating in 2.3. A failed power control voids only negative readings (OPEN); a positive reading (PER-SCENE, or DISTANCE with its null) stands. Under the brief's literal rule, step 1 would almost surely give "no mark", because C2 on the real scene means cannot read DISTANCE. Both lines are printed.
- **C7.** The brief's "What it means" line, "step 1's DISTANCE mark names [the model-side explanation]", does not hold. DISTANCE cannot separate a model near-range bias from an additive truth offset (b ≈ −ē), and on these data it is practically out of reach. D9 is the step-1 description that speaks to a misplaced table.
- **C8.** A follow-up question for the lookups chat, if step 2a may run: "How were the HAMMER release's per-frame camera poses obtained: robot kinematics plus hand-eye only, or refined against the scans, markers or sensor depth (ICP, bundle adjustment)? Quote the sentence." (Review A, M5.)
- **C9.** The makers' sensor tables probably compare each sensor with GT rendered for that sensor's own camera. They test the meshes and placement, not the benchmark camera's own extrinsic. A RULED OUT says which it covers (section 1).
- **C10.** A TOO NEAR at the threshold (−.08) explains only about a third to a half of HAMMER's offset with K. RESULT.md gives the measured ln s and the explained share. Whether HAMMER is then set aside in the paper is the leads' call.

- **C11 (departs in step 2; the lead's OK is asked with the download request, before step 2 runs).** All of these are labelled where they stand:
  - the precision gate (3.3), which can remove scenes from the brief's counts;
  - the two-scene mode (3.3);
  - the per-scene branch gated by step 1 (2.2);
  - the brief's plant kept as mechanics against the unplanted truth instead of |t_robot|, with its 80% line printed (3.4);
  - 2b's per-frame medians (3.2);
  - the off-plane points as a description (3.1);
  - a failed forward-backward check voids the 2a readings, in place of the brief's plant as the gate (3.4);
  - the 30° normal rule on the table reading (3.1);
  - a 2a AGREE that does not count when the poses may share the truth's scale (3.1).
  - If the lead declines any of them, the brief's literal rule applies. The program prints what is needed for both:
    - the brief's plant line against |t_robot| (the pairs with |ln s| <= .02, of the 342 usable pairs, with the 80% line);
    - the table reading without the 30° rule;
    - every count.

## 8. Reviews and answers
Two fresh reviewers worked under different lenses: A, scientific design; B, code correctness against these rules. Neither saw a result or the lookup answer. Each review was then checked by its own adversarial agent, who tried to refute every point (workflow wf_ed9fac56-497, 2026-12-24 about 23:15 to 23:40 EST). The checkers' verdicts are given in brackets. Every point is answered below.

**Review A (design): 1 blocker, 8 major, 8 minor.**
- B1, RULED OUT from a pooled table cannot see a two-scene truth error [real]. Taken. Coverage labels in section 1, and the stop-rule departure C5 for the lead.
- M1, C1 is a threshold on W, and a failed C1 voids a PER-SCENE whose own effect is larger than the plant [real]. Taken: the gating in 2.3 (C6), with W_m and B_m printed. The background-alone check is no longer part of C1's pass rule; it is printed as unable to fail.
- M2, the marks do not split truth from model; a misplaced table predicts within-scene slopes in the carrying scenes; an additive offset gives b ≈ −ē [real]. Taken: "what the marks can and cannot say" (2.3), D9 with its physics and reading written now, and C7 for the lead.
- M3, DISTANCE is practically out of reach, and C2 never tested its S half [real]. Taken: stated in 2.3. C2 now runs on the real scene means. SLOPE is added as a description, with C2-SLOPE as its power and N2 as its null.
- M4, step 2's plant cannot fail [real]. Taken: the forward-backward control (3.4) and the precision gate (3.3). The old plant is kept as mechanics, and the change of reference is labelled.
- M5, no independence rule for the poses [real]. Taken (3.1, C8).
- M6, sensor tables may not involve the benchmark camera's GT [real; a gross error is needed to matter]. Taken as a label (section 1, C9).
- M7, .08 is a third to a half of the offset [partly: TOO NEAR can lie far below −.08; setting a set aside for a known-wrong ruler is defensible]. Taken as the explained-share description, the wording of RULED OUT, and C10. The marks are unchanged.
- M8, departures not labelled [partly]. Taken: (a) S as the median and the 1/n_j weights; (b) C2's background; (c) the gating, put to the lead (C6); (d) the step-2 reference; (e) seed 28004. (f) C3(b): the checker found it to be the brief's check made exact; it is now said so.
- M9, no "what it cannot show" before the run [partly: the brief puts it in RESULT.md]. Taken anyway (section 9).
- m1, FRAGILE compared two versions of the same bootstrap [partly: the checker also found the 7-cluster bootstrap anti-conservative under scene-specific slopes]. Taken: FRAGILE is now LOSO-based, and the null N2 guards SLOPE and DISTANCE against that anti-conservatism.
- m2, D5 cannot discriminate; check the pairing; naked-only means; slope with recording intercepts [real]. Taken (D5, D10, and the pairing check before any e).
- m3, D6 pooled and top-8 [real]. Taken (D6 per scene).
- m4, two carrying scenes always named; decomposition; cross-set Δ without them [partly: "arbitrary if not PER-SCENE" does not follow; the gap rule is the right one]. Taken: per-scene branch only if PER-SCENE criteria are met or the gap is >= .1; decomposition and five-scene Δ printed.
- m5, "from below" should read "from above"; more non-independent and non-qualifying cases [real]. Taken (section 1).
- m6, the global reading is weighted by matches; the plane may be a wall; the cm equivalent; no outcome for too far [real]. Taken (3.1, 3.3).
- m7, the gate was not computed before the records were read; output was buffered [real]. Taken (2.1 order; streaming).
- m8, the forecast did not fit the gating [real]. Taken (section 4).

**Review B (code): 0 blockers, 6 major, 10 minor. The core statistics were recounted by loops on made-up data and match to 1e-16.**
- P1, all output buffered, so a late stop loses everything; the hashes are checked late [partly: no mark comes out wrong, and a crash costs a recorded repeat]. Taken: streaming with flush, all hashes first.
- P2, C2 shifted twins independently, which inflates its power when twin residuals are alike [real; checker: 68% vs 59% at twin correlation .9]. Taken: twins share their shift.
- P3, nothing ties z_med to X22's truth [real; it catches mask changes, not a rescale]. Taken: n_valid = n_truth and the places, for all 15,290 rows, before any e.
- P4, the step-2 control cannot fail, and per-pair precision is unchecked [real]. Taken (as A M4).
- P5, the file-focal bias of up to +.02 [partly: it pushes only toward AGREE, at the margin]. Taken: stated, plus a description at each scene's median X16 focal.
- P6, D6 is unreadable [real]. Taken (as A m3).
- P7, C1 is a threshold; print W_m and B_m [real]. Taken.
- P8, seeds 28004 and the D7 draws were not in the rules [partly: the effect is under .01]. Taken (D5, D7).
- P9, FRAGILE was not next to the mark; no LOSO range [partly: the rules already said the bootstrap decides]. Taken.
- P10, D1 lacked U per model [real]. Taken.
- P11, duplicate rows would collapse; a missing e had no rule [real]. Taken (2.1).
- P12, the control's denominator; the 1,463-pair description was not run [partly: the run mode comes with the amendment]. Taken: coverage printed per reading. The 1,463-pair description goes into the run mode.
- P13, the "table" plane may be a wall [real]. Taken: plane share, distance and angle printed; the 30° rule.
- P14, naked pairs are a direct reading of the hand-placed parts [real]. Taken as a description.
- P15, the slope mixes path distance with the naked/with-objects contrast [real, small]. Taken: D10, plus Δx per scene in D5.
- P16, the tests never showed a control failing; the gate and PMCN branches were untested; no rule for a photo without truth [real]. Taken: tests where C1, C2-SLOPE and the forward-backward control fail, the gate closed, a made-up PMCN and DIMED file, and the BadDepth rule in 2.1.

**Version 2 changes the code** (step1_join.py, step2_pnp.py and both tests). The tests pass on made-up data.

**Check of version 2** (workflow wf_cb20af59-7f2: two fresh checkers, 2026-12-24 about 23:50 to 00:05 EST). Every point was taken, and the tests were extended to each fix.
- *Step 1:* everything else matched the rules. The core statistics, gating, C1, C3, D1-D10, the cross-set part, PMCN and D8 were all confirmed against made-up checks.
  - P1, P2 (major): C2 shuffled the scenes' own slopes away, and recording offsets at different distances leaked into C2 and N2. Taken: the four-part split (2.4). A new test plants recording offsets at different distances: C2 recovers −.150 ± .002.
  - P3: D9's reading was printed only as text. Taken: it is computed.
  - P4: SLOPE's line mixed two rules. Taken: as C6 (2.5).
  - P5: a C3(a) failure did not withhold the mark. Taken.
  - P6: NYUv2/iBims-1 e values were not checked, and errors went only to stderr. Taken (2.1).
  - The checker judged N2 sound in principle and noted its limit, which is now in 2.4.
- *Steps 0 and 2:* matches(), depth_ok, the backward solve, the orientation of the normal and the arithmetic of section 1 were confirmed.
  - S2-SE (major): the precision came from all pairs, through a non-robust sd. Taken: per reading, from the same pairs, with a robust SE (3.3).
  - S2-FLOOR (major): the brief's floor was read loosely. Taken: at least 20 pairs per scene read, and at least 4 scenes.
  - S2-2B (major): with three fetched scenes, 2b could never give a mark, and it was gated by PnP quantities. Taken: the two-scene mode, 2b's own precision, and no PnP gate on it (3.2, 3.3).
  - S2-DEPART (major): step-2 departures were unlisted. Taken: labelled, and listed as C11; the brief's 80% line is printed.
  - S2-FB: the plant in the forward-backward control is fixed by construction. Taken: renamed a consistency check, and the reader's unit check is added to the amendment.
  - S2-TESTCLAIM: the tests did not show the check failing. Taken: a test where it fails, and one where SE drops scenes.
  - S2-EPS0: focal runs with eps 0 merged into the main run. Taken: an explicit run field.
  - S2-RUN: run mode lacked parts. Taken: the mark combiner, the control gate, the shared-scale label, the description pairs and the focal jobs are written and tested with a made-up pose reader; carry must be two scenes.
  - S2-FOCAL: the wording on the focal bias. Taken (3.1).
  - S2-30DEG: the angle rule compared normals in a moving camera frame. Taken: world-frame normals when rotations are given, and each scene's angle printed.
  - S0-DILUTE: whole-frame figures diluted by objects, and a signed bias that cancels. Taken (section 1).
  - S2-PROV: provenance gaps. Taken: a manifest hash, the pinned hammer_lens hash, and X28_COMMIT required (3.1).

**Focused re-check of these fixes** (workflow wf_92f456fd-5e5, two fresh agents, 2026-12-25 about 00:10 EST).
- *Step 1:* the fixes are right.
  - split4 is exact on the real layout. Scene4 and constant-x scenes are handled. C2 recovers −.149 to −.151, and the background's slope is 0 ± .001.
  - N2 is calibrated: 6.2% against the reading's own 5.8% on 400 null data sets.
  - Two minor points, both taken: SLOPE printed "void" also when not met; C3(a) mislabelled the C3(b) line and did not withhold the literal and D7 marks.
- *Step 2:* most of it is right. Taken:
  - S2-TWO-SCENE-UNREAD (major): a fetched scene with too few values was skipped and could let AGREE through. The fetched scenes are now named, and each must be read.
  - S2-2B-SE-BLOCK (major): 2b's block length of 5 was in the rules but not in the code. Now in the code, with a test.
  - S2-C11-INCOMPLETE: three more items in C11, and the brief's literal plant line and the unfiltered table reading printed.
  - S2-2B-LABEL: a 2b TOO NEAR names each sensor's word.
- Both test suites pass. Per the team's token rule (RULES §10, 2026-12-25), no further review round: one reviewer by default.

## 9. What X28 cannot show (written before the run; carried into RESULT.md; added after review A, M9)
- **Step 1** cannot see a truth error that is the same in all scenes: S, b and r do not change under a constant shift (C3(b)).
- **Step 1** cannot separate a truth error from model error that the five runs share (TB1, D148). r >= .9 is expected under both, because the two outlying scenes drive it.
- **DISTANCE and SLOPE** have no side: a model near-range bias and an additive truth offset give the same slope. **PER-SCENE** cannot tell a table error from scene content.
- **D8** bounds a two-scene truth error only under an assumption: that no run's own lift is below 0.
- **Step 0's** makers' tables, even when they read RULED OUT, see only what they compare: pooled or per scene, the sensor's own camera or the benchmark's, the makers' GT and not MoGe's copy.
- **Step 2** sees only SIFT-textured surfaces. It does not see the transparent or specular regions that are HAMMER's point; the models' e is a median over all pixels.
- **HAMMER** has 7 places and is exposed: every number is [E].
