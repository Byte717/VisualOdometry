# NEXTGEN fresh final test: candidates and protocol (draft v0, Y9, 2026-12-29)

**Status:** draft for one reviewer. Not frozen, nothing run, and no fresh image or depth file opened. The only iLab action was a listing of `fresh_test/` (names and sizes) on 2026-12-29.

**Sources:**
- `PLAN.md`, `REVIEW_PLAN_v1.md` (RP), `DATA_SUPPLY.md` (DS) and `research_autonomy/DATASET_CANDIDATES.md` (DC);
- `knowledge/data_and_benchmarks.md` (DB) and `code/nextgen/ACQUISITION.md`;
- the X41, X29c and X29e RESULT pages, and NUMBERS N167–N168.

[EST] marks my own estimates.

**Rule:** only this test is evidence. The dev tier (`DEV_MANIFEST.md`, 446 places) ranks. The seven benchmarks [E] can only limit a claim. Nothing in this test ranks anything.

## 1. Candidates

**Shared facts for the five main candidates:**
- None has been scored by us.
- None is named as training or test data in the five teacher papers (MoGe-2 L, MetricAnything, FoundationGeo, UniDepthV2-L, UniK3D-L; DC).
- The MoGe-3, DA3METRIC and Depth Pro 2 papers were **not checked** (§4).

Camera column: **K** means the exact camera is available, as well as camera unknown (U).

| Set | Access | Depth truth | Camera | Places → unit | Overlap risk | Exposure |
|---|---|---|---|---|---|---|
| **SYNS** (DC #4) | Own "Terms of Website Use" (credit line). **Owner account.** Want "Stereo LiDar 688x1032" with motion masks: 4.6–6.1 GB | Leica P20 laser, about 1 mm RMS (2.5–50 m), dense. Put into the photo with a pose fitted to matched features; the makers admit false matches. Photo taken minutes after the scan. z or ray: **unknown** | **K.** Real Nikon photos, fx ≈ 1,585 px at 1032 wide (36°); one nominal file per camera | 56 GPS groups at 20 m, **54 at 150 m (unit)**, all within 40 km of Southampton | Commons GPS filter 80 km; Open Images keyword filter only; ForEnt out of training | Not opened. **Places public:** SYNS-Patches is the MDEC challenge test set |
| **New England TLS** (DC #6) | CC BY 4.0. **On iLab:** 56 PTX, JPG and CSV files, `crosswalk.csv`, `picked_places.json`; 26 GB apparent | BLK360 laser, 4 mm at 10 m, 0.6–60 m, ray distance, near-dense; same tripod as the 4096×2048 panorama. Parallax up to about 6 px at 2 m; branches move; fit checked on 3 of 74 scans | **K, exact:** pinhole crops (a synthetic camera) | 73 plots in 2 areas (Maine 61, New Hampshire 12). 56 groups at 100 m on disk; **37 clusters at 300 m (unit)**. FE-31 has no coordinates: dropped | Commons drops the whole Maine + New Hampshire box; Open Images keyword filter only | Never scored. 2 panoramas viewed and the ZA-01 and NI-01 scans read in sampling: those groups are removed |
| **Realsee3D, real part** (DC #5) | EULA: non-commercial, indemnity, Hong Kong law. **Owner signs Exhibit A.** Size unknown | Device laser (P4), ±10 mm from 0.1 to 15 m. **Sparse**, ray distance, in 1600×800 panoramas. The makers admit calibration errors | **K, exact:** crops, but only about 400 px wide at 90° | 1,000 homes (new homes and showrooms; city unknown). **Unit = home**; take 200 by hash | No GPS, so no exclusion is possible. Argus (Realsee's own model, not a comparator) trained on it | Never downloaded |
| **ZOD Frames** (DC #11) | CC BY-SA 4.0. **Owner access e-mail.** 3.4 TB in all; take about 1,000 frames | VLS-128 plus 2 VLP-16; range accuracy unknown; sparse. Laser-to-photo timing on a moving car unmeasured | **K:** 120° fisheye, calibrated; rectified crops | 14 countries, ≥ 500 places. **Unit = 1 km GPS cell**, one frame each; drop Germany within 40 km of Karlsruhe | No Commons circle covers it. **Test-side screen:** drop cells within 1 km of any Commons training GPS (metadata). MetricAnything trained on driving sets | Never downloaded |
| **Vienna Kappazunder 2020** (DC #19) | CC BY 4.0. Whole city: **owner e-mail + conditions.** A 2020 test part (5.5 GB) needs no form | Survey laser, about 2 cm (≤ 50 m); 95% of positions < 10 cm. The cloud is built over the whole drive, so hidden points must be removed; moving objects | **K:** six undistorted views per position, focal length given | One city, > 500 cells of 500 m, correlated. **Unit = 500 m cell** | Commons drops 40 km around Vienna. MetricScenes (in our C1/X38a mix) may hold Vienna landmarks: check by name | Never downloaded |

**Other candidates (iLab sizes are apparent sizes):**

| Set | Facts | Use |
|---|---|---|
| Ropedia X2 | On iLab, 85 GB, 405 scene entries, `SEEN_DO_NOT_SCORE.txt`. CC BY-NC. Kept closed for a later method (D49). 56 groups (60-minute rule). Rendered mesh depth with no stated accuracy; about 32% of scans partial or defective. K | Fallback indoor, after a lead ruling |
| EgoDepth-Bench | On iLab, 11 GB. 37 sites, 0.25–2 m. Learned stereo (FoundationStereo, related to the synthetic set MetricAnything and FoundationGeo trained on, so errors may be shared). Fisheye K | Supplementary only |
| Pumpire-6k / Q-Spatial++ / SNAPMe | Tape distances or point pairs, few sites / 45 set-ups / 95 people, table-plane marker; U only for the last two. Pumpire is **already scored in public** on MoGe-2, MoGe-3, UniDepthV2 and MetricAnything | Supplementary; Pumpire exposed |
| MuSHRoom | 10 rooms; depth in device scale (×0.999–1.021) | Kept for the truth-vs-truth audit |
| InSpaceType / TruckScenes, Wanderland / GOOSELoc | A ranked dev family / CLOSED (D131) / calibration "preliminary" | Not final |

## 2. The battery
**Primary battery A (needs the owner): 4 sets in 3 families, sets equal.**

| Family | Set | Units [EST] | Photos [EST] | Truth |
|---|---|---:|---:|---|
| Outdoor on foot | SYNS stereo product | ≈ 50 | ≈ 70 | dense laser, real camera |
| Outdoor on foot | New England TLS | ≈ 33 | ≈ 210 (4 views × ≈ 52 scans) | dense laser, crops |
| Indoor homes | Realsee3D real part | 200 | ≈ 500 | sparse laser, crops |
| Driving | ZOD Frames | 300 | 300 | sparse lidar, rectified |

Sensitivity: families equal, with the outdoor sets pooled and places equal within them.

**Substitutions** (fixed now, applied at the P4 freeze):
- No ZOD → Vienna, whole city (300 cells; the claim says "one city").
- No Realsee3D → Ropedia X2, labelled "truth accuracy unknown".
- No SYNS → New England alone for outdoor.

**Fallback battery B (no owner action):**
- Sets: New England, Ropedia X2, and the open Vienna part, used only if it has ≥ 20 cells.
- EgoDepth, Q-Spatial++ and SNAPMe are reported apart and never pooled.
- The pre-registered words stay the same.

**Changes after data are seen:** none. The one exception is a set that fails its sacrificed-scene fit check: it is dropped in writing before any model runs.

## 3. Protocol: one shot
### 3.1 Order
1. **Owner actions, then download** by script, without viewing.
   - A data agent D, who never trains or selects models, builds the panels.
   - Each set is capped at 300 GB.
2. **Fit check before any model.**
   - Sacrifice 3–5 units per set, chosen as the lowest sha256 of `set:unit`. List them before download where unit ids are public (SYNS pages, the New England crosswalk).
   - A fit agent F views only those units and uses no depth model.
   - Pass (DB:86): median shift ≤ 1 px; no direction > 2 px; planted 1–2 px shifts detected; no growth at near range.
   - Sacrificed units leave the set for good. On a fail, drop the set, or repair it by a written rule and check 3 new sacrificed units.
3. **Freeze file**, committed, with its sha256 sent to the lead:
   - student checkpoints (fixed step + EMA, 3 seeds);
   - comparator weight sha256 (`models.py` `PINNED`), tokens (the makers' or X22's default), fp32;
   - panel-index sha256 and `judge.py` sha256;
   - arms, metrics, margins, the interval rule and the failure rule.
4. **One job** runs every arm on every photo, U and K, whole photo (W). The records are sealed. The only allowed rerun is of crashed photos, with identical code, and it is logged.
5. **Judge once.** A fresh agent then does a blind recount with its own code and writes RESULT.md. The sets become SPENT.

### 3.2 Panels
- **Whole photo (W) only; no cut.** Models get the RGB alone (U), or the RGB and K (K).
- **Panorama sets:**
  - 4 views per viewpoint, at yaw h + k·90° (h by hash), pitch 0, aspect 4:3.
  - The horizontal field of view is drawn by hash from {50°, 65°, 80°} (New England) or {80°, 90°} (Realsee3D).
  - Views keep native resolution; nothing is upsampled.
- **ZOD:** rectified with the makers' fisheye model.
- **Truth:**
  - Ray distance is converted to planar z.
  - Range by sensor specification: New England 0.6–60 m, Realsee3D 0.1–15 m, SYNS ≤ 100 m, ZOD 1–120 m [EST; fixed in v1 from the READMEs].
  - No return means no truth.
  - SYNS motion masks are applied.

### 3.3 Arms (frozen; parameters from X41)
- **Student:** ≤ 132 M. The per-photo value is the mean of 3 seeds; seed 0 is also reported.
- **Primary reference:** MoGe-2 L + .0407 ln.
- **Large comparators:**
  - MoGe-2 L (326.2 M), MetricAnything PointMap (326.2 M), MoGe-3 L (370.3 M);
  - Depth Pro 2 H (872 M + 23.5 M focal net), if the owner agrees;
  - DA3METRIC-L (334.2 M), **K only**;
  - also reported: FoundationGeo-1.1, UniK3D-L, UniDepthV2-L.
- **Same-size comparators:** MoGe-2 B (104.7 M), UniK3D-B (117.2 M), UniDepthV2-B (114.4 M), and Depth Pro 2 B (96.5 M) if the owner agrees.
- **Controls (RP §1), reported:**
  - MoGe-2 B + a constant fitted on pseudo-labels;
  - MetricAnything + a constant fitted on dev;
  - the equal-log average of MoGe-2 B and UniK3D-B.

### 3.4 Metrics
`evaluate.py`, per photo, over the X22 scored mask:
- **Size error** e = |median ln(pred/true)| (primary).
- **Raw AbsRel** and **δ1** (the constant arm via `rel_c` and `d1_c`).
- **Boundary F1** (MoGe-2's), only where truth coverage is ≥ .5, which means SYNS and New England.
- **Focal error** |ln f/f_true| (U).
- **Aligned AbsRel**, as a diagnostic only.

Every set is scored with U and K.

### 3.5 Counting (`judge.py`, sha256 frozen)
- **Weighting:** photos equal within a place, places equal within a set, sets equal.
- **Intervals:** 10,000 redraws of whole places within each set, seed 20261223, the same draws for every arm.
- **Gain** = 100(1 − cand/ref) %.
- **Also printed:** each set alone; each set left out (LOSO); sets as the sample (description only); the planted MDE80.
- **Interval calibration:** place-redraw intervals were anti-conservative on the exposed sets (single null error 7.7–8.1% against 5%; X29c, X29e).
  - Before the freeze, run the swap null **on dev** with the final judge.
  - If its error is above 6%, the final decisions use 99% intervals.
- **Failures:**
  - If a model crashes or returns no map, the photo is kept and scored e = ln 10 for that arm, and it is logged; a sensitivity run without these photos is reported.
  - Absurd outputs are scored as they are.

### 3.6 Pre-registered statements
All statements: U, whole photo, e, sets equal.
- **P (primary):** the student beats MoGe-2 L + .0407: the gain interval lies above 0.
  - Guard: the AbsRel gain interval is not below 0.
  - The words "hangs on <set>" are added if leaving out one set loses the result.
- **S1 (intersection-union):** the student beats each same-size model (each lower end > 0).
  - "Beats every same-size model" is said only if all of them hold; no multiplicity correction is needed.
- **S2 (non-inferiority):** against MetricAnything, the lower end is > −δ, with δ = 5% [EST; the X29d margin]. The same test applies to Depth Pro 2 H if it is run.
- **S3 (harm check, K):** the student is not worse than MoGe-2 B with K by more than δ.
- **Description only:** everything else (large models, the K track, δ1, F1). The title says "camera unknown".

### 3.7 Power [EST]
**Formula.** MDE80 ≈ 2.80·SE, with SE = (1/S)·√Σ_s(c_s²/n_s).
- S is the number of sets and n_s the units in set s.
- c is the place-level SD of the paired difference divided by the reference's mean error: .15–.40 assumed (N167); .31–.98 measured on Gate 1 for the ensemble against single models (N168).

| Battery | Units | c = .15 | c = .40 | c = .98 |
|---|---:|---:|---:|---:|
| A (SYNS 50, New England 33, Realsee3D 200, ZOD 300) | 583 | 2.5% | 6.8% | 16.6% |
| Outdoor only (SYNS + New England) | 83 | 4.7% | 12.6% | 30.8% |
| B (New England 33, Ropedia X2 53, Vienna-open 20) | 106 | 4.4% | 11.8% | 28.8% |

**Expected effect.** MoGe-2 L + .0407 ≈ .115 [E, U, W] (X41: MoGe-2 B at .142 trails it by 18.9%). The PLAN target of ≲ .100 is therefore a gain of about 13%.

**Power under A:**
- For P: about 1.00 at c = .40, but **.59 at c = .98**.
- For S2, if the student is at .100 and MetricAnything at .105: .98 at c = .40, but .37 at c = .98.

**Outdoor only, for P:** .82 at c = .40 and .22 at c = .98.

The small outdoor sets dominate SE, so the power comes from Realsee3D and ZOD. 99% intervals lower every figure.

**Before the freeze:** measure c (student against the constant) on dev. If the projected MDE80 exceeds 13%, P is labelled "underpowered: can reject, not establish" before unblinding.

### 3.8 Who may look at what
| Who | Before the freeze | Freeze to judge | After |
|---|---|---|---|
| Everyone, the owner too if a unit is to stay fresh | README, licence and metadata text only: units, intrinsics format, counts, coordinates for clustering and exclusion. No image, depth, thumbnail or pHash | nothing | RESULT |
| Data agent D | downloads and builds panels by script; aggregate checks only | — | — |
| Fit agent F | the sacrificed units only | — | — |
| Runner | — | exit codes and record counts only | — |
| Judge, blind recounter | — | — | one run each |
| Trainers, lead | dev tier only | nothing | — |

Any other look removes that unit (D57) and is logged.

## 4. Decisions needed
**Owner** (recommended answer first, then why):
1. **SYNS account, terms and exposure ruling.**
   - Recommended: yes, and treat it as fresh for us. Report "places public through MDEC", plus the result without SYNS.
   - Why: the only dense survey-laser set with a real camera; ≤ 6.1 GB.
2. **Realsee3D: sign Exhibit A.**
   - Recommended: yes, if the indemnity and Hong Kong law are acceptable. We only test on it.
   - Why: the only indoor laser set with 70 or more homes. Homes are the student's main gap, and an outdoor-only final cannot support "beats the major models" (RP §1).
3. **ZOD access e-mail.**
   - Recommended: yes (the alternative is the Vienna whole-city e-mail).
   - Why: 14 countries, and its many places supply most of the power.
4. **Depth Pro 2 H as a comparator, and Depth Pro 2 B as a same-size comparator.**
   - Recommended: yes to both, for running only.
   - Why: otherwise the claims leave out the strongest family.
5. **Deadline:** approvals by the P4 freeze, otherwise battery B.
   - Recommended: yes.
   - Why: no stall.
6. **Residual place-leak risk of the web pool** (Open Images has no GPS).
   - Recommended: accept it and report it.
   - Why: removing it would mean viewing fresh photos.

**Lead (not the owner):**
- Rule on D49 for Ropedia X2.
- Keep Southampton at 80 km and the Maine + New Hampshire box.
- Approve the open Vienna 2020 part.
- Ask the lookups chat whether MoGe-3, DA3METRIC, Depth Pro 2 or MetricAnything name SYNS, WFSI, Realsee3D, ZOD or Vienna.
- Settle 95% vs 99% and δ at review.

## Lead rulings (2026-12-29)
- **D49 (Ropedia X2):** assigned to this programme's final test as the fallback indoor set (battery B), and as an extra indoor set in battery A if Realsee3D is not approved. It stays unopened until the final-test run; only the format check on a non-scored file list is allowed before then.
- **Intervals:** 95% for the single primary contrast (student vs MoGe-2 L + .0407, camera U). Secondary contrasts (each same-size comparator, K mode) at 95%, labelled secondary, with Holm adjustment across the same-size comparators.
- **Non-inferiority margin vs MetricAnything:** δ = 5% relative size error (student no more than 5% worse, upper CI bound).
