# X18-S1 rules: the per-frame rung (fixed before any reading is scored)

**Status.** Version 2, 2026-12-25, X18 session, after one fresh review (`REVIEW.md`; answers in §11). Idea X18-S1 (`team_lead/inbox/ideas/IDEAS_x18.md`, cycle 1, with X18-F2 merged), approved by the team lead: run after ML-2 step 0; ≤ 1 CPU h, 0 GPU, 0 download; one fresh reviewer; commit by path; one run; blind recount of the verdict-bearing numbers.

**Question.** How much does a per-frame metric reading cut MoGe-2's size error beyond X18's rungs (true camera; a perfect per-camera offset; a perfect per-place offset), with unknown and with true camera, and how many readings per frame are needed?

**Every number is a truth-sampled ceiling.**
- The readings are taken from the scoring truth, so there is no registration error, drift or sensor physics, and the readings absorb truth error.
- No hardware claim is made; real-sensor questions stay with X28.
- All data is exposed [E].
- AV2 and ARKitScenes are in MoGe-2's training data.
- E62 (sparse LiDAR/ToF anchor) was eliminated on scope, so this is scope input for the team lead, not a reopened method; the RGB-only goal does not change.

**Literature and sensor facts** (Q-X18S1, `research_autonomy/context/online/ANSWERS.md`; routed by the team lead, read here only as given):
- No paper found corrects a frozen metric model with exactly one scale from ≤ 64 measured points; the nearest use 100+ points, or scale and shift.
- iPhone Pro photos usually store an autofocus distance that uses the range sensor (unit undocumented, accuracy untested): the B1/Z1 classes stand for that reading.
- ST 8x8 multizone sensors report the strongest echo by default. Z64 uses zone medians as its stand-in for the strongest echo, and Z1-echo (10th percentile) stands for a nearest-echo sensor.
- No typical sensor-to-camera pointing error was found. B1's jitter of .005·w is a stated prior, not a looked-up value.

## 1. Data
**Arm P (primary): the R3 devpack.**
- **Location:** copied byte for byte into this session's scratch, `/private/tmp/claude-501/s/457653932754/scratchpad/x18s1/devpack/`. The copy has 2,009 files; the sha256 of its manifest (`sha_dst.txt`, sorted `shasum -a 256` of every file) is 20ba471658cffe6d6f5d131282343c8131cbb624863af4ff490c04f56e65d9b2. The program checks it.
- **Families and places:**
  - ARKitScenes-video: 800 frames, 20 visits.
  - Argoverse 2: 799 frames, 20 drives.
  - ETH3D: 373 frames in 10 unlocked scenes, the program checking that delivery_area, pipes and terrace are absent; 5 indoor, 5 outdoor, as description.
- **Per frame:**
  - `truth_uvz`: 4,000 truth samples, u and v normalised, z in metres;
  - `moge2_K` and `moge2_U`: depth maps at low resolution;
  - `K` and `hw`.
- **Errors at the truth samples.** A sample is valid if z > 0, finite, and the nearest-pixel model value (R3 `lib.sample`) is finite and > 0. Its ratio is r_j = ln(pred_j) − ln(z_j); the frame's size error is e = median_j r_j.
- **Counting.** Frames are equal in a place, places equal in a family, families equal (3).

**Arm W (secondary): X18's whole photos.**
- X22's committed `records.jsonl.gz` (sha256 ea51f211…), frame W, MoGe-2 U and K.
- Per photo: e (median of the per-pixel r) and q (its quantiles .10, .25, .75, .90).
- Six sets: DIODE has no quantiles. Places as in X18 R§2.1.
- **Gate (control C6):** X18's program (imported, committed) recomputes MoGe-2's rungs on the seven sets of P_whole. They must equal X18's `out_whole.txt` to ±.0001: R2 .1218, R4 .0980, R4c-LOSO .1029, R5\* .0851, R7 .0610. Otherwise Arm W is not run.

## 2. Readings (each a per-frame log shift ĉ of the frozen map; corrected error = e − ĉ, score = |e − ĉ|)
Positions are in pixels of the frame's `hw`: x = u·w, y = v·h.

| Class | What is read | How ĉ is made | No return |
|---|---|---|---|
| **B1**, single beam | the valid sample nearest the image centre (w/2, h/2), within .03·w | ĉ = its r | none within .03·w |
| **Z1**, single zone (primary) | the valid samples with \|x − w/2\| ≤ .075·w and \|y − h/2\| ≤ .075·w | ĉ = ln median(pred) − ln median(z) over the zone | < 5 samples |
| Z1-echo (description) | the same zone | 10th percentiles in place of medians | as Z1 |
| **Z64** | 8 x 8 zones over the central ±22.5° field, from the true K | per zone with ≥ 3 samples, ln median(pred) − ln median(z); ĉ = median over zones | < 8 zones |
| **G576** | 24 x 24 zones over the whole frame | per zone with ≥ 1 sample, the same ratio; ĉ = median over zones | |
| **k random points**, k ∈ {1, 3, 5, 9, 17, 33, 65, 577} | k distinct valid samples drawn uniformly | ĉ = median of their r | |
| **Oracle** (control) | | ĉ = e | |

- **No return:** the frame falls back to its rung, |e_K| (R4) with K and |e_U + .0407| (R2) with U. No-returns are counted.
- **Noise:** every reading's ln z gets η ~ N(0, σ²), independently per reading (zone or point), σ ∈ {0, .02, .05, .10, .20, .30}.
- **B1's radius:** .03·w, not .01·w. With 4,000 truth samples per frame, about 40% of frames have no sample within .01·w of the centre. That is a property of the sampled truth, not of a sensor, and it would push B1 toward its fallback (seen in a dry run on made-up errors before freezing).
- **Description arms:**
  - B1 with its aim jittered uniformly within .005·w;
  - focus steps: the zone reading's ln z rounded to multiples of s ∈ {.05, .10, .20};
  - a stereo-class arm on G576, with per-zone σ = .25 px · Z / (f · .012 m), f = K₀₀.
- **Draws:** anything random uses 200 draws per frame, generator `default_rng([20261226, key, family, frame])`, with keys 1 noise and points, 2 jitter, 3 plants. Deterministic readings at σ = 0 are computed once.
- **A frame's score** is the mean of |e − ĉ| over draws.

## 3. Rungs (MoGe-2, the same frames)
- **R2:** |e_U + .0407|.
- **R4:** |e_K|.
- **R5\*:** |e_K − c_fam|, where c_fam is the family's lower weighted median of e_K (frames equal in a place, places equal): a perfect per-camera/per-family offset, diagnostic.
- **R7:** |e_K − c_place|, where c_place is the median of e_K within the place: a perfect per-place offset, the ceiling.
- **The arms:** K+X and U+X, for each reading class X.

## 4. Intervals
- 2,000 redraws of places within each family: `default_rng([20261226, 12, family])`, multinomial over places in sorted order, row 0 = the data.
- Paired across arms; families equal; percentiles 2.5 and 97.5.
- D(A − B) = score A − score B. Gain of A over B = 100 (1 − A / B).

## 5. Marks (MoGe-2, Arm P, Z1, σ .02)
- **PASS ("one reading per frame is worth more than the true camera plus a perfect per-family offset"; a per-unit offset, e.g. one iPad or one car, would sit between R5\* and R7),** both must hold:
  - (i) K+Z1 beats R5\*: the pooled upper end of D(K+Z1 − R5\*) < 0, and the point gain ≥ 10 in at least 2 of 3 families;
  - (ii) U+Z1 beats R4: the pooled upper end of D(U+Z1 − R4) < 0.
- **KILL:** the pooled upper end of the gain of K+Z1 over R4 < 5, AND the pooled upper end of the gain of K+B1 over R4 < 5.
- **Otherwise:** "between: beats the camera" if the lower end of K+Z1's pooled gain over R4 is > 0, else "inconclusive".
- **Wording of a PASS:** "per frame" only if the other-frame placebo (§8) does worse: the upper end of D(K+Z1 at σ 0 − placebo) < 0. Else "per place only". The family gains of K+Z1 over R5\* are printed with every verdict.
- **A KILL is "decisive"** only if it also holds with each family left out (pooled over the other two). Else "not decisive (it rests on one family)".

## 6. Controls
| | Control | Must hold | If it fails |
|---|---|---|---|
| C1 | **Oracle**: k = every valid sample, through the same reading code | scores exactly 0 (≤ 1e-12), and both PASS conditions fire with it in place of Z1, including ≥ 10 in 2 of 3 families | No verdict (implementation) |
| C2 | **Junk**, Z1 at σ .50 | KILL's first condition fires in every family (family upper end of the gain over R4 < 5) | removes a PASS. This control can hardly fail, because R5\* is the in-sample best constant. The negative control that can fail is the per-frame placebo of §5 |
| C3 | **Planted per-frame offsets (description only)**: 50 plants per family and size, δ_f ~ N(0, sd), sd ∈ {.04, .06, .08, .10}, added to every frame's K map (`[20261226, 3, family, plant]`); rungs recomputed | the share of plants in which condition (i)'s family part fires is printed | gates nothing. Review: the plant moves the reading with e, so it tests the rungs, not the KILL. KILL's decisiveness comes from leaving each family out (§5) |
| C4 | **Equivariance** | the same δ_f leaves the K+Z1, K+B1 and K+k(9) frame scores unchanged within 1e-9, on frames where the reading returns (a fallback is the rung, which a shift rightly moves) | No verdict (implementation) |
| C5 | **Arm W against Arm P**: Arm W's quantile method applied to Arm P's frames (their own q10/25/50/75/90), against Arm P's exact random-k draws (K, σ 0) | pooled score within 15% (relative) at each k ≥ 9 | Arm W reports only the k that pass |
| C6 | **X18's rungs reproduced** (§1) | as in §1 | no Arm W |

## 7. Arm W (description; k-curve on X18's own photos)
- **The quantile function.** Per photo and camera, Q(p) is piecewise linear through (.10, q10), (.25, q25), (.50, e), (.75, q75), (.90, q90).
  - Tail-fitted: log-linear tails, Q(p) = q10 + (q25 − q10) ln(p/.10) / ln 2.5 below .10, and the mirror above .90.
  - Tail-collapsed: flat at q10 and q90.
- **The median of k random pixels** (k odd) is Q(B), with B ~ Beta((k+1)/2, (k+1)/2). Expected score = E|e − Q(B)|, integrated with 400 Gauss-Legendre nodes.
- **Reported:** for k ≥ 9, the tail-fitted Q if C5 holds at that k, and "−" if not. For k < 9, the collapsed tails' value as a lower bound, beside the fitted value; the fitted value is not an upper bound. Noise σ = 0 only.
- **k\*_X,** for X ∈ {R4, R5\*, R7}: the smallest k ≥ 9 passing C5 whose upper end of D(score_k − score_X) < 0 on the six-set average. X18's redraws and rung definitions, on the six sets. The k < 9 part of the curve comes from Arm P only.

## 8. Description (no verdict)
- **Per family:** every class against every rung; ETH3D indoor and outdoor; AV2 alone (do-no-harm: K+Z1 against R4).
- **The σ grid for K+Z1 and U+Z1:** σ\*_X = the largest σ at which the pooled point score is below X (X ∈ {R4, R5\*}); the focus steps; Z64, G576 and the stereo arm.
- **Arm P's random-k curve** with K and U, with k\* against R4, R5\* and R7.
- **The other-frame placebo** (from X18-F2): ĉ for frame i = the Z1 reading of another frame of the same place, averaged exactly over the place's other frames. If it does as well as Z1, the gain is per place, not per frame.
- **The fusion arm R8f** (from F2): ĉ = w·ĉ_Z1 + (1 − w)·c_fam,dev.
  - c_fam,dev and w (0 to 1 in steps of .05) are fitted on the dev half of R3's scene split (`lib.halves`), and scored on the judge half only.
- No-return counts per class and family.

## 8b. Integrity (printed and asserted at the start)
- every devpack file's sha256 matches the manifest;
- 800 / 799 / 373 frames, 20 / 20 / 10 places, and ETH3D 5 + 5;
- X18's imported program is committed;
- each frame's e is compared with R3's stored MoGe-2 `e_med` (K and U), printed as median and largest difference.

## 9. Forecast (filed with the idea and revised by its filter, before any score)
- Clean run 85-90%.
- Verdicts: PASS about 55% (near-field with K, given R3 rangefinder (a)'s price); decisive KILL under 10%; "between" the rest.
- k\*_R4 ≤ 3 (80%) and k\*_R5\* ≤ 5 (75%) on Arm W.
- Single readings hurt on AV2 (70%).

## 10b. Details for a recount
- **Valid sample:** valid for both cameras (z, pred K and pred U finite and > 0).
- **"frame":** the 0-based row of the family's `index.jsonl`.
- **Seeds:** as coded. Frame draws use `[20261226, key, subkey, σ index, camera is K, family, frame]`; C3 uses `[20261226, 3, family, plant]`; C4 uses its own δ draw `[20261226, 3, 99, family]` on the first 60 frames of each family.
- **Pooled gain:** a ratio of family-averaged scores, not a mean of family gains. Percentiles are numpy's linear ones over redraws 1-2000.
- **Z64's zones** are square in pixels, using fx for both axes.
- **σ of the description arms:** Z1-echo, Z64 and G576 at .02; the stereo arm its own σ; B1 jitter, the focus steps and Arm W at 0; the k-curve at 0 and .02.
- **Known limits:** ETH3D's relief and relief_2 may be one place (R3 rangefinder CHECK). ARKit and AV2 are MoGe-2 training data. Both are why the family-left-out lines are printed with the verdict.

## 10. Conduct and cost
- **Compute:** this Mac, `OMP_NUM_THREADS=1 nice -n 15`, `~/.venvs/orin/bin/python -I -B`, ≤ 1 CPU h. 0 GPU, 0 download.
- **Program:** `code/x18s1.py`, committed with these rules before the run. A `dryrun` mode replaces every error with made-up values before use. Its one pass (639 s, made-up errors only) found the two points above before the freeze. The selftest bound for Arm W's quantile method is 10%; it overestimates by 5-9% on a t₅ mixture. It has a `selftest` on made-up frames (oracle 0; equivariance; a planted per-family offset that R5\* removes exactly; Arm W's quantile method against direct sampling from a known distribution).
- **Output:** `out.txt`. One run; a repeat only for a program error, named.
- **Recount:** a blind recount of the verdict lines and their inputs (PASS/KILL quantities, C1-C4), within the drawn tolerances of X18 R§8.
- Write only in this folder; no internet; never push.

## 11. Answers to the review (`REVIEW.md`)
1. C3 is now description over four plant sizes. KILL's decisiveness rests on leaving each family out.
2. A negative control that can fail: the other-frame placebo decides the "per frame" wording of a PASS. C2 is kept and said to be nearly unable to fail.
3. "Between" is worded by the lower end of the gain over R4; family signs are printed with every verdict.
4. Integrity checks added (§8b).
5. Arm W: the collapsed value is a lower bound, the fitted one is not; k\* uses only k ≥ 9 passing C5; a failing k is left out.
6. B1 on returning frames only is printed.
7. Each family left out is printed; ETH3D's possible duplicate place and the training-data overlap are named (§10b).
8. Recount details: §10b.
9. C1 now runs through the reading code (k = all samples) and checks all of PASS's conditions. The verdict logic itself is not in the selftest; the dry run exercised it on made-up errors.
10. "Any per-camera calibration" reworded to a per-family offset, with per-unit offsets named as lying between R5\* and R7.
