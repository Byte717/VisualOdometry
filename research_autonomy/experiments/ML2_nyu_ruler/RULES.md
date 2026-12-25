# ML-2 step 0 rules: count the rooms with a usable ruler in NYUv2's truth, measure the ruler's noise, decide go/no-go (fixed before any object height is computed)

**Status.** Version 2, 2026-12-25, after two fresh reviews (`REVIEW_code.md`, `REVIEW_design.md`; answers in §7). Written by the X18 session before any object height, floor plane or noise value was computed on NYUv2. Spec: `team_lead/inbox/ideas/IDEAS_main-lead.md`, ML-2 (step 0 only; approved by the team lead with the download; CPU ≤ .5 h). Download: `DOWNLOAD_LOG.md`. `STEP0_STATUS.md` (the stop before the download) is superseded.

**What step 0 does.** Count the test rooms with a usable object; measure the ruler's noise where a truth error cannot enter; simulate whether step 1's first reading could pass.

**What step 0 does not do.** It compares no ruler value of one room with another: no class standard, no room-type mean, no spread between rooms. That is step 1's measurement and stays unread. NYUv2 is exposed [E]; everything here checks the truth and is never a method claim. A PASS in step 1 would bound only a per-room scale error of the measured (raw) part of the truth (§6).

## 1. Data (ilab3, read-only; only this folder's text leaves the cluster)
- **The official file:** `/freespace/local/$USER/ml2_nyu/nyu_depth_v2_labeled.mat`, sha256 2d724b0c…86aa, checked first.
  - Fields used: `depths` (filled), `rawDepths`, `labels`, `instances`, `names`, `scenes`, `sceneTypes`.
  - Arrays are stored transposed and are read as `.T` (480 x 640).
  - The class ids used are checked against `names` (7 counter, 11 floor, 19 table, 28 door, 36 desk, 456 kitchen island); a mismatch stops the run.
- **The test photos:** the 654 numbered folders of `/common/users/$USER/vo/data/moge_eval/NYUv2/`. A folder's number is the photo's 0-based index in the file.
  - Set-up check, also repeated in the run: 654 photos, 215 scenes, 0 scenes shared with the other 795 photos (at offsets ±1: 323-324 scenes, 220-221 shared).
  - Anything else stops the run.
- **The truth:** the benchmark's `depth.png`, decoded as MoGe's `read_depth`; a `unit` field other than 1 stops the run. It equals the official `depths[i].T[8:472, 8:632]`.
  - **Gate A:** on all 654 photos, every finite benchmark pixel within 1e-4 relative, and a non-finite ratio counts as a failure. Before these rules it was 6.1e-5 on 4 photos; MoGe's quantisation alone is at most 8.8e-5.
  - Everything below is measured on `depths` in that crop.
- **Measured pixels:** `rawDepths` > 0 (same crop), with a finite positive truth and a finite benchmark pixel. Filled pixels (the makers' interpolation) are not used. Their share per usable room is printed (median, IQR).
- **Camera:** the benchmark's `meta.json` intrinsics, scaled to 624 x 464 pixels. A pixel (u, v) back-projects as x = ((u + .5) − cx) z / fx, y = ((v + .5) − cy) z / fy, z.

## 2. Usable objects (thresholds fixed here)
1. **Floor of a photo:** class 11, measured pixels ≥ 3,000.
   - Plane by least squares (SVD), refitted twice on the points whose residual lies within 3 x 1.4826 x MAD of the median residual.
   - Usable if ≥ 2,000 points are kept and their RMS ≤ .020 m.
   - Oriented so that the camera is above the floor; h = signed height above it.
2. **Horizontal tops:** counter (7), kitchen island (456), desk (36), table (19). Per instance (instance 0 skipped):
   - measured pixels ≥ 400;
   - top set: h ≥ (95th percentile of h) − .04 m, at least 200 points;
   - the plane of the top set tilts ≤ **5°** from the floor normal;
   - **H = the median of the top set after re-centring:** the median of the top-set points within max(.02 m, 3 x 1.4826 x MAD) of their first median;
   - usable if **.30 ≤ H ≤ 1.40 m**, widened beyond any class's natural range so that a truth error of up to ±.10 does not select rooms.
3. **Doors (28):** per instance, measured pixels ≥ 800.
   - **H = the median over image columns (each with ≥ 5 measured door points, at least 5 columns) of the highest measured door point in the column** (the top edge).
   - Usable if:
     - |2nd percentile of h| ≤ .15 m (it reaches the floor);
     - the topmost *measured* row is within 3 rows of the topmost *labelled* row (its top is measured);
     - the topmost labelled row is more than 2 rows below the photo's first labelled row (not cut by the edge of the labelled area);
     - **1.60 ≤ H ≤ 2.80 m**.
4. **A room** is a scene of the official `scenes` field. A room is usable if any of its test photos has a usable object.
5. **Step 1's room value (fixed now):** the room's first class in the order counter, kitchen island, desk, door, table; then that class's usable object with the most measured pixels (ties: lower photo number, then instance). Step 1 compares these single values. Its groups (for the means that step 1 takes out) are (class, room type) groups with ≥ 3 rooms, plus one group per class for the rest: G groups, df = N − G.
6. **Selection under a truth error (counts only):** the whole measurement is repeated with every photo's truth scaled by e^t, t ∈ {−.10, −.053, +.053, +.10}. The usable objects lost or gained and the rooms are printed; no height is compared between rooms.
7. **Also printed:**
   - counts per class, per room type and per step-1 class;
   - test photos in usable rooms;
   - how many of the 157 Table 5 blocks (photo // 8) the usable rooms touch;
   - instance counts in the 654 test photos of every raw class whose name holds table, counter, desk, island or door.

## 3. The ruler's noise where a truth error cannot enter
- **(i) Two objects, one photo** (σ_obj; a truth error of one scale per photo cancels).
  - Per (room, class): the photo with ≥ 2 usable objects of that class whose usable objects of that class have the most measured pixels; its two largest objects (ties: lower instance).
  - One pair per (room, class); d = ln H_a − ln H_b.
  - σ_obj contains measurement noise plus part of the natural difference between two items. It is printed as description, never subtracted.
- **(ii) Two photos, one room** (σ_m; a truth error of one scale per room cancels).
  - Per room: the first class in the order of §2.5 with a usable object in ≥ 2 photos.
  - The two photos with the most measured pixels of that class; a photo's value is ln H of its largest usable object of that class.
  - One pair per room. When both photos show the same item, σ_m is measurement noise only: a lower bound of the non-truth noise between rooms.
- **For each:** σ = √(mean d² / 2) over pairs, with a 95% interval from 2,000 redraws of rooms (`default_rng([20261225, 1])`). Also the robust value (1.4826 x MAD(d) / √2) and the kurtosis of d.
- **(iii) iBims-1 with its laser truth:** not possible from disk. Its benchmark copy carries instance numbers without class names; the original plane masks are not on the cluster. Not done; it would need its own download yes. Its place is taken by the fixed prior σ_a of §4, and GO is conditional on that prior.

## 4. Go/no-go simulation (the spec's step-0 mark)
**Step 1's first reading, as modelled.**
- A room's value is y_r = t_r + a_r + m_r:
  - t_r ~ N(0, σ_T²), the truth error;
  - a_r ~ N(0, σ_a²), the room's item off its class and room-type standard (natural spread);
  - m_r ~ N(0, σ_m²), the measurement.
- Between rooms: S² ~ (σ_T² + σ_a² + σ_m²) χ²_df / df.
- Only the lower bound σ_m is subtracted. It is estimated from the M rooms of (ii): s_m² ~ σ_m² χ²_M / M.
- The upper end of a 95% interval (97.5% one-sided) of σ_T² + σ_a² comes from an MLS-type bound (Graybill-Wang form, without the cross term of the full interval for a difference of variances; its size at the boundary is checked, .025-.028 in the reviewer's check over df 5-80 and M 15-50):
  - U = (S² − s_m²) + √((S² (df / χ²_{.025, df} − 1))² + (s_m² (1 − M / χ²_{.975, M}))²);
  - with σ_m known: U = S² df / χ²_{.025, df} − σ_m².
- **Step 1 PASSES if U < .0375²**, i.e. a truth scatter of at most half the shared variance that a per-place truth error of .053 would fake (TB1/X19). Since σ_a is not subtracted, the natural spread counts against a PASS.
- The selftest checks the bound's size at the boundary: .028 with σ_m estimated, .024 known, against nominal .025. Version 1's plug-in bound gave .057-.083.

**The go/no-go (fixed now).**
- 20,000 simulated sets at σ_T = 0, σ_a = **.02** (a prior for the natural spread after class and room-type means, not measured), the measured σ_m, M, N and df (`default_rng([20261225, 2])`).
- **GO if P(PASS) ≥ .80 and M ≥ 15 rooms and df ≥ 5; NO-GO otherwise** (also when (ii) has fewer than 15 rooms).

**Printed beside, as description:**
- P(PASS | σ_T 0) for σ_a ∈ {0, .01, .02, .03} and bars .030 / .0375 / .045. The bar was set on Table 5's blocks of 8 photos, not on scenes; the scene-level bar is unknown until the shared error is recounted with scenes as places (§6).
- The σ_a at which GO flips.
- P(PASS) and P(lower end > bar²) at σ_T = .0375 and .053. The latter is *not* the spec's FLAG, which is the second reading (a covariance with the model error) and is not simulated here.
- The variant with σ_m known; a heavy-tailed variant at the kurtosis of the pairs of (ii); P(PASS | 0, σ_a 0) if σ_obj were subtracted.
- The literal reading of the spec (nothing subtracted).
- The spec's anchors under this model: at (60 rooms, .05) and (35, .03), P = .48 / .59 and .91 / .94 (estimated / known σ_m, σ_a 0, M = N, df = N − 5). So the spec's "about 80% at both" holds for neither; this go/no-go is stricter than the spec at .05 and more lenient at .03, as reviewer 2 worked out.

## 5. Stop rules and conduct
- **Stop** if: the sha256 differs; a class id does not match `names`; the photo or scene check fails; Gate A fails; the depth unit field is not 1.
- **One run.** A repeat only for a program error, named in the result with the first output kept.
- **Compute:** ilab3 CPU only, `nice -n 15`, ≤ .5 CPU h, the host's load checked before.
- **Output:** printed text only, copied into this folder as `out_step0.txt`; counts only, no list of scenes, photos or names.
- **The file stays** on ilab3 after step 0 (team lead's request).
- **Program:** `code/ml2_step0.py`, committed with these rules before the run. Its `selftest` uses made-up photos with known heights:
  - a pitched camera;
  - a 6° tilted top that must be rejected;
  - a door with an unmeasured top that must be rejected;
  - a dining/coffee pair;
  - planted scales per photo (cancel in (i)) and per room (cancel in (ii));
  - the room-value priority;
  - the MLS coverage.
- **Review:** one fresh check of this version against the code before the commit: no blocker or major; four minor points taken over (the bound's name, one seed for every cell of the go table, the early NO-GO prints its checks, an empty-room guard).

## 6. What step 0 and step 1 cannot show (carried to the result)
- **Only scale errors of the measured pixels.** Errors in filled pixels, or an error that is not one scale (e.g. a disparity offset, which a near table under-reads), escape the ruler.
- **A truth error shared by a whole room type** is removed with the room-type means.
- **The bar's unit.** .053 was measured with Table 5's blocks as places. Before step 1, the shared error should be recounted with the official scenes as places (bookkeeping on model errors, no ruler value).
- **Step 1's second reading** (the covariance of the ruler with the shared model error) has a confound. Models read object size, so a taller-than-standard table makes the model shrink the scene, which mimics a truth error. Step 1 must plan a control for it.
- **σ_a is a prior, not a measurement.** Its literature values are routed (Q-ML2). GO is conditional on it.

## 7. Answers to the two reviews
**Review 1 (code against rules).**
1. Wald bound anti-conservative: replaced by the MLS bound, coverage checked in the selftest (§4).
2. GO variant and M: GO uses estimated σ_m with M = rooms; known noise and the spec's anchors are printed, with the reason they differ.
3. M counted pairs: one pair per room in (ii), M = rooms; (i) one pair per (room, class).
4. Over-subtraction: only σ_m (the lower bound) is subtracted; σ_obj is description.
5. `names`: checked, stop on mismatch.
6. Door top: the top must be measured, the label border is taken from the data, and |p2| ≤ .15.
7. Top-set bias: re-centred median; tilt ≤ 5°.
8. Door −2%: per-column top edge (selftest 2.028 of 2.03 m).
9. Windows: widened (.30-1.40, 1.60-2.80), and the selection under planted scales is printed.
10. Gate A NaN: a non-finite ratio fails, and measured pixels require a finite benchmark pixel.
11. Unit field: checked.
12. Mismatches: the seeds named as in the code, df ≥ 5 in §4, M ≥ 15 rooms, floor trimming worded as coded, 654 asserted.
13. Selftest: the grouping is in functions, with the cases of §5.
14. df: one object per room (§2.5), so df = N − G fits step 1.

**Review 2 (design).**
1. The noise between rooms is not σ_obj: the model now has σ_m (subtracted, lower bound) and σ_a (a fixed prior, not subtracted), with the flip point printed.
2. The bar's unit: the bar sensitivity is printed and the recount with scenes as places is named as a step-1 prerequisite (§6). Not done here: it needs the shared-error count (TB1/X19 definitions), outside step 0's scope.
3. Duplicate pairs: one pair per room (ii) and per (room, class) (i).
4. The room value: one object per room, fixed (§2.5).
5. Heavy tails: the MLS bound plus a heavy-tailed variant at the measured kurtosis. Step 1 should use a room bootstrap.
6. "P(FLAG)": renamed (§4); the covariance confound is named for step 1 (§6).
7. Selection: windows widened, and the selection under planted scales is printed.
8. Measured pixels only: stated (§6), and the filled share printed.
9. iBims-1: dropped with the reason, replaced by the prior; GO is conditional.
10. `names`: checked, and the raw classes printed.
11. Anchors: printed and explained (§4).
12. Wording, coverage and selftest: taken over; STEP0_STATUS is marked superseded.

## 8. Forecast (written before any height is computed; version 1's, updated for the stricter model)
- Usable rooms N: 60-110 (60%). Rooms with a two-photo pair M: 30-90 (60%). σ_m .005-.02; σ_obj .03-.07.
- **GO: 40%.** Lowered from 50%, because σ_a = .02 is not subtracted and the bound is now exact.
- If NO-GO, the cause is most likely σ_a's prior and df, not σ_m.
