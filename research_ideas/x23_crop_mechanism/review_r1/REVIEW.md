# X23 review, round 1 (rules and programs, before the rules are frozen)

Written 2026-12-24 by a fresh reviewer agent. I read RULES.md, NOTES.md, every `x23_*.py`, X17's SPEC, RESULT and code
(`steps.py`, `after.py`, `judge.py`, `kitti40.json`), `models.py`, `depth_guard.py`, MoGe's pinned `v2.py`, `geometry_torch.py`,
`geometry_numpy.py` and the loader's `_process_instance`. I read X17's stored records (`results/x17/records.jsonl`) only to estimate
realistic noise. I ran no model, loaded no weights, used no cluster and no internet. I changed no builder file and not RULES.md.

**Summary.** The programs follow RULES.md closely. The self-test passes again (77 of 77). But four points would make a verdict wrong
or a gate meaningless. They need changes to the rules before freezing: verdict 2's labels, step 0's mark, G4 and G6.

## What I ran
- `x23_selftest.py` again: 77 of 77 pass, exit 0, 84 s (`review_r1/selftest_rerun.log`). The output matches the builder's logs except
  for clock times. The rerun overwrote `selftest_out/dry_*.log` and `dry_shape_analysis.json` with the same content. The builder's
  originals are kept in `review_r1/builder_selftest_out_copy/`.
- My own tests: `review_r1/r1_tests.py`, log `review_r1/r1_tests.log`. They use synthetic data and the builder's code, imported
  read-only. The content-blind fake models in the "prior" test run through the builder's whole dry-run pipeline (frames, passes,
  records, gates, analysis). Logs for those runs: `review_r1/dry_diag.log`, `dry_hfov.log`, `dry_aspect_n.log`.

## BLOCKING

### B1. Verdict 2 (height cut vs width cut) gives the label "content-like" to content-blind mechanisms, and its veto can hide a correct "shape" answer
- RULES says that shape predicts rho near -1 and that content at camera level predicts rho near 0. Matching the area does not match
  the quantity that MoGe's focal is measured in, which is half the frame's diagonal. The width cut changes the true focal in those
  units by +.431 (ln). The height cut changes it by only +.027. So any guess tied to the frame's size gives D_H near 0, and therefore
  rho near 0.
- Predictions for the 2011_09_26 camera, computed from the frame sizes and true focals:
  - constant focal in MoGe's units: rho = +.06;
  - focal proportional to the frame width: rho = .00;
  - shrinkage toward such a prior: about +.06;
  - an aspect law in MoGe's units, fitted to X17's cut of -.16: rho = +1.90;
  - an error v that is linear in ln(aspect): rho = -1.00. Only this model gives "shape-like".
- Verified through the builder's own pipeline (`r1_tests.py prior`) with two content-blind fakes.
  - Fake with a constant focal of 1.0 x the half diagonal: all gates hold. Shares are .00 / .00 / .00 and rho is +.06. Verdict 1 is
    "shape" and verdict 2 is "content-like". The final answer is "not decided: the two verdicts disagree".
  - Fake with the focal proportional to the width: the same outcome, with rho = .00.
  - In both runs the correct answer ("shape") is withheld, and a content-blind model is called content-like.
- Fix: see R1.

### B2. Step 0's mark sits on an approximation whose bias alone can give "does not hold"
- MoGe's K solve uses a 64 x 64 grid over the whole masked map. X17 stored only the LiDAR truth pixels, which miss the top rows.
- I built KITTI-like ray-cast streets (open road, facades at 5, 8 and 12 m) in which the identity holds exactly on the full map
  (full-map R = 1.000 in every case). The stored-like subset gives:
  - R = 1.02 to 1.19 for W36-like frames;
  - R = 1.11 to 1.31 for L36-like frames;
  - R outside [.8, 1.2] in 2 of the 8 cases (`r1_tests.py step0`).
  The builder's self-test shows the same effect: R = 1.32 [1.31, 1.33].
- The bias always pushes R up, and it is largest on L36, the setting that matters. "Identity does not hold" or "not decided" can
  therefore come from the approximation alone.
- Fix: see R2.

### B3. G4 cannot fail as implemented
- `x23_analyze.gates` compares the window solve with `moge_solve`, which is a second call of the same `recover_focal_shift`. Both
  calls run on the same forward() output.
- On T the principal point is exactly the frame centre, so the two calls are the same computation. On 5 noisy, non-pinhole maps the
  difference was exactly 0. The self-test shows 0.00e+00 too.
- I changed every dry-run record so that infer()'s fov was 5 degrees off and its depth 20% off the solve that v is built on. G4 still
  printed "holds", with 0.0000 degrees (`r1_tests.py g4`).
- G4 never looks at what MoGe's own infer() returned, although the records hold it (`infer.fov_U`, `frame.rel_U`, `frame.rel_K`).
- Fix: see R3.

### B4. G6 can fail because of the very effect under study, and then no verdict is given
- RC is T's 754 x 375 crop (aspect 2.011, T's pixels). L is the loader's 750 x 375 frame (aspect 2.000, pixels 0.55% larger). L's view
  also spans 377.08 T rows, but T has only 375 rows (`r1_tests.py window`). RC is therefore not "exactly L's pixels", as RULES says.
  Both frames get the same 33 x 66 token grid.
- With a content-blind fake whose focal follows the aspect (k = -.54, fitted to X17's cut), G6 FAILS: the drive-equal mean is
  +.225 degrees against the .1 allowed, so the answer is "no verdict: a gate fails" (`dry_aspect_n.log`). With the constant-diagonal
  fake, G6 gives +.078 of the .1 allowed. With the builder's content-reading fakes it gives .001.
- So G6 passes or fails depending on the mechanism, not only on errors in the X23 geometry. It would remove verdicts selectively in
  the "shape" case.
- Fix: see R4.

## Changes the RULES need before freezing (proposed wording)

**R1 (B1), section 2, paragraph "Height cut vs width cut", and section 3, the verdict-2 bullet.** Replace with:
> **Height cut vs width cut (its own mark, section 3).** D_W = v_L - v_T (L's window pixels), D_H = v_HC - v_T (HC's pixels),
> rho = drive-equal mean D_H / drive-equal mean D_W. A guess tied to the frame's size or to MoGe's half-diagonal unit gives rho near 0,
> and so does content at camera level. rho near -1 is expected only if the error v itself moves linearly with ln(aspect). rho is also
> printed in the network's own units: g = ln(f_window / half diagonal of the frame fed), D' = D + ln(f_true,arm / n_arm) -
> ln(f_true,T / n_T). Expected values on the 2011_09_26 camera: aspect law in MoGe's units -1.00 in g (+1.90 in v); content at camera
> level +.10 in g (0 in v); focal proportional to the width -.40 in g (0 in v); constant focal in MoGe's units: no cut in g (+.06 in v).

> **Height vs width (second verdict, its own mark):** no verdict 2 if the interval of D_W holds 0. **aspect-driven** if rho <= -.5
> with CI upper < -.2. Otherwise **no conclusion on the aspect**. "Content-like" is never printed. Verdict 2 changes the answer in one
> case only: if verdict 1 is content (camera or scene level) and verdict 2 is aspect-driven, the text says so and gives neither as the
> answer.

- Also update the forecast line "height vs width content-like 55%, shape-like 15%, not decided 30%".
- A simpler alternative: make verdict 2 description only, print rho and rho' with the predictions above, and drop the veto.
- Code: `verdict2`, `disagree` and `answer` in `x23_analyze.py`; add D' and rho' to the printout.

**R2 (B2), section 1 (a), the Mark.** Replace with:
> **Mark (applied in step 1):** on the exact full-map repeat of step 1 (records 'ident', T and L): R = drive-equal mean D_obs /
> drive-equal mean D_pred. **Identity holds** if the 95% drive-bootstrap interval of R lies inside [.8, 1.2] for both T and L. It
> **does not hold** if the interval lies wholly outside [.8, 1.2] for either. Otherwise it is **not decided**. Step 0 (a) on X17's
> stored points is description only. Those points are the LiDAR truth pixels, which miss the top rows. On synthetic maps where the
> identity holds exactly, they gave R = 1.02 to 1.32.

- Code: `identity_lines` gets the mark. `x23_step0.verdict` is printed as description.

**R3 (B3), section 4, G4.** Replace with:
> G4: on T, for every photo, the window solve run on the whole frame reproduces what MoGe's own infer() returned in the same pass.
> The focal, as infer()'s fov, must agree within .1 degree. The U and K depth maps, (z_net + shift) m from the window solve's shifts,
> must agree with infer()'s depth maps within a largest relative difference of 1e-3.

- Code: compare `win.full.fov_frame` with `infer.fov_U`. Gate on `frame.rel_U` and `frame.rel_K`. Keep the existing
  window-vs-moge_solve shift check.

**R4 (B4), section 4, G6.** Replace with:
> G6 (planted case with a known answer): the X23 frame code resamples T onto L's exact pixel grid (750 x 375, L's intrinsics, bilinear;
> the about one row of L's view outside T at the top and bottom is filled with T's edge row). Fed with L's tokens, it gives an implied
> view (window solve) within .5 degree of the L arm's for every photo, and within .1 degree on the drive-equal mean. T's 754 x 375 crop
> (RC) is printed as description.

**R5, G2 (impossible as written).**
- X17 stored a window score only for A0, W18 and W36, not for T36 or Lp (checked in X17's records). Replace with:
> G2: T and L reproduce X17's T36 and Lp records. infer()'s fov must agree within .05 degree (U only; in K the fov is the input). The
> frame-wide error (X17's 'new' score, by X17's own `line`) must agree within .0005, U and K, on every photo. The GPU model is logged.
> If it is not X17's (NVIDIA RTX A6000, rlab7), G2 is judged on the median photo, as X17's gates were, and the largest difference is
> printed.

**R6, section 2, stored outputs.**
> U, K and the x1.10 control are computed in the same job, on the full-resolution outputs, and written to the records. The
> half-resolution float16 maps and the mask logits stay on the cluster for checks; recomputed from them, the L-window v agrees within .005.

**R7, the remaining ambiguities, made explicit.**
- v = ln(f_window / f_true), with both focals in the frame's own pixels and rays from the frame's true principal point. v has no unit.
  Degrees are reported over L's window width, in the photo's pixel units.
- L's window in T is L's view in T pixels, rounded with equal margins: 754 x 375 on 2011_09_26 and 744 x 370 on the 1226 x 370
  cameras. L's view reaches about one T row beyond T at the top and the bottom.
- HC uses the whole-row count nearest to L's pixel area (226 of 375 rows).
- 10 frames per photo give 400 passes.
- GPU time means the synchronised network pass and MoGe's own infer() calls (U, K, x1.10). The X23 window solves are not counted.
- G3 is judged on the input image, bit for bit. ID - T on v is printed.
- G5 uses the median photo.
- SW: the 4 photos of 2011_09_28 and 2011_09_29 have no other drive on their day. Their donor is the next photo from another day,
  resampled to T's size with PIL Lanczos and flagged. These photos stay in every estimate, and the shares are also printed without them.

**R8, day-dependent (section 5).**
- As coded, a whole-set "not decided" becomes "day-dependent" if a subset happens to be decided. The builder's own self-test case
  "day-dependent" shows this.
- Leaving out 2011_09_26 leaves 9 photos on 7 drives. I simulated with no day effect, using X17's per-photo spread for the cut
  (sd .029) and fill noise of .03, .06 and .10 (`r1_tests.py lodo`, 60 runs each). The answer came out "day-dependent" in:
  - 0 of 60 runs at noise .03;
  - 7 of 60 at noise .06;
  - 35 of 60 at noise .10 for camera-level content;
  - up to 50 of 60 when MI's share is .6.
  For a planted "shape", the verdict with 2011_09_26 left out changed in 0, 17 and 40 of 60 runs at the three noise levels. B1's veto
  then hid the answer. Proposed wording:
> A verdict is printed as **day-dependent** only if the whole set gives a decided verdict and leaving out one recording day gives a
> *different decided* verdict. If leaving out a day only gives "not decided" or "no verdict", the whole-set verdict stands, and the text
> names that day and gives the subset's shares.

- If the author prefers the stricter rule, keep it, but state the expected rate above next to it.

## Non-blocking notes
1. After a hard stop, the unfinished photo leaves map files that have no record. `--verify` then stops with `KeyError: (1, 'GR')`
   (verified, `r1_tests.py stop`). Fix: write the maps under a temporary name and rename them after the photo's records are written,
   or make verify skip photos that have no records.
2. v uses each arm's own mask. A fill that only turns the mask off for 60 px at the window edges moved v by +.007 on a non-pinhole map.
   That is about 4% of X17's cut, too small to cross a mark. A printed sensitivity line with T's mask applied to every arm would rule
   the effect out.
3. P2 and P43 at 3,600 tokens are fed at 14.8 and 17.9 pixels per token, against 11.4 for T. That confounds a description arm with
   resolution; X17 found that 1,800 instead of 3,600 tokens moves e by .028 (U). Say so in the description.
4. Token grids, from MoGe-2's own rounding: T 33 x 109, L 33 x 66, RC 33 x 66, HC 20 x 109. All four get 11.3 to 11.4 pixels per
   token, so the claim of equal tokens per pixel holds.
5. The window solve is correct off-centre. With rays from the true centre it recovers a planted 700 px focal exactly on the whole
   frame, L's window, HC's rows and a corner part. Rays from the frame centre would bias v by +.012 to +.067 on a W-like frame. This
   matters only for step 0 (W36), where MoGe's centred assumption is used on purpose. HC's half-pixel offset changes v by .0005.
6. Fills that change the map only outside the window leave the window v exactly unchanged (difference 0), whether the outside is
   another focal, junk or negative z. On a non-pinhole map, v depends on the window (whole frame -.060, L's window -.075, HC's rows
   +.010). The rules already compare every arm on the same window.
7. X17's own S36 is the middle strip at the whole photo's shape and C's width. Its whole-frame U-mode v is -.187, against W36 -.041
   and C36 -.220 (X17's records; S36 has more tokens per pixel). This already speaks against an error set by the aspect alone. Section
   0 could cite it as prior, exposed evidence.
8. Log the GPU name (`torch.cuda.get_device_name()`, only when the device is cuda) in the `run start` record.
9. Step 0 for W36: D_obs is small (about +.37 m), so R is a ratio of small numbers and its interval will be wide.
10. ID costs 40 passes and is used only for a printed determinism line, because G3 is judged on the input. Keep it or drop it; the
    choice should be written down.

## Checked and found faithful
- The arms, their shapes and the windows.
- SW, MI and GR change only the sides. ID equals T. HC's area, P2, P43 and RC.
- Tokens per pixel.
- v, ln m and e, with the K shift solved on the window, and the sign of v.
- Shares are computed as ratios of drive-equal means. rho follows section 2 as written.
- The marks and their boundaries, and verdict 1's logic.
- The bootstrap: 28 drives redrawn by multinomial counts, 10,000 times, seed 20261225, with the same draws within a photo set. Every
  difference is paired by photo.
- 2011_09_26 alone and leave-one-day-out are printed.
- G1, G3 and G5 are implemented as stated.
- The device helper is used, and torch.cuda is called only when the device is cuda.
- depth_guard.check runs on every infer() depth, and require_saved on the stored maps. The weight sha256 is asserted. A real run is
  refused while the cv2 stand-in is active.
- My runs wrote nothing outside this folder. The new bytecode elsewhere is cpython-315, written by other sessions; the orin
  interpreter is 3.11.
