# X23 programs: notes on how RULES.md was turned into code

Written 2026-12-24 with the programs, before any photo of X23 went through the model. RULES.md is unchanged.
**Repaired after review round 1** (last section of this file). Where that section differs from the choices below (14, 15, 17, 19, 20 and
the two points for the reviewer), it replaces them. The builder's original files are kept in `repair_r1/before/`. Nothing here ran a depth model,
loaded weights, contacted the cluster or downloaded anything; every test is synthetic, on the Mac's CPU.
**Changed for the G2 in-job reference** (team lead, 2026-12-24; section "G2 in-job reference" at the end). It replaces choices 9, 10, 11 and 14,
R5 and note 10 of the first repair, and every pass count above (now 12 per photo, 480 in all; hard stop 240 s).

## Files
| File | What it does |
|---|---|
| `x23_frames.py` | All arms of section 2 from one stored photo. T and L come from X17's own `frames` (`research_autonomy/code/x17/steps.py`, imported). The other arms are built from T: SW, MI, GR, ID, HC, P2, P43, and RC (the re-crop for G6). Each arm gives the image, the truth, K (true focal and principal point), tokens, a pixel map back to the photo, content codes and the windows. |
| `x23_solve.py` | The window solve, MoGe's own whole-frame solve, the step-0 identity predictor (stored pixels and full map), and the estimands v, ln m and e. It calls MoGe's pinned `recover_focal_shift`, `solve_optimal_focal_shift` and `solve_optimal_shift`, imported. |
| `x23_step0.py` | Step 0 (a) on X17's points and records, and (b) the R4.A description. Paths are arguments. |
| `x23_run.py` | Step 1 on the cluster. Also `--dry-run` (fake model, synthetic photos) and `--verify` (reads back the stored maps). |
| `x23_analyze.py` | Gates G1-G6, estimands, effects, shares, rho, marks, both verdicts, the drive bootstrap, 2011_09_26 alone, leave-one-day-out, and the answer. |
| `x23_selftest.py` | Local synthetic tests: 77 checks, about 80 s, at first; 119 checks, about 145 s, after the repair. All pass (`selftest_out/*.log`). |
| `x23_paths.py` | Finds the read-only code on the Mac (repository layout) and on the cluster (`$VO/code/ra`, `$VO/code/x17`, `$VO/code/third_party`), with environment overrides. It stops Python writing bytecode into those folders. |
| `x23_cv2_standin.py` | A numpy stand-in for the few OpenCV calls. It is used only when `cv2` cannot be imported (the Mac's `~/.venvs/orin` has no `cv2`). A real run refuses to start while it is active. |

## Order on the cluster (after the owner's yes; the commands are not run here)
1. `python x23_selftest.py`: CPU, about 2 minutes, no model. It must pass with the real OpenCV. On the Mac the loader's warp was tested only through the stand-in.
2. Step 0: `python x23_step0.py $VO/results/x17/records.jsonl $VO/results/x17/points $VO/results/r4/lens --out <out>/step0.jsonl`.
3. Step 1: `python x23_run.py $VO/code/x17/kitti40.json <out> --x17 $VO/results/x17/records.jsonl` (GPU on ilab3, hard stop 240 s by default since the G2 change; `--x17` feeds only the cross-GPU description). Then `python x23_run.py --verify <out>`.
4. `python x23_analyze.py <out>/records.jsonl --x17 $VO/results/x17/records.jsonl --json <out>/analysis.json` (G2 reads the in-job X17 reference lines from records.jsonl).
5. Copy `records.jsonl` (and the printed outputs) into this folder. The maps stay on the cluster.

## Choices where RULES.md was not exact (the closest faithful reading; also returned as rule ambiguities)
1. **Units of v.** The loader's turned frames do not keep the photo's pixel size. On the synthetic 2011_09_26 calibration, T's true focal is 736.0 px and L's is 731.9 px, against the photo's 721.5 px. X17's T36 records give a true fov of 80.36 deg against 81.44 for W. "In the original photo's pixel units" is implemented as f_orig = f_frame_px x f_photo / f_frame_true, so v = ln(f_orig / f_photo) = ln(f_px / f_frame_true). Rays are measured from each frame's true principal point.
2. **L's window in T** is L's field of view expressed in T's pixels: about 754 x 375 T pixels, not 750 x 375, because L's pixels are about 0.55% larger. It is rounded to whole pixels with equal margins. The selftest shows that L's rays and T's rays agree inside the window to within 0.0001 photo pixel.
3. **Window solve.** MoGe's own steps are applied to the window's pixels only: the window crop is downsampled to 64 x 64 by nearest neighbour, the model's mask (p > .5) is applied, and MoGe's least-squares solve is run. uv is measured in units of the whole frame's half diagonal. The window is therefore sampled more densely than MoGe's whole-frame grid samples it. On the whole frame this reproduces `recover_focal_shift` exactly (G4).
4. **e_U** uses the shift from the window's own focal-and-shift solve. **e_K** and **e_X** use the shift solved on the window with the true focal and with 1.10 times the true focal.
5. **HC** has the whole-row count nearest to L's area at T's width: 226 rows of 375 (226.45 exactly). Its area is 280,692 against L's 281,250, so "equal area" holds to within half a row. The middle-rows cut is then one row asymmetric (74 rows above, 75 below), which puts the optical centre half a pixel off the frame centre. The solve measures rays from the true centre. HC's shape is 5.50:1, and the two cuts move ln(shape) by -0.504 and +0.506.
6. **P2 and P43** use the row count nearest to width/aspect. For 375 x 1242 that is 621 (123 + 123) and 932 (278 + 279). Mirroring is numpy `symmetric` (the edge row repeated). MI mirrors the same way at the window's edges.
7. **GR** is kept as float32 in 0..255 units, so that the sides equal the encoder's image_mean exactly (normalised value at most 6e-8). A uint8 frame cannot hold the mean exactly.
8. **SW donor.** The next photo in cohort order is searched cyclically. The 4 photos of 2011_09_29 and 2011_09_28 have no same-day donor from another drive. They get another day's photo, flagged `other_day`, and because that camera's T has another size it is resampled to the photo's T size with PIL Lanczos, flagged `donor_resized`. The other 36 photos get same-day donors.
9. **ID** goes through the model like every arm. G3 is judged on the input image (bit for bit, same dtype), because GPU arithmetic need not repeat bit for bit. The v difference ID - T is printed.
10. **Passes.** There are 10 frames per photo (T, L, SW, MI, GR, ID, HC, P2, P43, RC), so 400 passes rather than "about 340". X17 ran 440 settings in about 150 s.
11. **Hard stop.** GPU time is taken as the time of the network calls: one forward pass plus MoGe's own infer() for U, K and the x1.10 control, synchronised. The CPU solves after each pass, and the clock time, are logged but not counted. The default is 360 s.
12. **When U, K and the control are computed.** They are computed in the same job, right after each pass, on the full-resolution outputs. The half-size float16 maps and mask logits are stored for repeats. Redoing the L-window solve from the half-size maps moved v by at most .0025 in the dry run.
13. **Mask logits** come from a forward hook on the mask head, resized exactly as forward() resizes them. The run checks that sigmoid(logits) equals the forward mask.
14. **G2.** X17 stored no window score for T36. G2 therefore compares the frame-wide score: X17's `line` on infer()'s depth, the same code. It also compares infer()'s fov, for U and K. For L the frame is the window. G2 is required for every photo, not for the median photo.
15. **G4** checks, on T, the U focal (as the fov over the frame width), the U shift and the K shift (each times m).
16. **G5** uses the median photo, as X17's control did, and the window errors with the window shift solves, on T and on L.
17. **G6** compares the implied view in degrees over the width of L's window, in photo units. RC gets the same tokens per pixel as T: 2,186 tokens against L's 2,174.
18. **"No verdict if the cut effect's interval holds 0"** is applied to both verdicts, because rho's denominator is the cut.
19. **"Disagree"** means one verdict is content-* and the other shape-like, or one is shape and the other content-like. Then the answer is "not decided: the two verdicts disagree" and neither verdict is given.
20. **Day-dependent.** If verdict 1 changes when any recording day is left out, the answer is "day-dependent" (unless a gate fails or the verdicts disagree). Leave-one-day-out is printed for verdict 2 as well.

## Two points the reviewer should look at before the run (programs follow RULES.md as written)
- **Step 0's mark can fail through its own approximation.** The stored X17 points are the LiDAR truth pixels, which miss the top of the frame. MoGe's solve also uses the top rows, which are often farther away. In the selftest, on a synthetic map where the identity holds exactly on the full map (R = 1.00), the stored-like subset (no pixels in the top third) gives R = 1.32 [1.31, 1.33] for L36. Step 0 then prints "identity does not hold". Step 1's exact repeat on the full map (`ident` in the records, printed as description) does not have this bias.
- **Leaving out 2011_09_26 leaves 9 photos on 7 drives.** The intervals there will be far wider than on all 40, so verdict 1 is likely to change in that subset, and the answer is then printed as "day-dependent" by construction.

## Checks made here (synthetic)
- Frames: shapes, pixel maps against the loader's own warp (median 0.5 grey levels), L's rays against T's rays, the window, ID = T bit for bit, the fills, HC area, P2 and P43, RC, tokens per pixel, the donor rule, and a donor of another size.
- Solve: focal and shift recovered on the whole frame, on windows and with an off-centre axis. The whole-frame window equals `recover_focal_shift` (G4) on clean and on noisy maps.
- Identity: the full-map predictor matches D_obs within 0.2%. The step-0 program gives "holds" and "does not hold" on planted 1.0x and 1.5x cases.
- Analysis: planted shape, content camera level, content scene level, not decided (twice), no cut, rho not decided, disagreement, day-dependent and a failed gate each give their verdict. The mark boundaries were also tested.
- Dry run (fake model, 10 photos, 8 drives, 3 days): all six gates hold. A fake planted as shape gives "shape" / "shape-like"; as camera-level content, "content, camera level" / "content-like"; as scene-level content, "content, scene level" / "content-like". The hard stop exits with code 3 and leaves no half-written photo. 100 maps per run were read back with `require_saved`. A real run is refused while the stand-in is active.
- Nothing was written outside this folder by these programs. Every run had PYTHONDONTWRITEBYTECODE=1, and `x23_paths` sets `sys.dont_write_bytecode` before any import. Other sessions wrote Python 3.11 bytecode in `research_autonomy` while this work ran: x26, x27, x5_lens, x3_autopsy, x4_focal and c1_score; and, at 21:59, predict, train_c1, models and depth_guard together. X23 never imports predict or train_c1.

The dry runs show that the programs work end to end. They say nothing about MoGe-2.

## Repair after review round 1

Done 2026-12-24 by the repair agent, after `review_r1/REVIEW.md`. Nothing was run on a depth model, no weights were loaded, nothing was
downloaded and the cluster was not contacted. All tests are synthetic, on the Mac's CPU (`~/.venvs/orin`, cv2 stand-in). RULES.md was **not**
changed (sha256 still `ceea2b59...`). The programs now follow the review's proposed rule texts R1 to R8. So until the lead author writes
those texts into RULES.md, the programs and RULES.md differ in the points below. The builder's files before the repair are in
`repair_r1/before/` (with `SHA256SUMS`).

### Blocking issues
- **B1, verdict 2 (R1).** Changed in `x23_analyze.py`: `verdict2`, `disagree`, `answer`.
  - Verdict 2 is now "no verdict 2" if the interval of D_W holds 0, "aspect-driven" if rho <= -.5 with CI upper < -.2, and otherwise
    "no conclusion on the aspect". It never says "content-like".
  - Only one combination withholds the answer: verdict 1 content (camera or scene level) together with verdict 2 aspect-driven.
  - `V2_VETO = False` switches to the review's alternative, in which verdict 2 is description only. It is tested but not the default.
  - New description lines: D'_W, D'_H and rho' in the network's own units, g = ln(f_window / half diagonal of the frame fed). If the
    interval of D'_W holds 0, rho' is printed as "not defined".
  - Also new: what five mechanisms predict for rho and rho' on the frames actually fed (`predictions`). The two aspect laws are fitted
    to the observed cut.
  - Tests: planted cases, including shape with rho +.06, which now answers "shape"; a grid check that "content-like" never appears; the
    predictions on the 2011_09_26 camera with a cut of -.16.
    - Predicted rho (v) | rho' (g): aspect law in MoGe's unit +1.87 | -1.00 (the review's +1.90 used k rounded to -.54); content at camera
      level 0 | +.10; focal proportional to the width 0 | -.40; constant focal in MoGe's unit +.06 | not defined; v linear in
      ln(aspect) -1.00.
  - Two content-blind fakes were added to the dry run (`FakeMoGe` modes `diag` and `aspect`). Both give all gates holding, verdict 1
    "shape", verdict 2 "no conclusion on the aspect" and the answer "shape".
- **B2, step 0's mark (R2).** The mark is now applied in step 1 on the exact full-map repeat: `x23_analyze.identity`, records `ident`
  of T and L.
  - R = drive-equal mean D_obs / drive-equal mean D_pred. "Holds" if the interval lies inside [.8, 1.2] for both T and L. "Does not
    hold" if it lies wholly outside for either. Otherwise "not decided".
  - It is also printed on 2011_09_26 alone and with each day left out. Day dependence follows the R8 rule.
  - `x23_step0.py` now prints its stored-point reading as description only and says why.
  - Tests: planted exact, L x1.5 and a wide spread give "holds", "does not hold" and "not decided". Every dry run gives "identity holds".
- **B3, G4 (R3).** G4 now compares the whole-frame window solve with what MoGe's own infer() returned in the same pass.
  - The fov must agree within .1 degree: `win.full.fov_frame` against `infer.fov_U`.
  - `frame.rel_U` and `frame.rel_K` are now computed from the window solve's own whole-frame shifts, no longer from a second
    `moge_solve` call. Each must be at most 1e-3 inside infer()'s own mask.
  - Kept as description: `rel_*_all` (every finite positive pixel), `rel_moge_*` and the window-vs-moge_solve shift differences.
  - Tests: G4 fails, with every other gate holding, when T's infer() fov is 5 degrees off, when its U depth is 20% off, and when one
    photo's K depth is .2% off.
- **B4, G6 (R4).** A new arm, RL (`x23_frames.resample_on_L`): T resampled bilinearly onto L's exact 750 x 375 grid along L's rays.
  - It has L's K, tokens, truth and pixel map, and is float32. The rows of L's view outside T (rows 0, 1, 373 and 374) take T's edge row
    and carry content code 1.
  - G6 now compares RL with L. RC is printed as description. There are 11 frames per photo, so 440 passes. RL is last in `ARMS`, so a
    photo counts as complete when its RL line is written.
  - Tests: RL equals an independent bilinear sample to within 1e-3 grey levels. Against the loader's own L the difference has a median of
    .55 grey levels.
  - With the aspect-law fake, G6 now holds (0.000 degrees), and RC's +.225 is printed as description.
  - G6 fails on planted faults: .6 degree on one photo, or .15 on every photo. RC 3 degrees off leaves G6 holding.

### The other rule texts
- **R5, G2.**
  - infer()'s fov is compared for U only.
  - The frame-wide error is compared for U and K.
  - Every record now carries the GPU's name. On X17's GPU (NVIDIA RTX A6000, from `results/x17/log.txt`) every photo must agree; on
    any other GPU the median photo must agree, and the largest difference is printed.
  - Tests: one photo .001 off fails on the A6000 and holds on another GPU. A .1 degree fov change in U fails; a 1 degree change in K is
    not judged.
- **R6.** `--verify` judges the half-size L-window v against .005 and exits 5 if v moves more than that or if a map has no record. In
  the dry runs the largest difference was .0024 to .0025.
- **R7.**
  - New: the shares are also printed without the photos whose SW donor is from another day (`sw_other_day`; description).
  - The other readings were already as R7 states them.
- **R8, day-dependent.** An answer is "day-dependent" only if the whole set gives a decided answer and leaving out one day gives a
  different decided answer. The subset's answer includes the veto.
  - If leaving out a day gives "not decided" or "no verdict", the whole-set answer stands, and the text names that day and gives the
    subset's shares.
  - Tests: three planted cases, one per branch.
  - The reviewer's no-day-effect simulation (`repair_r1/r1_tests_rerun.log`, lodo) now gives "day-dependent" in 0 of 60 runs in all 12
    scenarios; before the repair it was up to 50 of 60.
  - Verdict 2's own changes with a day left out are printed as description.

### Non-blocking notes
- **1. Orphan maps.** Maps are written as `.npz.part` and renamed only after the photo's lines are written. A hard stop deletes the
  unfinished photo's parts, and leftovers are removed at the next start. `--verify` skips maps that have no record and counts them.
- **2. Mask.** For the arms on T's pixels, v on L's window is also computed with T's mask (`win.L.v_Tmask`). The shares with T's mask
  are printed as a sensitivity line.
- **3. P2 and P43.** Pixels per token are printed: T 11.3, P2 14.6, P43 17.9 in the dry run. The line notes that resolution is
  confounded with the padding.
- **8. GPU name.** It is in the `run start` record and in every row. `torch.cuda.get_device_name` is called only when the device is
  cuda.
- **10. ID is kept.** RULES lists it as an arm. G3 is judged on the input, and ID - T is printed as a determinism line. It costs 40
  passes, about a tenth of the GPU time.
- **4, 5, 6.** No change needed.
- **7.** A RULES suggestion for section 0, passed on to the lead author.
- **9.** T's D_obs is small, so R_T's interval may be wide. Passed on with R2.

### Pass count and time
There are now 440 passes, against "about 340" in RULES and 400 in R7. X17 ran 440 settings, with 2 or 3 infer() calls each, in about
162 s on the A6000. X23 makes 3 infer() calls per pass, so the 360 s hard stop should hold, but this is not measured.

### Reruns
- `x23_selftest.py`: 119 of 119 checks pass, exit 0, 145 s (`selftest_out/selftest.log`; dry-run logs `selftest_out/dry_{shape,camera,scene,diag,aspect}.log`).
- The reviewer's `r1_tests.py` against the repaired programs: a verbatim copy, `repair_r1/r1_tests_copy.py`, so that its outputs go to
  `repair_r1/` and the reviewer's files stay untouched. Result: 16 lines as expected, 20 descriptions, 1 issue (`repair_r1/r1_tests_rerun.log`).
  - The one issue is the stored-point bias of step 0 itself, which no program change removes. That is why the mark now lives in step 1.
  - G4 now fails on the reviewer's 5-degree fault. Both content-blind fakes answer "shape". The aspect-law fake passes G6. After a hard
    stop `--verify` runs, with 0 orphan maps.

### Unchanged
The estimands (v, ln m, e_U, e_K), the fills, the windows, HC, P2 and P43, the shares and verdict 1's marks, the bootstrap, G1, G3 and G5,
the device helper, depth_guard, the weight check and the refusal of a real run under the stand-in.

## Repair after review 2

Done 2026-12-24 by a repair agent after `review_r2/REVIEW.md`, implementing the author's decisions on RC1 and RC2. Synthetic tests only, on
the Mac's CPU (`~/.venvs/orin`, cv2 stand-in). No model, no weights, no downloads, no cluster, no git. RULES.md, `review_r1/`, `review_r2/`
and `repair_r1/` were not touched (RULES.md is being rewritten by the lead author; its sha256 changed from `ceea2b59...` to `e636bccb...`
during this repair, not by the repair). The files before this repair are in `repair_r2/before/` (with `SHA256SUMS`). `x23_run.py`,
`x23_frames.py`, `x23_solve.py`, `x23_step0.py` and `x23_paths.py` are unchanged.

### RC1, the mark and verdict 1 (`x23_analyze.mark`, `verdict1`, new constant `GREY`)
- "high" = share >= .5 with CI lower > .3 (unchanged). "low" = |share| <= .2 with the whole CI inside (-.35, .35). Otherwise "middle".
  A share far below 0 is "middle", never "low". A NaN share is "middle".
- **shape** = MI low, SW low and GR not high. If MI and SW are low and GR is high, verdict 1 (and so the answer) is
  "not decided: grey sides move the guess as far as the cut does (MI and SW low, GR high)".
- content, camera level and content, scene level are unchanged. Everything else is "not decided". No verdict if the cut's interval
  holds 0 (unchanged).

### RC2, verdict 2 is description only (`verdict2`, `answer`, `run`, `predictions`, `report`, `main`)
- `V2_VETO` and `disagree()` are deleted. `answer()` returns verdict 1, or "no verdict: a gate fails". No switch is left.
- Labels (constants `V2_NONE`, `V2_OPP`, `V2_NOT`): "no label: the width cut's interval holds 0"; "opposite direction" if rho <= -.5 with
  CI upper < -.2; otherwise "not opposite". The old cause names are never printed.
- The final block prints "verdict 2, height cut vs width cut (description only; it never changes the answer): <label>" and, once, the
  note `V2_NOTE`: "the label names a pattern, not a cause: 'opposite direction' fits an error that follows ln(aspect) and also content
  in the rows the height cut removes". The per-set lines say "verdict 2 (description)".
- Predicted rho lines: "content at camera level" is now "content in the sides only". The "v linear in ln(aspect)" line was already
  there; on the 2011_09_26 camera with a cut of -.16 it gives -1.00 | +.69 (now checked). The constant focal's g is printed as
  "not defined" instead of "+nan".
- R8 (day-dependent) compares verdict 1's answers only, because `answer()` no longer sees verdict 2. Verdict 2's changes when a day is
  left out stay a description line.
- The `--json` output has `v2_role` and `v2_note` in place of `v2_veto`.

### Self-test (`x23_selftest.py`)
- Updated: the verdict-2 boundaries and grid check (new labels), the planted cases (the former veto case now expects
  "content, camera level"), the former V2_VETO-off check (now: no `V2_VETO`, no `disagree()`, and `answer()` gives verdict 1 for every
  verdict 2), the predictions check (RC2 labels and order, +.69 in g, constant focal not defined), and the dry-run expectations.
- New: the two-sided "low" (-.81 [-.84, -.78] middle; .1 [-.3, .3] low; .1 [-.4, .3] middle; the lower boundary; NaN). Five planted
  verdict-1 cases on the cohort's 28 drives with a cut of -.17: MI -.81 / GR -.79 / SW -.01, MI -1.01 / GR +.81 / SW -.01 and
  SW -1.01 / MI +.99 / GR +1.01 give "not decided"; GR +1.01 with MI and SW at 0 gives "not decided" with the grey text; all three at 0
  give "shape". Review 2's "bottom rows" dry run, ported (`bottom_fake`, `bottom_photo`, `dry_bottom`; log `selftest_out/dry_bottom.log`).
  A search of every captured output and every log and json written by the run for the three old verdict-2 names.
- Result: 127 of 127 checks pass, exit 0, 214 s (`selftest_out/selftest.log`). The diag and aspect fakes still answer "shape".

| dry run | verdict 1 | verdict 2 (description) | ANSWER |
|---|---|---|---|
| shape | shape | opposite direction | shape |
| camera | content, camera level | not opposite | content, camera level |
| scene | content, scene level | not opposite | content, scene level |
| diag | shape | not opposite | shape |
| aspect | shape | not opposite | shape |
| bottom (review 2) | content, camera level | opposite direction | content, camera level |

### Review 2's tests, rerun
A verbatim copy, `repair_r2/r2_tests_copy.py` (same sha256 as `review_r2/r2_tests.py`); outputs in `repair_r2/`. Result: 20 as expected,
0 issues, 8 descriptions, exit 0, 64 s (`repair_r2/r2_tests_rerun.log`). All 6 former issues (4 marks cases, 2 bottom cases) are resolved.
Two wording leftovers in that copy, not program issues: its bottom lines still say "V2_VETO True / False" (it sets a module attribute
that nothing reads; both runs are identical), and its lowsim "one-sided" column now calls the two-sided `mark` (176/200 in both columns
at noise .10).

## G2 in-job reference (team lead, 2026-12-24)

Done 2026-12-24 by a repair agent, as the lead author and the team lead decided: step 1 can no longer run on X17's GPU (rlab7, A6000); it
runs on ilab3 (RTX 4500 Ada). Synthetic tests only, on the Mac's CPU (`~/.venvs/orin`, cv2 stand-in). No model, no weights, no downloads, no
cluster, no git. RULES.md, `review_r1/`, `review_r2/`, `repair_r1/` and `repair_r2/` were not touched (RULES.md already describes the change;
its sha256 moved while this work ran, not by it). The files before the change are in `repair_g2/before/` (with `SHA256SUMS`; the previous
`selftest_out/` is kept there as `selftest_out_before/`). Changed: `x23_run.py`, `x23_analyze.py`, `x23_selftest.py`, `x23_frames.py` (two
comment lines) and this file. `x23_solve.py`, `x23_step0.py`, `x23_paths.py` and `x23_cv2_standin.py` are unchanged.

### In-job X17 reference (`x23_run.X17Ref`, `x17_ref_setting`, `run`)
- After X23's arms of each photo, X17's own code reruns X17's settings T36 and Lp on the same photo with the network already loaded:
  `steps.frames` (the frames X23's T and L come from, `Fr['_photo']['x17']`), `steps.settings`, `steps.Model.__call__` (forward once,
  `infer()` for U and K on copies of it, `apply_mask=False`, `use_fp16=False`, `control=False`) and `steps.line(d, ok, g)` (no window, as X17
  scored T and L).
- X17's Model object is made with `object.__new__` (no second load): `g` is X23's loaded wrapper (`Net.g`; for the fake a
  `SimpleNamespace(m, dev)`), `net` the original bound forward, `kept = None`. During the call the model's forward is X17's `once`. A
  `finally` block puts `Net.once` back and clears `Net.kept`, `kept_low` and `low`, also when the call raises.
- Hook: the mask-head hook also fires in the reference pass. It only sets `Net.low` (a detached view; it changes no tensor). `Net.once` now
  clears `low` before X23's own forward, takes `kept_low` right after it and asserts that the hook fired. Tested: X23's T and L records and
  maps repeat exactly after reference passes.
- Records: one line per photo, setting and camera, kind `x17ref`: id, idx, scene, day, device, gpu, setting, frame, cam, tokens, fed, hw,
  fov (`infer()`'s), fov_true, sha_fed (the photo as fed; for the determinism description only), and `line()`'s new, n, n_truth, old,
  n_old. They hold no timing, so they repeat byte for byte.
- GPU time and the hard stop: each reference call is timed synchronised (forward and two `infer()` calls) and added to the same counter as
  the arms' passes. The hard stop is checked before every pass, the reference passes included. The STOPPED and DONE records give
  pass_seconds, ref_pass_seconds, passes and photos.
- A photo is complete only when its reference lines are made too: all its lines are written in one go, then its maps are renamed from
  `.part`. On resume `x23_run.complete()` needs every arm's line (ID's included) and the four reference lines. The "RL is last" rule is gone.
- Run start record: now also `cuda` (`torch.version.cuda`), `arms_fed`, `input_only`, `x17_reference`, `passes_per_photo`.
- Dry run: the in-job reference goes through the same fake network the same way. `x17_reference.jsonl`, made before the run by X17's Model
  on a separate copy of the fake, now stands in for X17's stored records (the cross-GPU description).

### G2 (`x23_analyze.gates`, `g2_pairs`)
- Every photo: X23's T against the in-job T36 and X23's L against the in-job Lp. `infer()`'s fov in U within .05 degree; X17's frame-wide
  'new' score (its own `line`) within .0005, in U and in K. Every photo must pass; NaN fails. A pair with no reference line, or with another
  hw, tokens or photo as fed, fails G2. There is no GPU condition: the A6000 / median-photo branch is removed.
- `x23_analyze.py` reads the reference lines from `records.jsonl`. `--x17` is now optional and feeds only the cross-GPU description.

### Descriptions printed after the gate lines (never gates)
- Determinism: X23's T against T36 (and L against Lp) is the same input through the same network twice. Printed: the largest |difference|
  of fov U, 'new' U and K (the numbers G2 uses), and on how many photos the two inputs are equal bit for bit (sha256).
- Cross-GPU: the in-job reference against X17's stored records (rlab7's A6000), same photo, setting and camera. Per quantity (fov U, new U,
  new K): the middle and largest |difference|, and how many photos exceed .05 degree or .0005 (also by setting). It is printed under a
  heading that says it is a description and not a gate, with the tolerances, the GPU name and the torch and CUDA versions from the run start
  record(s). The `--json` output carries both descriptions as `g2_description`.

### ID, passes, hard stop
- ID gets no pass and no map. Its input is still built. Its record line is input only (`input_only`, `sha_image`, `id_equals_T`,
  `same_pixels`, `gpu`), and G3 is judged on it as before. ID left `WIN_ARMS` and `TGRID`. The "ID - T" line is gone; the determinism
  description replaces it.
- Passes: 10 arms + 2 reference = 12 per photo, 480 for 40. The run log prints the plan at the start and the counted passes at the end.
  Per photo the network now runs 12 forwards and 34 `infer()` calls (it was 11 and 33). Not timed on a GPU; RULES section 7 expects about
  175 s of passes.
- `--verify`: ID has no map; a map of an input-only arm would count as a map without a record. It also prints how many records of arms fed to
  the model have no map. That count is printed only; the exit conditions are as in RULES.
- Default `--hard-stop` 240 s.

### Self-test
- Updated where the change made a check obsolete: the map count (100 per dry run, not 110), the hard-stop line count (11 arm lines and 4
  reference lines per written photo), the A6000 / other-GPU G2 pair (now it fails on both GPU names), the in-job reference used by the
  planted G4 fault, and the mask check (arms fed only). Every other check is unchanged.
- New: plan constants (10 arms, 2 settings, 12 per photo, 480, 240 s); X17's Model made on X23's network without a second load; one forward
  per reference setting; X17's numbers equal X23's T and L numbers on the same inputs; no leak from the reference pass into X23's passes;
  a reference call that raises (planted fake) still puts X23's wrapper back. Per dry run: 4 reference lines per photo (2 per camera) and G2
  holds; 12 passes per photo in the run log; no ID map, ID's line input only. G2 fails on planted faults: T's 'new' U .001 off on one
  photo (A6000 and RTX 4500 Ada names), L's fov U .1 degree off on one photo, L's 'new' K .0006 off, one reference line missing, no
  reference lines. G2 holds for .0004 in K and .04 degree in fov. The reference lines are byte-identical in a second dry run. The reference
  passes count in the hard stop (a reference pass planted at +100 s stops the run before Lp of photo 0, nothing written). The cross-GPU
  description prints with planted stored records .0002 away (0 photos beyond) and .001 away (10 of 10 beyond .0005), and every gate holds.
- Result: 158 of 158 checks pass, exit 0, 256 s (`selftest_out/selftest.log`, copy in `repair_g2/selftest.log`).

### Not changed, to note
- `review_r1/r1_tests.py` (and its copies) would now stop at ID's input-only line (no `infer`) if rerun, and it calls `gates` with the old
  arguments. It is a review record and was not edited.
