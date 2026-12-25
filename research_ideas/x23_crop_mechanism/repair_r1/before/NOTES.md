# X23 programs: notes on how RULES.md was turned into code

Written 2026-12-24 with the programs, before any photo of X23 went through the model. RULES.md is unchanged. Nothing here ran a depth model,
loaded weights, contacted the cluster or downloaded anything; every test is synthetic, on the Mac's CPU.

## Files
| File | What it does |
|---|---|
| `x23_frames.py` | All arms of section 2 from one stored photo. T and L come from X17's own `frames` (`research_autonomy/code/x17/steps.py`, imported). The other arms are built from T: SW, MI, GR, ID, HC, P2, P43, and RC (the re-crop for G6). Each arm gives the image, the truth, K (true focal and principal point), tokens, a pixel map back to the photo, content codes and the windows. |
| `x23_solve.py` | The window solve, MoGe's own whole-frame solve, the step-0 identity predictor (stored pixels and full map), and the estimands v, ln m and e. It calls MoGe's pinned `recover_focal_shift`, `solve_optimal_focal_shift` and `solve_optimal_shift`, imported. |
| `x23_step0.py` | Step 0 (a) on X17's points and records, and (b) the R4.A description. Paths are arguments. |
| `x23_run.py` | Step 1 on the cluster. Also `--dry-run` (fake model, synthetic photos) and `--verify` (reads back the stored maps). |
| `x23_analyze.py` | Gates G1-G6, estimands, effects, shares, rho, marks, both verdicts, the drive bootstrap, 2011_09_26 alone, leave-one-day-out, and the answer. |
| `x23_selftest.py` | Local synthetic tests: 77 checks, about 80 s. All pass (`selftest_out/*.log`). |
| `x23_paths.py` | Finds the read-only code on the Mac (repository layout) and on the cluster (`$VO/code/ra`, `$VO/code/x17`, `$VO/code/third_party`), with environment overrides. It stops Python writing bytecode into those folders. |
| `x23_cv2_standin.py` | A numpy stand-in for the few OpenCV calls. It is used only when `cv2` cannot be imported (the Mac's `~/.venvs/orin` has no `cv2`). A real run refuses to start while it is active. |

## Order on the cluster (after the owner's yes; the commands are not run here)
1. `python x23_selftest.py`: CPU, about 2 minutes, no model. It must pass with the real OpenCV. On the Mac the loader's warp was tested only through the stand-in.
2. Step 0: `python x23_step0.py $VO/results/x17/records.jsonl $VO/results/x17/points $VO/results/r4/lens --out <out>/step0.jsonl`.
3. Step 1: `python x23_run.py $VO/code/x17/kitti40.json <out> --x17 $VO/results/x17/records.jsonl` (GPU, hard stop 360 s). Then `python x23_run.py --verify <out>`.
4. `python x23_analyze.py <out>/records.jsonl --x17 $VO/results/x17/records.jsonl --json <out>/analysis.json`.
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
