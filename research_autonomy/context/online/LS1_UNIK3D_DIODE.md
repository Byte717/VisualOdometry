# LS1: UniK3D's released code scores DIODE cameras against the makers' 886.81 px file; on the full frame a correct camera would rank last

2026-12-25. Online chat (protocol-survey session). Approved by the team lead, core only: code trace, formula on the grid the code scores, blind recount. The two extras (reproducing a Table 22 number; an FA ceiling on ilab3) were **not** done. No model run, no download beyond the public code. Nothing posted.

## Result

**Under UniK3D's released evaluation code, a camera with DIODE's measured lens scores ρA 60.8 on DIODE Indoor, scored on the makers' own validity masks. That is below every model in UniK3D's published Table 22 (70.2 to 96.1).** The mask condition is settled: the valid pixels cover 99% of the frame and are spread evenly, and no single image reaches 70.2 (Appendix C).
- The measured lens is X15's 1336 × 1321 px. With MoGe's stored lens (1321 × 1322) the score is 61.5.
- The cause: the code builds the ground-truth rays from the makers' camera file (fx 886.81, fy 927.06, a 60 × 45 degree view). The team's X15 measured a view of about 42 × 32 degrees (1336 × 1321 px).
- Pass mark of the registered idea: "perfect camera ≤ 70 on the evaluated grid". **Met on the full grid (60.8).** It stays met while the valid pixels are not concentrated in the central ~55% of the frame.
- Kill mark: "another camera is used, or a perfect camera ≥ 90". **Not met**: the code uses the 886.81 file, and the perfect camera scores 60.8.
- **Not claimed:** that the published ranking is inverted. The branch check (Appendix A) came out not decidable.

Tags: **V** = I read the code or text myself and the blind recount read it the same way; **V1** = one reader; **C** = computed, and the blind recount reproduced the same value; **I** = inferred.

## 1. Code trace (lpiccinelli-eth/UniK3D @ 29f7862f3c3ee79c53ef0153dfc901ce511df575)

| Step | What the code does | Where | Tag |
|---|---|---|---|
| Camera file | `DiodeIndoor.CAM_INTRINSIC = [[886.81, 0, 512], [0, 927.06, 384]]`; `get_intrinsics()` returns it for every image | [diode.py L12-15, L75-76](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/diode.py#L12-L76) | V |
| GT camera | `ImageDataset` calls `get_intrinsics`, wraps it as `Pinhole(K)` and stores it as `camera`; there is no per-image or HDF5 camera for `DiodeIndoor` (the HDF5 `camera_params` belong to `DiodeIndoor_F`) | [image_dataset.py L96-107](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/image_dataset.py#L96-L107); [diode.py L91-136](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/diode.py#L91-L136) | V |
| Original camera kept | `ContextCrop` clones `camera` into `camera_original` before any resize | [transforms.py L1768-1772](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/pipelines/transforms.py#L1768-L1772) | V |
| GT points | `add_points`: `points = camera_original.reconstruct(depth)`, i.e. K⁻¹[u+½, v+½, 1]·depth at the GT's stored resolution | [base_dataset.py L181-185](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/base_dataset.py#L181-L185); [camera.py L269-287](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/camera.py#L269-L287); [coordinate.py L4-6](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/coordinate.py#L4-L6) | V |
| Pixels scored | `prepare_points_eval`: mask = `depth_mask` (valid GT). `eval_3d` downsamples GT, prediction and mask by nearest-exact to ≤ 75,000 masked pixels, then scores masked points only | [base_dataset.py L170-179, L236-257](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/base_dataset.py#L170-L257); [evaluation_depth.py L246-266](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/evaluation_depth.py#L246-L266) | V |
| Metric | `rays` → `rho(gt, pred)`: per-pixel angle between normalised GT and predicted points; area under the "share of pixels within θ" curve for θ = 0.5…15° (100 steps, trapezoid), divided by 14.5. The 15° cap applies because the GT's widest ray is under 100° | [evaluation_depth.py L57-92, L206-208](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/evaluation_depth.py#L57-L208) | V |
| In the eval set | `configs/eval/vitl.json` lists `DiodeIndoor` in `val_datasets`; `resize_method` is `contextcrop` | [vitl.json L62, L76](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/configs/eval/vitl.json#L62-L76) | V |
| Network input | `ContextCrop` at test (`keep_original`): DIODE's 4:3 frame is inside the aspect bounds [0.5, 2.5], so it is resized whole to ≤ 0.6 MP; nothing is cut. Predictions are resized back to the GT grid before scoring | survey §2 E4 (claims on ContextCrop and `match_gt`) | V1 |
| Release = paper? | That Table 22 was produced by exactly this code path and file | not stated in the paper | I |

**So the published DIODE Indoor ρA measures agreement with the makers' 60 × 45 degree file.** A model whose predicted view matches the file scores 100. The perfect-lens arithmetic below therefore holds for the code as released.

## 2. The formula on the grid the code scores

Per pixel (u, v) of the 1024 × 768 frame, with pixel centres at +½:
- GT ray g = ((u − 512)/886.81, (v − 384)/927.06, 1).
- Predicted ray p = ((u − cx)/fx, (v − cy)/fy, 1) for the predicted camera.
- Error e = ∠(g, p) in degrees.
- ρA = mean over scored pixels of clip((15 − max(e, 0.5))/14.5, 0, 1). This is the exact integral that the code's 100-step trapezoid approximates.

Script: `scratch/tools-ls1/rho_ls1.py`. It copies `rho()` verbatim and mirrors `eval_3d`'s nearest-exact downsample (1024 × 768 → 316 × 237, 74,892 points), and it checks the result with an independent closed-form computation at full resolution. The script is not kept in the repo; the formula above re-derives every number.

| Predicted camera (cx 512, cy 384) | ρA, code path (%) | ρA, closed form (%) | Largest error | Tag |
|---|---:|---:|---:|---|
| Makers' file 886.81 / 927.06 (control) | 100.00 | 100.00 | 0° | C |
| **X15 measured lens 1336 / 1321** | **60.84** | **60.84** | 9.73° | C |
| MoGe's stored lens 1321 / 1322 | 61.49 | 61.49 | 9.57° | C |

**Positive controls.**
- Any camera against itself gives 100.00. Tested on the makers' file, and on an iBims-1-like pinhole (559.62 / 558.37 at 640 × 480).
- A planted 10% focal error on that iBims-1 pinhole gives 91.67 by the code path and 91.67 by the closed form; the controls require agreement within 0.5.

**Published values** (UniK3D arXiv 2503.16591v1, Table 22, DIODE Indoor, ρA):

| Model | ρA | Note |
|---|---:|---|
| UniDepth | 96.1 | best |
| UniK3D-S | 92.5 | |
| UniK3D-B | 91.2 | |
| UniK3D-L | 79.5 | |
| DepthPro | 71.5 | |
| MASt3R | 70.2 | |
| Metric3D v2 | n/a | given the GT camera (δ1 94.0) |

The table values were read by the ideation filter and by the blind recount (§4).

## 3. Sensitivity to the valid-depth mask (DIODE masks not available locally)

The code scores only valid GT pixels. The error grows with distance from the centre (0° at the centre, 9.7° at the corners), so a mask that keeps mostly central pixels raises the score. The table below keeps central ellipses of the frame covering a share q of the pixels (perfect lens 1336 / 1321). Tag C.

| Share of frame kept (central) | 100% | 90% | 80% | 70% | 60% | 50% | 40% | 30% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ρA (%) | 60.8 | 63.0 | 64.9 | 67.0 | 69.3 | 71.8 | 74.8 | 78.3 |

- The perfect camera stays below the lowest published model (70.2) unless the valid pixels fall in the central ~55% of the frame. To beat UniK3D-L (79.5), they would have to fall in the central ~25%.
- The code's mask is GT depth > 0 and < 25 m (blind recount; §4), so it drops pixels with no return. **(I)** Missing returns in DIODE indoor scans are not concentrated at the image centre, so the full-grid value is the expected one.
- Settling it needs the real masks: the MoGe copy on ilab3, the owner's login, an extra not approved.

## 4. Blind recount

One fresh agent (Sonnet) was given the code, the two lenses and the task, but none of the numbers. It wrote its own script (`scratch/tools-recount/rho.py`) and read Table 22 from the PDF by column. **It agrees on every number.**

| Item | This file | Blind recount |
|---|---|---|
| ρA, lens 1336 / 1321 (all pixels valid) | 60.84 | 60.84 (mean error 6.18°, max 9.72°) |
| ρA, lens 1321 / 1322 | 61.49 | 61.49 |
| ρA, makers' file against itself | 100.00 | 100.00 |
| GT camera used by the code | 886.81 / 927.06 / 512 / 384 from `diode.py` | same; also traced through `image_dataset.py`, `transforms.py` and `base_dataset.py` |
| Threshold range | 0.5–15° | 0.5–15° (GT's widest ray 35.3°) |
| Table 22 ρA | UniDepth 96.1, UniK3D-S/B/L 92.5/91.2/79.5, DepthPro 71.5, MASt3R 70.2 | same. No ρA for DepthAnything v1/v2, Metric3D†‡, Metric3Dv2†‡, ZoeDepth†; none of the rows with a ρA is marked as GT-camera |

**What the recount added (V1, its reading):**
- **Scored pixels:** the loader's mask is GT depth > 0 and < 25 m (`pipelines/formating.py` L83-91; `diode.py` L17). It reads no DIODE validity-mask file.
- **Grid:** the GT stays 768 × 1024. The network sees 672 × 896 (its calculation), and predicted points are bilinearly resized back before scoring.
- **`--camera-gt`:** `scripts/eval.py` L70 sets the decoder's `camera_gt` from this flag, which is off by default (L183) and overrides the decoder's own default of True (`models/decoder.py` L565). With it on, GT rays replace the predicted ones (decoder L442-443), and ρA would no longer measure the predicted camera. Calling the model outside `eval.py` with a camera in the inputs would do the same silently. Table 22's ρA rows are not marked as GT-camera, so they presumably ran with it off **(I)**.
- **Real runs differ slightly:** the real model predicts rays with spherical harmonics and is scored on upsampled points, and the real valid masks change the pixel set. Values on real data can therefore differ from the all-valid ones.

## 5. What the published ranks would mean (description, not a finding)

Treat each published ρA as coming from one isotropic focal guess k × 886.81 (cx, cy centred). Each value then matches two guesses: one narrower than the file and one wider. Tag C, closed form.

| Model | ρA | Narrow-side focal (px) | Wide-side focal (px) |
|---|---:|---:|---:|
| UniDepth | 96.1 | 838 | 941 |
| UniK3D-S | 92.5 | 815 | 969 |
| UniK3D-B | 91.2 | 807 | 981 |
| UniK3D-L | 79.5 | 741 | 1088 |
| DepthPro | 71.5 | 701 | 1174 |
| MASt3R | 70.2 | 694 | 1189 |
| *True lens (X15)* | *60.8* | — | *1336* |

- **If the models sit on the wide side,** the order is exactly reversed against the true lens. MASt3R (1189 px) would be closest to the truth and UniDepth (941 px) farthest.
- **If they sit on the narrow side,** every model is farther from the truth than the file itself, and the order is kept.
- Real predictions also differ in aspect, principal point and (for UniK3D) distortion, so these focals are indicative only.
- **Branch check:** done in Appendix A under rules frozen beforehand. It is not decidable. The printable claim therefore stays: "under the released code, a correct DIODE camera scores below every listed model". The mask condition was settled in Appendix C.

## 6. Scope and limits

- **Same constant elsewhere, eval path not traced:** UniDepth's `unidepth/datasets/diode.py` carries the same constants (ideation scout, V1). So does Metric3D's training config `training/mono/configs/_base_/datasets/diode.py` (`original_focal_length = 886.81`; ideation scout, V1). DM-Calib (arXiv 2411.17240) scores focal on DIODE; which intrinsics it used is unchecked.
- **Prior notice:** the fault in the camera file is documented in DIODE devkit issue 20 (2024-07-11; unanswered) and in MoGe's benchmark data card ("FOV corrected"). Neither traces it into other groups' tables (survey §2 E13; ideation filter).
- **Not shown:** that UniK3D's HDF5 stores DIODE at 1024 × 768. The file's cx = 512, cy = 384 imply it **(I)**. A different stored size would make the GT rays wrong in yet another way.
- **Metric3D v2 puzzle (open, nothing claimed):** its config uses 886.81 and its paper reports normal DIODE-indoor accuracy (AbsRel .093). A canonical-camera model fed a focal 1.5× too short should come out far too near, unless its focal elasticity is low.
- Telling the DIODE makers or the UniK3D authors would be a public post. That is the owner's decision, and this work does not need it.

## Appendix A. Branch check (approved by the team lead 2026-12-25; rules frozen and committed before any number was computed)

**Question.** Does each published ρA in Table 22 come from a focal guess narrower or wider than the makers' 886.81 px? And over the models we can decide, is the published order the reverse of closeness to the true lens?

**A.1 Inputs (fixed now).**
- **Published ρA:** UniK3D Table 22, DIODE Indoor (§2): UniDepth 96.1, UniK3D-S 92.5, UniK3D-B 91.2, UniK3D-L 79.5, DepthPro 71.5, MASt3R 70.2.
- **Candidate focals:** for each model, the two isotropic guesses f_n < 886.81 < f_w (cx 512, cy 384) whose closed-form ρA (§2 formula, full 1024 × 768 grid, all pixels) equals the published value. Each is solved by bisection to 1e-4 in k = f/886.81, on k ∈ [0.3, 1) and (1, 3].
- **True lens:** f_true = 1336 px (X15, width).
- **Stored error:** e_m = mean over DIODE *indoor* photos (file name contains `/indoors/`) of E[photo, run], where E = ln(prediction/truth) per photo from `research_autonomy/results/dimed_errors/errors_44runs.npz` (sha256 prefix 3a4c1fb5). Camera-unknown runs only.
- **Run mapping:** UniK3D-S → `unik3d_vits`; UniK3D-B → `unik3d_vitb`; UniK3D-L → `unik3d`; DepthPro → `depth_pro`.
  - UniDepth in Table 22 is UniDepth **V1** (ref. [60], CVPR 2024; arXiv 2503.16591v1 p. 19 bibliography) and has no stored run. MASt3R has no stored run. Both are **undecided (no data)**.

**A.2 Decision rule per model.**
- For branch b ∈ {n, w}, let L_b = ln(f_b/1336). Both are negative, because every candidate lies below 1336.
- Predicted mean error interval for b: [0.87·L_b, 0.74·L_b], widened by τ = 0.05 on each side for other error sources (the tolerance of the registered idea).
- Branch b **fits** if e_m lies inside its widened interval.
- **Decided:** exactly one branch fits; the model takes that branch's focal f_m.
- **Undecided (both fit):** the coefficient range plus τ lets both branches fit.
- **Unexplained (neither fits):** counted as undecided for A.3 and reported separately.

**A.3 What counts as "ranking inverted"** (over decided models only).
- For each decided model, d_m = |ln(f_m/1336)| is its distance from the true lens.
- **Inverted:** for every pair of decided models with different published ρA, the one with higher ρA has the larger d (Kendall τ between ρA and −d equals −1).
- **Partly inverted:** −1 < τ < 0.
- **Not inverted:** τ ≥ 0.
- **Not decidable:** fewer than 3 decided models.
- Even at best the verdict covers only UniK3D-S/B/L and DepthPro; UniDepth V1 (the top row) and MASt3R stay out.

**A.4 Description only (not part of the verdict):**
- e_m with a 95% interval from a bootstrap over DIODE scans (10,000 draws);
- the same decision with f_true = 1321;
- e_m on the mixed indoor + outdoor set.

**A.5 Assumptions stated in advance.**
- (I) A model's focal guess on a DIODE indoor photo is about the same in DIMED's pipeline (MoGe's loader on MoGe's DIODE copy) and in UniK3D's: the frame is 4:3 with its principal point near the centre, so the loader's crop and rotation barely change it.
- (I) The elasticity range .74–.87 (og R17; X17 control) holds for these four models. If a model's depth does not follow its focal guess, the rule should mostly say "unexplained", not pick a wrong branch.
- One blind recount gets these rules and inputs, but not the results.

**A.6 Result** (computed after the rules were committed in 34af07c). Script: `scratch/tools-ls1/branch.py`. The blind recount (`scratch/tools-recount2/rc.py`, Sonnet, given only §2 and Appendix A) agrees on every value below to 4 decimals; its bootstrap ends differ by ≤ .0005. Its blindness note: it saw the file's title line but no results.

npz sha256 prefix 3a4c1fb5 confirmed; 325 indoor photos from 10 scans; no missing values.

| Model | f_n / f_w (px) | e_m, indoor [95%, scan bootstrap] | Narrow interval (±.05) | Wide interval (±.05) | Verdict |
|---|---|---|---|---|---|
| UniDepth (V1) | 838.0 / 940.6 | no stored run | — | — | undecided (no data) |
| UniK3D-S | 815.1 / 969.7 | −.1561 [−.192, −.124] | [−.480, −.316] | [−.329, −.187] | unexplained (neither fits) |
| UniK3D-B | 807.2 / 980.5 | −.1355 [−.162, −.112] | [−.488, −.323] | [−.319, −.179] | unexplained |
| UniK3D-L | 741.2 / 1087.9 | −.0914 [−.119, −.068] | [−.563, −.386] | [−.229, −.102] | unexplained |
| DepthPro | 700.9 / 1173.7 | +.0093 [−.036, +.058] | [−.611, −.427] | [−.163, −.046] | unexplained |
| MASt3R | 694.7 / 1188.8 | no stored run | — | — | undecided (no data) |

**Verdict under A.3: NOT DECIDABLE.** No model is decided, at f_true = 1336 and at 1321 alike. "The ranking is inverted" can't be printed.

**Description (looked at after the verdict; not a finding):**
- Every stored error lies far from its narrow-branch interval (≥ .16 away) and .01–.06 short of its wide one. The models are less biased than any focal guess consistent with their ρA predicts under elasticity .74–.87.
- Possible readings, none tested:
  - their depth follows their own focal guess less than .74 (Zsoldos 2612.32398 reports a slope of .16 for UniDepthV2 under zoom);
  - their focal guess in DIMED's pipeline differs from the one behind Table 22;
  - the stored truth's scale differs.
- The set matters: DepthPro's mean error is +.009 indoor but −.337 on the mixed indoor + outdoor set (UniK3D-S +.081, -B −.007, -L −.058 mixed).

## Appendix B. Mask check: not checkable on available data

The team lead's rule: use MoGe's DIODE copy only if it keeps the original full-frame valid mask; if it was cropped or converted, report "not checkable" instead of guessing.

**What the copy on ilab3 is** (`vo/data/moge_eval/DIODE`, 569 MB; read 2026-12-25). V1 = one reader.
- **Not cropped:** `image.jpg` and `depth.png` are 1024 × 768. The depth is a 16-bit PNG. The index lists the 325 indoor samples.
- **Camera:** `meta.json` holds normalised intrinsics, i.e. 1321.4 × 1321.7 px with a centred principal point (X15's "1321" lens).
- **Converted:** MoGe removed boundary regions from DIODE's ground-truth depth (arXiv 2410.19115v3, App. B.2, p. 18: boundary artifacts "identify and remove"; §4.1, p. 6). Its valid set is therefore the original mask minus MoGe's boundary filter, re-encoded. The original DIODE validity masks (`*_depth_mask.npy`) are not in the copy.
- **Not the same mask as UniK3D's:** UniK3D scores pixels with GT depth > 0 and < 25 m in its own HDF5 conversion (§4), whose source mask is unknown.

**Conclusion: not checkable on available data.** The "central ~55%" condition stays unverified, so the printable line above is conditional.

**What would settle it** (not approved; for the lead to decide):
- (a) the makers' DIODE val archive, which has the official `depth_mask` files: about 2.8 GB to download (COLLECTIVE_KNOWLEDGE §4 #6 figure);
- (b) UniK3D's own `DiodeIndoor.hdf5`, if the authors publish it.
- A description-only reading of the *converted* MoGe mask is possible in CPU minutes on ilab3. It is not done, because the rule says not to stand it in for the original mask.

## Appendix C. Mask check on the makers' original masks (approved by the team lead 2026-12-25; rules frozen and committed before any mask was opened)

**Why.** The printable line holds only if the pixels UniK3D's code scores are not concentrated at the image centre (§3, Appendix B). The real quantity behind that condition is the perfect camera's ρA computed on the actual scored pixels. This check computes it directly from the makers' masks.

**C.1 Data.**
- **Archive:** DIODE val archive `val.tar.gz` from the makers' public link (http://diode-dataset.s3.amazonaws.com/val.tar.gz). MIT licence (diode-dataset.org: "The DIODE dataset and the code is released using the MIT license"), no click-through.
- **Size and checksums:** 2,774,625,282 bytes. Its MD5 must equal the devkit's `5c895d09201b88973c8fe4552a67dd85`, or the check stops. sha256 and size go in `LS1_DOWNLOAD_LOG.md`.
- **Images:** every `val/indoors/**/*_depth_mask.npy` with its `*_depth.npy`, expected 325 images, at full 768 × 1024. Loaded with `allow_pickle=False`.

**C.2 Scored pixel set per image** (both variants computed):
- **S1 (primary):** official mask = 1, and 0 < depth < 25 m. UniK3D's loader keeps GT depth > 0 and < 25 m from its own HDF5 conversion. **(I)** That conversion zeroed the pixels outside DIODE's validity mask, as is usual.
- **S2:** 0 < depth < 25 m without the official mask, in case UniK3D's conversion kept the raw depth.

**C.3 Decisive quantity.**
- Per image: the ρA of the perfect camera, computed as in §2's code path. `rho()` is copied verbatim; the image's scored set is downsampled nearest-exact to ≤ 75,000 pixels from its own valid count, as `eval_3d` does.
- Predicted camera: X15's lens 1336 / 1321 (cx 512, cy 384). GT camera: the makers' file 886.81 / 927.06.
- Then the mean over images, because UniK3D averages per-image values (`base_dataset.py` L266).
- Images with no scored pixel are skipped, as `eval_3d` does, and counted.
- Also reported: MoGe's lens 1321 / 1322.

**C.4 Outcomes for the printable line** (verdict on the X15 lens):
- **PASS:** the S1 mean is below 70.2 (MASt3R, the lowest published ρA), and so is the S2 mean.
  - The mask condition is dropped. The line becomes: "Under UniK3D's released code, a camera with DIODE's measured lens scores ρA *x* on DIODE Indoor (makers' masks), below every model in its Table 22."
- **SPLIT:** S1 and S2 fall on different sides of 70.2. The line keeps a condition naming which mask UniK3D used.
- **FAIL:** the S1 mean is 70.2 or more.
  - The line becomes "… scores *x*, below *k* of the six listed models", with the rank stated.
  - The "below every model" wording is withdrawn.
- A recount is run only on SPLIT or FAIL, i.e. only if the printable line changes (team lead's rule).

**C.5 Description only (the proxy §3 used):**
- the valid fraction per image (mean and minimum);
- the share of valid pixels inside the central ellipse that covers 55% of the frame. Evenly spread pixels give 55%; a higher share means centre-concentrated.

**C.6 Result: PASS** (computed after the rules were committed in e7ca2ad).
- **Data check:** the archive's MD5 matches the devkit's. All 325 indoor mask/depth pairs are 768 × 1024, and none had to be skipped. Download details: `LS1_DOWNLOAD_LOG.md`.
- **Script:** `scratch/tools-ls1/maskcheck.py`, with `rho()` verbatim. It ran on ilab3, CPU only, with the team's env (torch 2.11). Its output is kept beside the archive as `maskcheck.out.txt`.

| Scored set | Lens | Mean ρA (%) | Median | Min to max per image | Images ≥ 70.2 |
|---|---|---:|---:|---|---:|
| **S1** (official mask, 0 < depth < 25 m) | **X15 1336 / 1321** | **60.85** | 60.85 | 57.45 to 62.26 | **0 of 325** |
| S1 | MoGe 1321 / 1322 | 61.49 | 61.49 | 58.13 to 62.86 | 0 |
| S2 (0 < depth < 25 m only) | X15 1336 / 1321 | 60.84 | 60.84 | 59.89 to 61.22 | 0 |
| S2 | MoGe 1321 / 1322 | 61.49 | 61.49 | 60.55 to 61.85 | 0 |

- **Verdict:** both S1 and S2 are below 70.2, so the result is PASS and the printable line drops its mask condition (updated under **Result** at the top). No recount was run, because the outcome does not change the printable line (team lead's rule).
- **Description (C.5):**
  - The valid fraction averages 98.95% under S1 (lowest image 73.8%) and 99.6% under S2.
  - The share of valid pixels inside the central-55% ellipse averages 54.97% (S1) and 54.99% (S2), which is what an even spread gives. The "central ~55%" worry of §3 does not arise.
- **Retention:** the archive and the extracted indoor files are kept on ilab3 for X31 (see the download log).
