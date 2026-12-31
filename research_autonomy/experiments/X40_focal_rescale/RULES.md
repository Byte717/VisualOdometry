# X40: apply the true focal as a rescale instead of the models' own K mode (rules, written before any number was computed)

2026-12-28. CPU only, stored per-photo records, no model run, no depth map opened, nothing downloaded. Every photo is an exposed benchmark photo [E]: the results can describe and reject, never establish a method. Not committed.

## Question (from the lead, idea 1 of `PROJECT_CONTEXT/plans/NEXTGEN/IDEAS_R1.md`)
MoGe-type models (MoGe-2 `moge2`, MetricAnything `metricanything_pointmap`, FoundationGeo-1.1 `foundationgeo`) use a supplied focal only to re-solve the depth shift (`R3_explore/shift-crossing`; `code/models.py`: K mode passes `fov_x` only). Would applying the true focal as a pure rescale of the camera-unknown (U) prediction, Z_resc = Z_U · f_true / f_U, give a lower size error than the models' own K mode, and does it remove the cases where the true camera hurts (HAMMER; RELLIS-3D .234 → .479 for MoGe-2; the constant's harm with K)? Also partial elasticity Z = Z_U · (f_true/f_U)^a for a in {0.5, 0.74, 0.87, 1}, and a fitted only by leave-one-set-out (LOSO).

## Variables and formulas
- Fed photo width w (px). Horizontal field of view fov (degrees) of the fed photo. Focal f = w / (2 tan(fov/2)) (px).
- `fov` of a U row = the model's own estimate for that photo (MoGe-type: from its returned normalised intrinsics; Uni: returned intrinsics or ray span; Depth Pro 2: its focal estimator). `fov_true` = 2 atan(w / (2 f_x,true)) of the same fed photo. Both refer to the same width, so ρ ≡ ln(f_true / f_U) = ln(tan(fov_U/2) / tan(fov_true/2)). The principal point plays no part in ρ.
- e = median over measured pixels of ln(pred/truth) (raw, no mask, as stored). Size error of a photo = |e|.
- Rescale with elasticity a: e_resc(a) = e_U + a·ρ.
- **Exactness.** For a positive scalar c, median ln(c·Z/T) = ln c + median ln(Z/T) (the median, including the mid-average of an even count, is shift-equivariant), and the set of valid pixels does not change. So e_resc is exact, not an approximation, given e_U and the model's own fov for the same photo. The only exception would be a clamp (Depth Pro 2 cuts at 1000 m), which matters only if the median pixel is clamped.
- Own K mode: stored e_K (the model fed the true camera). X mode: stored e_X (fed a focal 1.10 times too long, W frame, 179 photos).

## Data
- `results/x22/records.jsonl.gz`: moge2, metricanything_pointmap, foundationgeo (MoGe-type, the three judged); unik3d, unidepth_v2 (Uni, comparison only). `results/x36/records.jsonl.gz`: depthpro2_h (Depth Pro 2 H, whose K is by construction depth = f/(w·inverse depth), an exact rescale: real-data control and comparison).
- Frames: **W** (whole stored photo, 3,554 photos, six sets NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER) primary; **L** (loader's cut, every 20th photo, 179) secondary, description only. No DIODE (not re-run in X22).
- A photo is lost for a model/cam if e is missing, n < .99·n_truth (as `judge.value`), or fov missing. Photos used = those valid in U and K for all six models (the count is printed; lost photos are listed, not dropped silently).
- `experiments/R2/gate1_records/*.jsonl.gz` (RELLIS-3D, ZEDD, FIORD): fields checked before writing these rules — they carry e_med, e_mean, rel, al, d1, lz, lp, n, cov and **no field of view**. Neither does any other stored RELLIS-3D file found (`results/x10/K53` keeps only spreads, and not for MoGe-2). So **RELLIS-3D cannot be computed from stored records; it is reported as not measured.** It would need a MoGe-2/MA/FG U rerun on the 200 Gate-1 photos (≤0.2 GPU-h), which is outside this CPU-only task.
- `results/dimed_errors/errors_44runs.npz`: no fov; not used.

## Counting (as `code/x22/judge.py`, `code/x12/e28_without_diode.py`, X37)
- Places = the stored `place` field (the blocks of `e28.read_public`: NYUv2 blocks of 8 frames, DDAD blocks of 80). Photos equal within a place, places equal within a set, the six sets equal.
- 95% intervals: places redrawn 10,000 times, sets fixed, seeds of `e28.means` with the set order of `e28.SIX`; one set of draws shared by all columns (paired).
- Gain % = 100·(1 − candidate/reference); positive = candidate better. "CI > 0" = 2.5th percentile above 0.
- LOSO a: for each held-out set s and model, a = argmin over the grid {0.00, 0.01, …, 1.50} of the mean over the other five sets (places equal, sets equal) of |e_U + a·ρ|; applied to s. The choice is made once from point values and not redone inside the draws (stated).

## Pre-set marks (W frame, six-set mean, MoGe-type models only)
- **PASS**: rescale a = 1 beats the model's own K mode with CI > 0 for at least 2 of the 3 MoGe-type models, AND removes the HAMMER K harm for those models. "Removes the HAMMER K harm" = on HAMMER the rescale's size error is not above the U size error (point value) — the true focal no longer hurts there — for every model counted in the first part.
- **KILL**: rescale a = 1 is worse than own K for all three, each with CI < 0.
- **UNCLEAR**: anything else.
- RELLIS-3D is not part of the mark (not measurable here); its absence is reported.

## Controls (a failed control means no verdict)
- **C1 planted focal error (positive control of the readout).** For every W photo of every model, plant a known focal error: fov_U* = fov_true·exp(δ) (δ per photo from N(0, 0.10²), seed 20261228, and separately δ = +0.10 and −0.10 for all photos), ρ* = ln(tan(fov_U*/2)/tan(fov_true/2)), and a synthetic U error e_U* = e_K − a_p·ρ* with a_p = 1 and a_p = 0.74. Must hold: (i) e_U* + a_p·ρ* returns e_K with max |difference| ≤ 1e-9; (ii) the regression readout of (e_K − e_U*) on ρ* returns slope a_p within 1e-6 and R² ≥ .999999; (iii) the gain of the planted rescale (a = a_p) over own K is 0.0 with interval [0.0, 0.0].
- **C2 real-data rescale model (Depth Pro 2 H).** Its K is an exact rescale, so e_U + ρ must reproduce its stored e_K: median |difference| ≤ .002 and at least 99% of W photos within .01. Also e_X − e_K must have median within .002 of ln 1.10 = .0953 (179 photos). This checks that the stored `fov`/`fov_true` mean what the formula assumes.
- **C3 reproduction.** Six-set W size errors of the stored U and K must match X37 (U | K: MoGe-2 .124 | .092, MetricAnything .105 | .106, FoundationGeo .114 | .096, UniK3D .113 | .084, UniDepthV2 .137 | .109, Depth Pro 2 .106 | .071) within ±.001.
- Description only (no gate): for MoGe-type K rows, |fov_K − fov_true| (they should return the supplied fov).

## Reported (description, [E])
- Per model (all six), six-set mean: U, own K, rescale a ∈ {0.5, .74, .87, 1}, LOSO a; gains of each over own K and over U, with intervals.
- Per set: U, own K, rescale(a = 1), which of the three is lowest (point value), and gain of rescale over own K and over U with intervals.
- Fraction of the U→K change explained by the focal ratio: per set and pooled (sets equal), regress Δ = e_K − e_U on ρ with place-equal weights: slope β and intercept (intervals by the same place redraws), R² of that fit, and the share explained by the pure rescale (slope fixed 1, no intercept): 1 − Σw(Δ − ρ)²/ΣwΔ².
- X-mode slope: median of (e_X − e_K)/ln 1.10 per model (a pure rescale gives 1).
- The constant: MoGe-2 + .0407 against MoGe-2, under U, own K and rescale (does the constant's harm with K persist under the rescale?).
- L frame (179 cut photos): the six-model table of U, own K, rescale, a = 1, description only.
- In-hindsight best a per model over six sets (description only, not used for any mark).
