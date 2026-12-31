# X42: mode vs mean of the teachers' size errors (idea 4 CPU pre-check) and same-camera focal pooling (idea 2(b) Stage 0 feasibility) [E]

Written 2026-12-28 before any number of this experiment was computed. CPU only, stored per-photo records only, no model run, no download, no cluster command. Writes only inside this folder (RULES.md, analyze.py, analyze.out.txt, RESULT.md). Not committed.

**All data are exposed [E]** (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER): the numbers can describe and reject, never establish a method. No teacher is selected on them.

## Task as given (lead's prompt, condensed only where it repeats repository rules)
Part A (idea 4 CPU pre-check). On X37's per-photo teacher errors (≈3,554 photos; teachers' size errors e_t = median ln(pred_t/truth) for the 6 teachers, and the 5-teacher set without depthpro2_h), compare per photo: (i) the equal-log mean ū = mean_t e_t; (ii) the median; (iii) the mode estimate û_β = argmax_u Σ_t exp(−β|u − e_t|) for β ∈ {1, 4, 16} (grid search, step .001 ln); (iv) the compatibility-target decode the idea describes: targets S_k = [(1/T)Σ_t exp(−|u_k − e_t|)]^β on K = 16 query points u_k spanning the photo's teacher range ± .3, decoded by the tent fit û = argmin_u Σ_k (ln S_k + β|u_k − u|)² (show it equals the mode in the noiseless limit or explain the difference). The estimate is applied as a correction to a fixed prediction: the ensemble's size error for photo i is |û_i| in ln units. Report the mean |error| with X37's counting (sets equal, places equal, 10,000 place redraws; reuse X37's code/judge) for U and K cameras, whole photo. Marks set before computing: KILL β=4 if it is > 5% worse than the mean (CI excludes 0 in the bad direction); 'mode helps' if ≥ 3% better with CI > 0; else TIE. Also report the shared-failure subset F = photos where ≥ 4 teachers err in the same direction with |e| > .2: fraction, and whether mode vs mean differs there.

Part B (idea 2(b) feasibility only). Check whether stored records exist that hold each teacher's own U-mode fov estimate per photo for groups with a known shared true K (ARKitScenes visits, Argoverse2 logs, OctoSense sequences, or any other group-of-photos-from-one-camera in our records). If they exist, compute the pooling Stage 0: per group, the pooled focal estimate (median over the group's photos of the ensemble's ln-focal) vs per-photo focal, as label error vs true focal; pass ≥ 15% lower error, kill < 5%. If they don't exist, say exactly what would need to be run and stop.

Sources: `PROJECT_CONTEXT/plans/NEXTGEN/IDEAS_R1.md` §4 and §2(b); `research_autonomy/experiments/X37_teacher_ceiling/` (records, counting, equal-log ensemble); AGENTS.md §5.

## Fixed definitions
- Photos: exactly X37's 3,554 whole photos (W) with a value for all six teachers in U and K; X37's `value()` (lost if < 99% of measured points). Records: `results/x22/records.jsonl.gz`, `results/x36/records.jsonl.gz` (SHA-256 printed).
- Teacher sets: (a) T6 = MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L, Depth Pro 2 largest; (b) T5 = T6 without Depth Pro 2. Equal weights everywhere.
- Counting: X37's `Table` (= `code/x12/e28_without_diode.means`): photo error |û|, places equal within a set, the six sets equal, 95% intervals from 10,000 place redraws with the e28 seeds. Gain % = 100·(1 − candidate/reference); positive = candidate better. Reference for the marks = the equal-log mean (i) of the same teacher set and camera.
- Estimators per photo, on the T values e_t:
  - (i) mean; (ii) median (mean of the two middle values when T is even);
  - (iii) mode_β = argmax over the grid u ∈ [min e_t − .3, max e_t + .3], step .001, of Σ_t exp(−β|u − e_t|), β ∈ {1, 4, 16}; first grid maximum on ties. Check printed: the exact maximiser lies on a teacher value (between two neighbouring e_t the sum is a·e^{βu} + b·e^{−βu}, convex), so the grid and the best teacher point must agree within .0005.
  - (iv) compatibility decode, the IDEAS §4 form: u_k = 16 equally spaced points on [min e_t − .3, max e_t + .3]; S_k = [(1/T)Σ_t exp(−|u_k − e_t|)]^β; û = argmin_u Σ_k (ln S_k + β|u_k − u|)², minimised on the same .001 grid, β ∈ {1, 4, 16}. Noiseless check printed: with all e_t equal to u*, û = u* within the grid step.
  - Sensitivity only, labelled as not the IDEAS form: (iv-in) β inside the kernel, S_k = (1/T)Σ_t exp(−β|u_k − e_t|), same tent fit.
  - These are compatibility scores (unnormalised, query-conditioned, read by a curve fit), not probability distributions; no softmax is used.

## Pre-set marks, Part A
- Applied to β = 4 mode vs the mean, gain % with its 95% interval:
  - **KILL** if the gain is < −5% (more than 5% worse) and the upper end of the interval is < 0;
  - **MODE HELPS** if the gain is ≥ +3% and the lower end is > 0;
  - **TIE** otherwise.
- **Primary cell: teacher set (a), camera U** (IDEAS_R1's default protocol). The same marks are printed for (a) K, (b) U, (b) K as secondary cells; they do not change the primary verdict. All other estimators (median, β = 1 and 16, compatibility decode) are description.
- Shared-failure subset F (per teacher set and camera): photos where at least 4 teachers have e_t > .2, or at least 4 have e_t < −.2. Reported: count, share of photos, share with places and sets equal; mode (β = 4) vs mean on F and on its complement (sets with no F photo are left out of the F mean, listed). No mark on F; description only.

## Part B rules
- Feasibility first: search the stored records for per-photo, per-teacher U-mode fov with a known true camera, grouped by a shared camera. If ARKitScenes / Argoverse 2 / OctoSense per-photo teacher fov records do not exist locally, say so and what run would make them.
- If X37's records qualify (they store per teacher and photo `fov` (U) and `fov_true`): a **group** = photos of one set and one X37 place with the identical true horizontal fov (|Δ fov_true| < 1e-6 deg), i.e. one camera within one clip/scene/block. Image size is checked if stored; fov-based ln focal, ln(tan(fov_true/2)/tan(fov/2)), is invariant to resizing, so r = 1.
- Ensemble ln focal per photo: φ̂_i = mean over the set's teachers of ln(f_pred/f_true) (X37 definition), (a) primary, (b) secondary.
- Pooled label error: |median_{j∈g} φ̂_j| (the group's photos including i, as IDEAS §2(b) defines; the true focal is shared so the label error is the median of the per-photo errors). Per-photo label error: |φ̂_i|. Singletons keep their own value. Counting as Part A.
- Marks (primary = (a), place groups, self included): **PASS** if pooled is ≥ 15% lower (gain ≥ 15%) with the interval's lower end > 0; **KILL** if the gain is < 5%; otherwise neither.
- Sensitivity, no mark: leave-one-out pooling (median over j ≠ i; singletons keep their own value); coarser groups = one set and one true fov regardless of place (the "fixed-lens camera" grouping; its interval ignores that the pooled value is shared across places).
- Caveat stated in advance: the X37 places are scenes/blocks of exposed benchmarks, not ARKit visits or AV2 logs; whatever the result, the idea's Stage 0 on unseen-family groups is not done by this.

## Amendment 1 (2026-12-28, written AFTER the first run had printed all numbers; changes a check, no mark, no estimator used by a mark)
- The pre-declared check "grid mode and best teacher point agree within .0005" failed (synthetic: .05; real (a) U: .25). The reasoning "the maximiser lies on a teacher value" is right, but the check wrongly assumed one maximum: when two teacher points have nearly equal kernel sums, the .001 grid (which misses each cusp by up to .0005, costing up to β·T·.0005) can pick the other one. Replaced by: the kernel sum at the grid choice is within β·T·STEP/2 of the exact maximum, plus the share of photos whose location differs by > .001. The exact maximiser (best teacher point) is added as a description column `modex`, and its mark result is printed beside the grid one. **The mark stays on the grid mode as declared.**
- Added description: the tail midpoint (ln mean e^{e} − ln mean e^{−e})/2, to test the explanation of the compatibility decode.

## Execution
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I analyze.py > analyze.out.txt 2>&1` from this folder; summaries only are read back. X37's module is imported by file path and reused (read, value, Table, lnfocal, counting).
