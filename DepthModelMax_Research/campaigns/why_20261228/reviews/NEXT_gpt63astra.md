# C3 decision — keep 22.9M Detail12; test the scene scale before adding capacity
Moge5 cut raw .010 and shape .0105 vs plain, enough to repeat. It missed both registered gain thresholds.
My bet: with ambiguous close views, the pooled scene head pulls scale toward typical room distances.
The robust log loss gives roughly equal pull to 2× and ½× predictions; raw AbsRel charges 1 and 0.5.
The 5× geometry terms see `field − mean(field)`, so they cannot directly correct that scalar.

On the 91 ARKit dev close-ups (18 rooms), moge5 mean signed `size_log` is +.273.
Since `log Z = field + log(fx/W)`, taking `focal_log` as log(estimated fx / true fx) gives +.015 focal, +.258 residual.
The residual is positive in 17/18 room means. Even excluding room 482134 it averages +.226.
Yet that room contributes .028 of the .036 near raw gap to **native** moge_s. Keep every room in scoring.
True-depth binning itself induces regression to the mean; C3 lacks near results for the fitted copy.

## Two screens on the chosen pool, seed 0 (U = unknown camera; raw = AbsRel)
1. **Can RGB predictions identify the excess?** (~5 min total, cached U maps or rescore).
   Pair moge5 and both copy readouts by photo. Report near (<1 m true median) and remaining ARKit
   raw, signed bias and mean absolute log-size error. Use truth only for scoring and slicing.
   For each model compare unchanged D, constant cD (c=.85,.90,.95,1,1.05), and
   `D exp(−.12 clamp(log2(2 m / median(D)),0,1))` using every predicted pixel, no validity mask.
   Call scale compression actionable if the taper beats the best constant on ARKit raw by ≥.005,
   reduces the near–far bias gap by ≥.03 vs identity and lowers two-set raw vs identity.
   Otherwise reject this range correction. Diagnostic only; keep the registered readouts.
2. **Change only the metric gradient to scene scale** (~60 min vs existing matched moge5).
   In `Detail12Moge.parts`, set `s=mean_hw(field)`, `u=_log_z(image,field,estimate).detach() + (s−s.detach())[:,None,None]`.
   Add `masked(abs(exp(clamp(u,−9,9))/depth−1) − robust(u−log(depth)), valid)` to `ours`.
   Use `_labels` fillers and `c._masked` per-image means. This replaces the metric log gradient to s;
   retain shape and focal gradients, calibrated loss, camera, edges, 5× terms, stream and inference.
   Advance if near raw and absolute size improve, near bias moves ≥.05 toward zero, mean dev raw
   falls ≥.003 and neither far ARKit nor Hypersim raw worsens >2%. Check near gain survives omitting 482134.
   A uniform bias shift alone supports a scoring effect; require a smaller near–far gap to credit compression.

## Dispatch after detail12_all (one GPU; fresh DINOv2-S, 8k, 6+2, same zoom)
- Choose all iff plain lowers mean U raw vs old and neither set worsens >2%; otherwise reuse old controls.
- Seed 0: moge_s_all (118 min) → reference_fit_all (2, same weights) → detail12_moge5_all (60)
  → tests 1–2. On fallback skip duplicate training and run the tests on old. Drop old split: it changes
  several gradients, and its detached `level` still lets the shape term push the scene mean.
- Lock lowest mean U raw (½ ARKit, ½ Hypersim dev) among plain, moge5 and qualifying test 2. Repeat finalist and copy
  (both readouts) at seed 1, plus moge5 if test 2 wins (≤240 min). Repeat these pairs at seed 2 for sensitivity.
- Defer plain all16k (62) until then; skip on fallback. If ≥5% better overall and better on both vs 8k,
  run finalist and copy afresh at 16k, seeds 0,1 (~12 h). Use 16k only if finalist lowers two-seed dev raw vs 8k.
- Report raw/shape/size per split and seed. Use the lower mean dev raw copy readout, fixed across photos.
  Bootstrap paired rooms/scenes within split, same draws across seeds 0,1; average paired differences.
  Fund scaling only if ours−copy raw 95% upper bound <0 (beat) or <+.011 (match), seed 1 supports it,
  and one sealed 40-room/20-scene check agrees in direction. Freeze model, budget and readout first; veto only.

Least sure: whether RGB distinguishes the hardest close views from cropped distant ones across new rooms.
