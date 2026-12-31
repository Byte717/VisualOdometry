# 03:20 decision — keep Detail12, test point supervision

**Yes, run a corrected `detail12_moge` after the matched controls. Run L=1, then 5.**
The target is the better copy readout: on old photos we trail .234 vs .217, mostly ARKit (+.030 vs +.004 on Hypersim).
With simple supervision our raw advantage is uncertain (−.005, CI −.012 to +.002). The copy's .022 gain
with the fitted readout held fixed implicates the whole training bundle, including auxiliary heads. It identifies no single term.
Affine alone left 12-block raw flat; the 8-block patch result warrants a cheap 12-block control.

## What to train (review of the proposal; `variants_moge.py` isn't in this snapshot)

- Keep the 22.9M network and inference unchanged. One forward; `s=mean_hw(field)`, `q=exp(clamp(field-s,-7,7))`.
  Lift `P=q*(rx,ry,1)` with **predicted** K, `G=depth*(rx_gt,ry_gt,1)` with label K. Use `_rays` for both
  at full resolution, then slice both maps and validity `[1::2,1::2]` to HWC per image. Avoid mixing pixel origins.
- `Z=exp(field)*fx/W`. A fitted translation of Z alone moves points off these rays; no independent XY carries
  a shift to recover. A depth offset along rays also changes XY, so the affine loss isn't blind to every depth offset.
  Use the fit only as auxiliary shape supervision. Never add its label-derived shift at inference or replace metric
  depth supervision with its scale. Centering removes the scene scalar's direct gradient from P.
- Keep gradients through estimated rays: XY errors teach focal and centre. Bad shape can also steer focal and thus
  metric Z. Track focal error, signed log-size bias and U vs known-K error; keep camera and calibrated anchors.
- **Total** = `metric + .5 calibrated + .4 camera + .5 log_edges + L * mean_i[G48 + P4 + sharp*(P16 + P64 + E)]`.
  First four exactly `_simple`; `G48` = copy global scale + Z-shift, alignment resolution 48. Pass its detached
  scale to local scale + XYZ-shift fits (ratio gate only). Use `moge_s.PATCHES`, patched solvers, finite GT fillers,
  ≥32 valid samples/image, and `focal=((W/fx_gt)^2+(H/fy_gt)^2)^(-1/2)`. Empty auxiliary batch contributes zero.
  E = `edge_loss` on unaligned points. Only Hypersim gets E and fine patches. Extra mask, scale and normal weights **0**.
- `.1 normal_map_loss` supervises an independent head. Differentiating squared angles through normalized crosses
  amplifies small or degenerate differences and overlaps E. Omit it. For a separate test use `1×normal_loss(P,G_nan)`
  inside the sharp bracket: masked triangle angles divided by resolution; restore NaNs at invalid GT pixels first.
- L=1 preserves retained coefficients; 5 makes geometry competitive with our pixel losses (~.19 vs .038 using W5).
  Neither recreates the copy's balance: its logged .0075 scale MSE contributes just .00075, and our metric terms
  already train shape. Global averages XYZ and masked zeros; locals divide by requested patch count; E divides by
  240. At level 64 a flat 3.125-pixel-radius disk has only 29 samples for square pixels, below the 32 cutoff.
  Log accepted patches, per-source losses, separate base/aux gradient norms on decoder and camera, clipping and skips.
  Small angular losses can have large gradients. Check finite backward, holes and identical P/G before dispatch.

## Dispatch one job at a time (minutes; fresh DINOv2-S, 6 ARKit + 2 Hypersim, micro 2, 8k, seed 0)

1. 03:20 `detail12_all` (31) → 03:51 `moge_s_all` (118) → 05:49 `reference_fit_all` (2, same weights).
   Verify expanded manifests exclude confirmation. Use all for subsequent comparisons only if Detail12 improves
   overall vs old and neither split worsens >2%; otherwise reuse old matched controls. Report both data responses.
2. 05:51 `detail12_patches` (31) → 06:22 corrected L=1 (50) → 07:12 L=5 (50), all on the chosen pool.
   If L=1 has nonfinite gradients, fix and repeat before increasing L. Compare each to plain Detail12 on that pool.
   “Helps” = ≥5% lower raw overall and lower on both; “shape gain” = ≥8% lower shape on each with raw no worse.
   If shape gains but raw stalls and focal error rises, repeat the best shape arm once detaching only auxiliary rays.
3. Freeze lowest dev raw among plain and arms clearing either rule (ties cheaper). Repeat finalist, plain if distinct,
   and copy with both readouts at seed 1; prioritize these pairs over more screens. Use seed 2 for sensitivity.
   Keep `detail12_all16k` (62) as a separate exposure test vs `detail12_all`. If it helps, test finalist and copy
   on all at matched 16k with fresh schedules and both seeds before claiming a longer-run win. Drop the 48-run sweep,
   affine-only repeats, new heads and wider backbones. No need to spend the remaining 40-hour budget on variants.
4. Rank only unknown-camera raw AbsRel, equal dev split weights. Report raw, median-scaled shape and size by split
   and seed. Bootstrap paired scenes within split, same draws across seeds; average seed differences. Use the lower
   aggregate dev raw of native/fitted copy. Lock finalist, budget and readout before opening the 40-room/20-scene
   confirmation set once. External benchmarks never select.
   Fund scaling on a beat or match (95% upper bound <+.011, seed 1 and confirmation support it); confirmation only vetoes.

**Beat/refute:** At equal photos and steps, ours−best copy raw 95% CI wholly <0 with seed 1 and sealed confirmation favoring us convinces me; wholly >0 with both favoring the copy refutes superiority; overlap is inconclusive.
