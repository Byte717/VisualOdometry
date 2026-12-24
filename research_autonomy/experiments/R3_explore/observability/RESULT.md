# camera-2 and driver-11: focal observability

**Question.** Does the closed-form score O say which focal estimates to trust, and does using it lower scale error?

**Method.** See `PLAN.md`. Dev half only: 1034 images, 26 scenes (ETH3D indoor 3, outdoor 3, ARKit 10, AV2 10). The judge half (24 scenes: 2, 2, 10, 10) was not scored. Protocol: raw, no focal given, median-over-pixels e.

## Does O predict focal error?
Spearman of |ln f_hat/f| with 1/O, dev, 95% scene bootstrap. The idea needs at least .25.

| model | ETH3D | ARKit | AV2 |
|---|---|---|---|
| metricanything_pointmap | -0.10 [-0.39, +0.15] | +0.01 [-0.15, +0.17] | +0.05 [-0.13, +0.20] |
| foundationgeo | -0.05 [-0.21, +0.12] | +0.09 [-0.11, +0.30] | -0.00 [-0.28, +0.31] |
| unidepth_v2 | +0.11 [-0.32, +0.54] | +0.08 [-0.12, +0.28] | -0.06 [-0.39, +0.28] |
| unik3d | +0.00 [-0.33, +0.41] | +0.02 [-0.08, +0.12] | +0.16 [-0.33, +0.59] |
| moge2 | +0.12 [-0.15, +0.19] | -0.16 [-0.34, +0.04] | +0.28 [-0.02, +0.51] |

## Scale error
Gain in percent (positive is better), 95% scene bootstrap. The base is the ensemble for camera2 rows and MetricAnything alone for driver11 rows. `diag_` rows are diagnostics; the two ceilings use the true focal and are not deployable.

| run | macro \|e\| | macro gain | ETH3D-in | ETH3D-out | ARKit | AV2 |
|---|---|---|---|---|---|---|
| camera2 | 0.0957 -> 0.1297 | -35.6 [-42.9, -28.2] | -47.2 [-69.0, -13.4] | -39.2 [-41.6, -35.3] | -26.6 [-35.8, -19.3] | -22.8 [-38.4, -7.0] |
| camera2_fovcontrol | 0.0957 -> 0.1309 | -36.8 [-44.4, -28.8] | -49.8 [-72.0, -16.1] | -45.9 [-49.1, -41.0] | -25.6 [-34.5, -18.5] | +1.0 [-3.0, +5.5] |
| driver11_proxy | 0.0871 -> 0.1101 | -26.4 [-43.5, -14.5] | -18.9 [-25.6, +5.6] | -78.2 [-198.6, -45.9] | +0.0 [+0.0, +0.0] | +5.1 [+3.2, +6.7] |
| diag_driver11_constant_weight | 0.0871 -> 0.1100 | -26.4 [-43.4, -14.4] | -18.9 [-25.6, +5.6] | -78.1 [-198.4, -45.9] | +0.0 [+0.0, +0.0] | +5.6 [+3.5, +7.3] |
| diag_ma_trueK_ceiling | 0.0871 -> 0.0707 | +18.7 [+11.0, +24.8] | +6.4 [-11.3, +22.4] | +14.2 [-7.6, +22.2] | +35.1 [+21.2, +46.6] | +11.8 [+8.6, +15.7] |
| diag_ensemble_truef_ceiling | 0.0957 -> 0.0673 | +29.7 [+11.8, +43.5] | +17.4 [-54.4, +64.3] | +51.0 [+14.8, +65.9] | +22.8 [+15.9, +28.0] | -21.8 [-58.2, +5.6] |

## Verdicts
- **camera-2: killed.** MetricAnything and FoundationGeo are below .25 in all three datasets. Held-out weighting makes the ensemble about 36% worse, and every family is worse. The FOV-only control is equally bad, so the 80% clause has no gain to apply to.
- **driver-11: offline proxy killed; the solver itself is blocked.** The proxy makes MetricAnything 26% worse against a required 5% gain, mostly from ETH3D. It changes nothing on ARKit (fitted r = 0) and gains about 5% on AV2 only. A constant weight does the same, so O adds nothing.

## Caveats
- True focal would help MetricAnything (+19% on dev), so the camera still matters. What failed is this score and this stand-in consensus focal.
- The proxy assumes a linear depth response to focal (beta fitted from .32 to .76). It is not the regularised solve, which needs the raw point maps (GPU inference).
- The leave-one-dataset-out fits are unstable (s reached the grid edge at 100, which drops the ray-head models). With three datasets the fit does not transfer.
- ETH3D has 3 dev scenes per family, so its intervals are weak.
- The FOV-only correlations in `result_dev.json` have large signed values because focal error is computed from the predicted FOV against a nearly constant true FOV. Do not read them as observability.
- The test idea's toy check used noise only. The data do not show that real solver focal error is mainly conditioning noise.
- One judge-half record was printed during data inspection (see `PLAN.md`).
