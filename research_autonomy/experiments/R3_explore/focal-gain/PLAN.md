# focal-gain: frozen method (written after the dev run, before any judge-half score)

The code is `test.py`; `python test.py judge` is the frozen run. Everything fitted (gains, fraction, lambda) uses dev-half scenes only.
All numbers: metric scale, raw (no alignment) unless marked "aligned"; U = no intrinsics, K = true intrinsics, S = SfM focal.

Dev already shows camera-3 and architecture-3 failing and driver-5 partial < full. The judge half is still scored once per idea.

## camera-3
- Data: pack only. f_hat_m = each model's U-run fov; f_true = fov_gt; f_S = the fov of the MetricAnything S run.
- g_m = slope of e_U on ln(f_hat_m/f), one intercept per family, scenes weighted equally. Leave one SOURCE out (ETH3D indoor and outdoor together, ARKit, Argoverse).
- Ensemble rule: e = e_ens_U + mean_m g_m (ln f* - ln f_hat_m). f* = true, SfM (scenes whose median is within 10% of the ensemble's focal; else baseline), or the members' geometric mean.
- Kill if any of: (1) a member's g differs by more than .5 between the three sources, on the dev fit (judge-half gains are reported once); (2) true focal: gain rule beats the better (on the scored half) of rerun and g=1 by less than 3%; (3) consensus focal gain rule beats the frozen ensemble by less than 3%.
- Changes: moge2 is not an ensemble member (its g is reported only). The optional second step (g depending on the spread) is not run.

## driver-5
- Data: DIMED published e of the four members, U and _withK. The only "better focal" available there is the TRUE focal, so this is an oracle test, not deployable.
- e_new = e_ens_U + a (e_ens_K - e_ens_U), e_ens = mean of members' published e (approximates the log-average map).
- a fitted on dev scenes of the other six sets (grid -0.5..2, step .005), minimising the lib score.
- Kill (as written): gain over the frozen ensemble under 3%, or a changes sign across folds.
- Added reading (not a kill rule change): the idea's claim is that a fraction beats the full change. "partial vs full" is reported; if partial is not better than full, the pass of the written rule does not support the idea.

## architecture-3
- Changes forced by data: raw AbsRel cannot be computed on KITTI, DDAD, iBims, DIODE (only per-image summaries are stored, and no inference here).
  - The raw AbsRel criterion moves to the pack (ETH3D, ARKit, Argoverse judge half; low-resolution maps at the truth samples), mean of the three MoGe-type models.
  - The |e| criterion stays on the four benchmarks, for MoGe-2 only (the only one with a stored predicted focal). Shift = published moge2_withK; stretch = published moge2 U e + ln(f/f_own).
  - lambda: log-depth interpolation between the shift (K) map and the stretch map, not (f/f_own)^lambda plus re-solve (no point maps). Grid step .1, leave one source out, per model, minimising raw AbsRel on dev.
  - Argoverse mask, fixed now and the same for every method: drop points whose frozen-ensemble log residual is more than ln 2 from the image median.
- Kill if: pooled pack raw AbsRel gain of stretch over shift under 5%, or its interval includes 0, or macro |e| on the four benchmarks worse by more than 2%.
- Drop lambda if its raw AbsRel gain over the better of 0 and 1 is under 2%.
