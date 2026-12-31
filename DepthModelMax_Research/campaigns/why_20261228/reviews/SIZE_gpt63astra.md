# Scene size: train the scene mean on one error per photo
Let `e=log(pred/true)`, `s=median_valid(e)` per photo, `b=mean(s)` per set and seed. Track `S=mean(|s|)` and scatter `C=RMS(s−b)`. U/K = guessed/given camera.
Our three seeds, U → K: raw .20846 → .19545, S .14486 → .14168. Seed 1 minus 0: raw +.0253 U, +.0162 K, still +.011 U after removing each set’s lean using dev truth. These diagnostics overlap.
Across 600 matched U photos the unsigned CSV `size` gives `RMS(Δ|s|)≈.087`, a lower bound on `RMS(Δs)` for seeds 1−0.
Even the best constant shifts per set leave at least about .077 RMS disagreement: `sqrt(.087²−(.054²+.017²)/2)`. Improve how the model distinguishes photos.

## Causes in order and cheap tests
1. **Regression toward typical room depths.** Ambiguous close-ups get sized too large (old training pool: ARKit b +.27 below 1 m vs −.01 farther; more rooms helped). Signed errors correlate .85 with the copy.
   For camera t, the pixel loss’s scale gradient per photo is `g_t=mean_valid(e_t/sqrt(e_t²+1e−4))`. Balancing smoothed pixel signs can leave b positive if the close-up tail is long. AbsRel’s larger charge for +x than −x in log space magnifies the cost; it cannot cause the lean.
   On clean dev and undrawn training frames compare b_K and mean g_K below/above 1 m median true depth within lens bands. Near-only excess surviving K supports compression; reweight to the same bin mix to test distribution shift.
2. **A long-lens prior on full frames.** In `data.augment` almost every zoom-out has visible padding. Mean log zoom without padding is +.111 vs 0 at test. Even with blur training, a sharpness-matched 1.3× cut moves log focal just +.12/+.04 (ideal +.26).
   From `candidates.py:_MetricMixin._log_z`, `s_U=s_K+f`, `f=log(fx_hat/fx_true)` before clipping. Seed 0: `E[f²]≥E[(|s_U|−|s_K|)²]≈.00445` while `E[s_U²−s_K²]≈.00099`: focal errors partly cancel field errors.
   Log `b_U=b_K+mean(f)`, `cov(s_K,f)` and the analogous fy error on native/cropped pairs. Both focals long on native images and lean disappearing with K implicate zoom; fx alone drifting suggests metric supervision.
3. **Most likely driver of the seed swing: shared, noisy size and fx updates.** In `Detail12Moge.parts`, the scene mean gets `g_U+.5g_K`, log fx gets `g_U` plus .2 direct focal supervision; fy gets only camera supervision. The 5× centred shape loss gives no direct scale gradient.
   Just eight photos/update; seed changes head initialization, stream and blur. Swap predicted focals across seeds on cached fields to locate the raw swing. Trace b_K and mean f on fixed inputs every 200 steps over the last 1k; a swing shrinking under EMA points to late drift.
   Persistent failures have limited leverage on the swing. The 11/600 photos with `|s_U|>.5` in all three runs contribute 11% of raw and only .0021 of the .0253 swing. Keep every photo, including the known bad label.

## Ranked fixes — register these size tests before launch
Use fresh local DINOv2-S, all training photos, 6:2, 8k steps, blur retained. Test each change alone vs the same seed’s unchanged `detail12_moge5_blur` or `moge_s_blur`.
Match `Stream` draws; `soften` uses global Torch RNG, so blur draws differ across architectures.
Pair seeds 0–2, last vs last. Run `--ema-run` throughout and score separately; keep stage 7’s adoption rule. Copy: score own and `reference_fit`, report both and use lower dev raw per seed within each protocol.
Rank only on U, equal-weight ARKit/Hypersim dev. Show per-set metrics, paired seed ranges and 95% paired room/scene bootstrap (average raw and S deltas per photo over seeds first). Outside sets diagnostic only; confirmation sealed.
For 1–2 require S down ≥5% overall (ours ≤.1376), better on both sets and ≥2 seeds, C down, mean raw no worse, neither set’s raw or shape >2% worse.
Pick the lowest passing S, else retain control. Claim stability only if both sets’ mean absolute lean and seed range of b shrink.

1. **Replace the scene mean’s gradient.** In `variants_moge.py:Detail12Moge.parts` add a flag for a registered `Detail12Moge5Blur` subclass; leave `split` and `relative` off. Use valid U/K training residuals above, skipping empty photos.
   `m=field.mean((-2,-1)); d=m-m.detach(); u_t=clamp(s_t/.15,-1,1)`; add `ours['scene'] = (d*((u_U-g_U)+.5*(u_K-g_K)).detach()).mean()` over nonempty photos.
   This zero-valued term replaces the mean’s gradient with Smooth L1 on signed photo size. Equal offsets pull equally regardless of pixel spread; pull rises linearly up to roughly today’s S. Direct shape and camera gradients stay intact.
   Ours only, +0 weights, ~3×70 GPU-min. The copy already regresses a detached 1/z-weighted alignment scale by log MSE; it has no pixel gradient on a field mean to replace.

2. **Make half the views native.** `data.py:Stream.__call__` passes `native=(j%2==0)` for shuffled slot j. In `augment`, draw the original zoom and offsets before resizing; on native slots override `(nw,nh,ox,oy)=(W,H,0,0)` before resize and K updates.
   Keep flip, colour and blur. This cuts the unpadded log-zoom prior to +.037 while retaining both zoom directions. Check native f and the cut response again. Both models, +0 weights, ~3×(65 ours + 145 copy) GPU-min including rescoring.

3. **Fit one frozen multiplier for raw.** Old unseen-room test .224 → .217; those rooms are now in training. In `train.py:score` replay only `data.Stream.__call__`’s frame draws for steps 0–7999 per seed.
   Expect ~3,288 ARKit and ~640 Hypersim train frames never drawn. Uniformly sample up to 512 per set, fixed across models within seed. Rooms still overlap training, so transfer is uncertain.
   Predict clean U; sample up to 2,048 valid pixels uniformly per image. For ratio `r=pred/true`, take `c=weighted_median(1/r, weight=r/(N_set*n_image))` with image and sampled-pixel counts respectively. This minimizes sampled equal-set, equal-image AbsRel.
   In `train.py:predictor` return `c*depth` for U; no labels at inference. +1 scalar per checkpoint/readout, ~45 GPU-min total on the three baseline pairs including both copy readouts. Freeze before dev.
   Against `c=1` keep for raw only if mean raw falls ≥.003, both sets improve and S doesn’t worsen. Report calibrated vs calibrated separately. C is invariant.

## One GPU, Dec 29 15:45 → Dec 30 15:45 (estimates including scoring)
- 15:45–17:10 finish copy 2, both readouts and averages; record the original stage 6 verdict on last weights.
- 17:10–18:10 signed diagnostics and fix 3; 18:10–21:40 fix 1 seeds 0–2.
- 21:40–00:55 fix 2 ours 0–2; 00:55–08:10 fix 2 copy 0–2 including fitted readouts.
- 08:10–12:45 delayed stage 7 screens: ours 3, copy 3 + fits, ours 4. Two-run screens alone support no size claim.
- 12:45–14:55 original 16k seed 0; reserve 50 min for overruns. Move 16k seed 1 beyond this window; keep the older study paused behind it.

**Skip** removing the focal factor: `detail12_metric` still moved +.064 under blur and worsened shape 3.2%.
