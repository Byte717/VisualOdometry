# C6 — No verdict yet
At 22.9 M vs 35.1 M, raw Δ = −.0006, but the scene 95% upper end is +.012. Better size (−.012) masks worse shape (+.0031).

## One GPU; fresh DINOv2-S, all training photos, 6 real + 2 rendered, 8k steps, paired streams
Let A = `detail12_moge5_all`, B = `detail12_moge5_blur_all`, C = `moge_s_all`, CB = `moge_s_blur_all`; suffix = seed.
1. Finish B0 vs A0 → keep `detail12_metric_all` seed 0 (32 min) vs `detail12_all`. Score both screens before starting C1.
Pass = clean dev raw and shape each ≤1.02× control, mean absolute log-size change under unseen Gaussian blur <.03
(equal dataset weights), and lower Gaussian-blurred raw than control. If both pass, lower blurred raw wins.
2. Only if metric wins, test transfer: M0 = A with only `_log_z` returning `field` (retain camera supervision, ~74 min).
Choose M if it passes vs A0 and, if B passed, beats B0 on blurred raw. Otherwise choose B on blur pass, A on fail. Lock now.
3. Blur passes → replace queued C1 with CB0 + fit → B1 → CB1 + fit (~324 min plus fits). Match B’s 75% blur protocol.
Blur fails → C1 + fit → chosen A1 or M1 (~194 min plus fit); reuse C0 and its fit.
If both passed and M was chosen, finish the required blur runs, then C1 + fit → M1. Compare M only with unblurred C.
Report dev focal response to blur and a 1.3× centre crop (expected log changes 0 and .262); a constant lens also ignores blur.
Skip a point solver. Our focal only rescales Z; back-projecting with it would just recover that guess. The copy learns independent
XYZ and fits focal **and Z shift** assuming a centred lens. Its lead with K given (.188 vs .194) cannot come from guessing focal.

## Freeze one comparison before confirmation
RGB only, no depth/scale alignment. For each copy seed take the lower dev raw of native and fitted readouts; freeze that choice.
Report raw, shape and size by seed and source. Δ = raw AbsRel (ours − copy), averaged equally over seeds and ARKit/Hypersim dev.
Bootstrap rooms/scenes within source, same draws across models and seeds; recompute the better dev readout in each draw.
For “beats” require 95% upper Δ <0; for “matches” <+.011. Require both seed point gaps below the corresponding bound.
Only then score the locked pair once on the 40+20 confirmation scenes; veto if mean Δ misses that bound. No fallback or retuning.
If the interval crosses +.011, report inconclusive. Two seeds share scenes; do not count them twice. NYU, iBims and DIODE are report-only.

## Edge experiments after seeds; separate from that verdict
Edge deficits are .015/.025 vs .003/.002 on flats. Test these singly against the selected recipe, identical seed, blur and loss except as stated.
1. Let thin surfaces escape the convex 3×3 range: parallel zero-initialized 1×1 conv 32→16 on `head[0]` features.
Subtract its phase mean per cell, pixel-shuffle ×4 and add to `raw` before `_canonical` (+528 weights; ~76 min/seed).
2. Only if 1 fails: split the existing .5 log-edge term into .4 original + .1 mean robust log-gradient residual over valid
horizontal/vertical neighbours with |Δ log target| > log(1.1), per nonempty Hypersim image only. Keep 5× terms intact (~75 min/seed).
Screen seed 0; repeat only a pass on seed 1. Fund longer paired training only if both seeds cut the control’s edge error by ≥.0075/.0125
on ARKit/Hypersim respectively, improve mean shape ≥.0015 and worsen neither mean raw nor either flat error by >.001.

**Biggest weakness:** Even new confirmation buildings share the training camera families, so a raw match cannot establish scale accuracy on unfamiliar lenses.
