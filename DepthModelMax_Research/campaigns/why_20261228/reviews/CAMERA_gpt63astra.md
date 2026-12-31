# C5 — run blur first; require useful zoom response

Lock A by the 05:10 rule (`detail12_all` or `detail12_moge5_all`). B is A plus training blur only.
In `Stream.__call__` after `augment`, use a separate `default_rng([seed, step, slot, 501])` per shuffled slot.
With probability ½ draw s uniform [.4,1]; resize RGB to round(s × 640, s × 480) by AREA, back by LINEAR.
Keep K, depth, valid, sharp, loss and inference unchanged. Pair fresh 8k B with A by seed, photos and original draws.
Independent blur can dilute the zoom cue but leaves the grey border and original interpolation artifacts intact.

## Decide on paired ARKit/Hypersim dev only, weighted equally
For Detail12, log Z = field + ℓ, ℓ = log(fx/W). Rescore cached Z × .9/exp(ℓ) as a fixed-lens control.
That passes blur invariance trivially. Also score given K to see whether the field itself deteriorates.
Repeat Test C. For each split require mean |ℓ(.6 blur) − ℓ(clean)| < .03 and blurred raw AbsRel below A.
Clean guessed-K raw must be ≤1.01× A overall and ≤1.02× on each split. Report grey separately; give it no credit.
Check zoom without padding: take full VGA and its central 480×360 crop, AREA both to 384×288, CUBIC back to VGA.
Update K for crop and scale; crop depth/masks and resize directly to VGA by nearest. On this synthetic pair require
mean |ℓ(crop) − ℓ(full) − log(4/3)| below A and log(4/3) (constant guess), with cropped raw ≤1.01× A.
Later lens experiment if zoom fails: integer crops at log-uniform 1–1.5×, no padding, random intermediate width
320–416 (4:3, AREA then LINEAR to VGA), independent of crop. This covers narrower views; crops cannot add wider ones.
NYU and DIODE are report-only. No threshold, recipe or readout choice uses either.

## One GPU from 07:10 (estimated minutes, plain / MoGe terms)
07:10 fit `moge_s_all` seed 0 (2) → 07:12 B0 (32/65) → paired checks (budget 8) → A1 (32/65).
Only if B0 passes, run B1 (32/65) → repeat checks against A1 (8). Adopt B only on two passes; else retain A.
Defer `rel`: test the camera before spending 65 min on near-size bias. Keep the 8k comparison matched:
A wins → original copy seed 1 + fit (120); B wins → blurred copy seeds 0 and 1 + fits (2 × 120).
Then fresh 16k cosine runs: winner (64/130) → matched copy + fit (238), seed 0 then repeat seed 1.
Use the better two-seed copy readout per budget. Fund scaling only if ours improves both seeds and matches at 16k
(paired room/scene bootstrap 95% upper raw gap <+.011; <0 beats; seed 1 supports). Frozen holdout veto last (~20).

**Earlier verdict:** The all-photo gain stands; the copy’s near-fixed focal suits NYU, so its lead there says little about depth shape. An RGB-only match remains unproven.
