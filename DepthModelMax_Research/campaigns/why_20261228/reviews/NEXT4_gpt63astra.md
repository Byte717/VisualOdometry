# C4 decision — keep the queue; test whether the copy catches up with more steps

Use all photos. Plain Detail12 cut mean dev raw by .0235, mostly on ARKit; Hypersim rose 1.9%, inside the 2% pool limit.
That clears the pool rule only. The old-photo copy’s .2172 is obsolete; .2106 establishes no match.
Finish `detail12_moge5_all` → `moge_s_all` → `reference_fit_all` → `detail12_moge5_rel_all` → copy seed 1 → refit.
Keep `rel`: plain’s near ARKit signed log-size bias fell from +.281 to +.179, leaving room to improve.
Overall bias is now +.015. Skip a global correction; the 360 former calibration rooms are training data.

## After 10:30 — one GPU, estimated minutes
Lock the 22.9M Detail12 recipe by lowest seed-0 mean dev raw AbsRel (½ ARKit, ½ Hypersim; unknown camera).
Compare plain, moge5 and eligible rel. Against moge5, rel must cut raw ≥.003, move under-1 m ARKit bias
≥.05 toward zero and worsen neither remaining ARKit nor Hypersim raw by >2%. RGB only at inference.

1. **8k finalist, seed 1 (32 plain / 65 otherwise):** does the equal-data gap replicate? Keep the recipe fixed.
   If rel wins, run moge5 seed 1 (65) to check whether the size effect repeats against its own control.
2. **16k finalist, seed 0 (64 / 130):** measure the return to doubling steps on the selected recipe.
   Skip a separate plain screen: its learning curve cannot decide the value of longer moge5 training.
3. **16k copy, seed 0 (236 + 2 fitted rescore):** run even if ours stalls. Compare each model with its own
   8k result and the change in the gap. A faster start could explain an 8k match.
4. **16k finalist then copy, seed 1 (302 plain / 368 otherwise, including refit):** replicate both gains or losses.
   Total through step 4: 636 min plain, 801 moge5, 866 rel. Report 8k separately; use 16k for the scaling decision.
   Fund longer training if we match or beat at 16k and lower our own raw vs 8k on both seeds.
   Reserve “helps” for ≥5% lower mean raw with both sets better.

At 6+2, draws/photo fell from 7.22/6.67 to 1.99/2.36 (ARKit/Hypersim). Sampling resets each step:
expected unseen fractions `(1 − draws_per_step / pool_size)^steps` fall from 13.6%/9.4% to 1.9%/0.9% at 16k.
Start fresh DINOv2-S runs with new names and 16k cosine schedules; match streams by seed, batch and augmentation.

For each budget use the copy’s lower two-seed dev raw readout (native or fitted), fixed across photos.
Report raw/shape/size per split and seed. Bootstrap paired rooms/scenes within split, same draws across seeds.
For mean ours−copy raw, require 95% upper bound <0 to beat or <+.011 to match, with seed 1 supporting the verdict.
Only if 16k passes on dev, freeze both recipes and readout and score both seeds once on the 40 ARKit rooms
and 20 Hypersim scenes (allow ~20 min). Require agreement in direction; a veto ends the claim without reselection.

Biggest risk: the 35.1M copy may still be learning faster at 16k, so a fixed-budget match may disappear at full scale.
