# Checkpoint 8 — test an exponential moving average (EMA) of late weights
Our likely problem is seed-dependent metric scale, amplified by focal error. Raw moved +.0253, still +.0162 with K given; shape moved only +.0008.
`candidates.py` centres the spatial field: mean log depth = log 3 + scene[0] + log(fx/W) before clipping. Both scalars share an MLP.
The 5× terms see centred depth and true K, so cannot directly anchor either scalar. Eight photos give few independent size targets per update.
ARKit shifts +.054 log on average (photo SD .091), Hypersim +.017. A single global offset explains only part; AbsRel penalizes oversizing harder.
For the copy, **both** readouts solve focal/shift from points. Native uses a mask; `ReferenceFit` regularizes shift. Same seed-1 weights: .2335 → .1984.
I suspect late minibatches move both scalars at the nonzero LR floor. Initialization, room sampling and persistent camera errors could also explain the endpoints.
**Cheap check first (40 min).** On dev, swap our seed-1 scene scalar and log focal separately, then jointly, for seed 0's per photo; keep shape fixed.
If the joint swap removes less than half the raw gap, challenge the scale diagnosis. Diagnostic only; never fit a correction on dev.
`last.pt` overwrites history. Fork each of our 0/1 final model+Adam states twice; run 400 more updates at 1e-6/2e-5 with fresh stream/Torch seeds 90 and 91.
Track fixed dev raw and signed log size every 100 steps. Within-start raw spans ≥.015 tracking size support drift; both spans <.005 with ≥.015 between starts argue against it.
These forks measure sensitivity; the old trajectories are gone. Even if quiet, collect EMA alongside fresh controls at negligible extra training cost.

**One intervention:** in `train.py`, on the first successful `opt.step()` with `step+1 >= 6000` clone all detached FP32 parameters; on subsequent successful updates
run `avg.lerp_(p.detach(), .002)` under `no_grad` for each parameter. Save/restore shadows and RNG states; use final buffers. Never feed averages back.
Score step 8000 live (control) and EMA separately from each trajectory, distinct run directories and `last.pt` exports for `rescore_fit --source`.
Both blurred recipes, fresh DINO-S, all photos, 6+2, micro 2, unchanged 8k schedule. `Stream` pairs photos; `soften` draws global Torch RNG after unequal builds.
For all new arms pass one CPU generator seeded `4*(8000*seed+step)+i//2` per microbatch to every blur draw (`i` = batch offset). Leave Stage 6 intact.
Across seeds 3–8 report raw mean, sample SD, worst seed and paired gap SD; show native, fitted and per-seed lower separately for live and EMA.
Use EMA for both going forward only if our raw SD falls ≥⅓, paired gap SD falls, and copy SD rises ≤.002 (copy = lower dev raw per seed).
Also require each model's mean raw and shape on each set ≤1.02× live. Otherwise retain live for both. This is a stability screen, no accuracy claim.

## 2–3. Ranking and confirmation
Screen geometry on seed 3 by scale-fitted shape; rank finalists by mean paired guessed-camera raw AbsRel change over six seeds (3–8), equal dev-set weights.
Keep all images. Report per-seed changes, size and shape; a room interval misses seed noise. Retain the 5% raw/both better and 8% shape/both with raw no worse gates.
Stage 6 ends at 0–2. Average ours minus the lower-raw copy readout per seed photo by photo, then bootstrap rooms/scenes within sets for the 95% interval.
Upper <0 beats; upper <+.011 AND every seed <+.011 matches. Seed 1 (+.0246) already blocks a match. Report NYU/iBims/DIODE only as diagnostics.
**Hold confirmation on “level, not proven.”** Record this timing amendment now, before seed 2 lands. Write and close this verdict regardless; a veto cannot upgrade it.
Reserve the one look for a frozen positive dev claim under a preregistered comparison. Lock readouts on dev; require directional agreement, no retuning or second candidate.

## 4. One GPU, 14:00 today → 14:00 tomorrow (1,440 min)
Disable auto-resume now; preserve all 47 jobs paused. The old pool and 8-block base cannot isolate gains on today's recipe.
14:00–16:50 finish ours 2 (50), copy 2 + fitted (120); write verdict. 16:50–17:30 diagnostic (40: 12 continuation, 28 scoring).
17:30–13:30 seeds 3,4,5,6,7,8 in order, each ours 60 → copy 120 → extra EMA and fitted scoring allowance 20 (6×200 = 1,200).
13:30–14:00 scoring overrun reserve (30; idle if unused). No extra seeds appended to Stage 6.

## 5. Full scale
Carry diverse rooms (ARKit improved most), 5× geometry supervision (~10% shape gain), and randomized blur (Gaussian size response +.085 → +.004).
Keep the efficient direct decoder (22.9M/89 GFLOP vs 35.1M/351). Raw gains, camera generalization, parity and the benefit of averaging remain unproven.
