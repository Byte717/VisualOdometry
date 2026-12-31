# Diagnosis

**Measured, one seed.** Below, A = ARKit dev, H = Hypersim dev; comparisons are `detail_depth` vs `moge_s`.
On A, median rescaling per photo cuts raw AbsRel from .312 to .130 vs .261 to .092. On H the changes
are .225 → .184 vs .193 → .133. Size is a big opportunity on A. It is a poor explanation for the
whole difference between models: on H the gap actually **grows** from .032 to .051 after rescaling.

**Where the size problem is.** Regrouping the rounded `per_scene.csv` rows by `true_median_m`:

| A visits | raw, ours / copy | mean signed log size, ours / copy | scaled gap |
|---|---:|---:|---:|
| <1 m (10) | .488 / .385 | +.268 / +.143 | .040 |
| ≥1 m (20) | .224 / .199 | −.054 / −.080 | .037 |

Those ten visits explain about 67% of the A raw gap. This exploratory cut uses truth for diagnosis only.
“Mostly a tenth of the photos” depends on how the tenth is selected. Pairing `analysis/*__long.csv`
by photo for these two models, the 30 A photos with largest **max** of their two raw errors (≥.639)
account for 35% of the signed gap; the other 270 still average .2375 vs .2001. Sorting on our losses
alone selects against us. All 11 A photos with our raw >1 have positive log size error; four share visit 481927.

**Camera check.** For our base, `log Z = shape + scene + log(fx/W)` (`candidates.py:170-191`).
Substituting true fx subtracts `focal_log` from `size_log` exactly before clipping and cannot change
median-scaled shape. On that same top 30, mean absolute log size goes from .611 to about .605 by subtraction.
Over all A, the triangle inequality leaves at least .23481 − .04745 ≈ .187. This is stronger evidence
against a simple focal fix than comparing focal errors across models. The copy fits an additive Z shift
jointly with focal (`moge_s.py:144-152`); its focal error needn't propagate like ours. Learned reliance
on camera or padding cues remains possible; exact raw gains with known K are unknown.

**Size hypothesis.** A single view admits multiple physical scales even with correct K. Only 47 real visits
anchor the learned prior; the 6:2 mix makes appearance a clue to distance (train medians 1.29 vs 4.34 m).
Weak cues could pull close views too far and distant views too near, consistent with the reported .71
error correlation. A train/dev medians are similar; a simple distribution shift is unconvincing. Regressing
log(pred/truth) on log truth also puts truth on both sides; the slope alone doesn't justify stretching predictions.
The symmetric, nearly L1 log penalty treats 2× and ½× alike; AbsRel charges 1 and .5 respectively.

**Shape evidence.** The copy wins scaled error in all 30 A visits and all five H scenes, but raw in only
23 and three. On H, `ai_023_010` and `ai_029_002` alone contribute +.094 and +.071 to a five-scene
sum of +.160. Raw rankings are fragile. H log-spread ratios are almost identical (.877 vs .871).
Yet H scaled error below 1.5 m is .703 vs .493, above 5 m .157 vs .144. On `ai_029_002/cam_02/0017`
our size log is −.055 but near-bin error is 5.30 vs 1.62. Inspect foreground placement within deep rooms.
Bin means exclude photos with <500 qualifying pixels; their contributions to total error are unknown.

`ANALYSIS.md` overstates “flat” and “best”: `diagnose.py:61-86` calls everything outside dilated jumps
non-edge (97.7% A, 93.3% H on average), including slopes. Median scaling optimizes absolute log residual;
the affine fit minimizes squared relative error before clipping, allows negative slopes and can worsen AbsRel.
Raw minus aligned error therefore cannot isolate a causal share. Even affine gaps are .030/.043.
For example the copy's .324 scaled becomes .626 affine on the H photo above. Check all 300 IDs per split:
`diagnose.py:57-59,112-119` silently drops invalid predictions that `bench.py:93-97` flags. All 300 are present here.

**Shape hypothesis.** Blocks 9–12 are discarded and four taps squeezed from 1,536 channels to 128 then 64
(`candidates.py:159-163,222-225`, `moge_reference/depthpro_decoder.py:49-58,87-89`). The copy has
late features, a wider spatial path and aligned geometry plus normal supervision (`moge_s.py:44-59,109-127`).
Our robust metric gradients saturate: with all pixels valid and errors large and same-sign, subtracting
the spatial mean nearly cancels the shape gradient. Explicit differences reach only 16 px and only H
(`candidates.py:132-146,194-211`). I suspect weak supervision of relative layout across objects, compounded
by lost context. The individual causes are unknown; the cost difference alone is large (63 vs 351 inference GFLOP).

## Ranked fixes

Unless specified, change one thing vs `detail_depth__long` (.26877), reuse its seed, data order, augmentation,
optimizer and 8k × 8 schedule, microbatch 2. Times are estimates for one 4080, serial, excluding scoring.
Screen on unknown-camera raw AbsRel, photos → visits/scenes → equal A/H. Reject for promotion unless ≥5%
lower overall (base threshold .25533) and both improve. Mechanism checks below are additional. Confirm with
seeds 1/2, paired scene bootstrap and the study's shape/boundary guardrails. No evaluation labels as inputs.

### 1. Spend the same 48,000 real draws on more visits
In `data.py:24-30,82-107` let `rows` merge a frozen second train manifest, retaining each row's root and
original source. Add the 19,450 A frames from `more_data.py:94-135`; assert disjoint visits, deduplicate IDs,
hash the combined list. Keep frame sampling and H fixed. Expected draws per real frame fall from 7.2 to 1.8.
Test A expansion alone first (~23–27 min). Reject the scale explanation if A absolute log size and close-visit
raw don't fall. Risk: fewer repeats and a slightly farther prior. Once H is complete, test its addition separately
against the A-expanded run (~25 min), excluding dev volumes (`more_data.py:153-172`); require lower H scaled
error too. This tests the data package; separating visit diversity from frame count would require a matched subset.

### 2. Teach ratios between distant parts of the image
In `candidates.py:_MetricMixin.loss`, add .25 times per-image mean `_robust(error[i]-error[j])` for
512 valid pairs ≥160 px apart. Draw half uniformly and half across near/far depth quartiles; skip unreliable
LiDAR boundaries and empty sets. Use a step-seeded generator. This cancels scene and focal terms, retains
depth contrast lost under affine alignment, and trains shape when both depths are too large by different factors.
Test vs unchanged loss (~24–27 min); refute if scaled error fails to fall on both or H near-bin error persists.
Risk: noisy extremes. Log held-out pair error on fixed uniform pairs to detect gains confined to sampled tails.

### 3. Test whether the frozen model already knows when to shrink
Add a scalar calibrator after `DetailDepth.predict`: multiply by `exp(.4*tanh(linear(x)))`, zero initialized.
Use predicted log-depth quartiles, predicted log(fx/W) and spatial log-depth spread. Fit on **unused train scenes**
from the new downloads with the original frozen checkpoint, never one trained on those scenes. Cache features
and 512 valid predicted/true ratios per training frame; minimize mean `abs(multiplier*ratio−1)` with equal
source weights. Cache 2,048 frames per source, then fit on CPU (~2–5 min total once both sources exist).
Compare identity and a fitted constant on the same cache. Reject conditional correction if it can't beat both
on dev or worsens close A. Shape is invariant. Risk: encoding source identity; report signed bias by distance.

### 4. Stop padded pixels steering scale
`data.py:48-67` pads about half the draws; at zoom .8 about 36% is border. `_field` centers over it
(`candidates.py:173-175`), while losses mask it out. A constant change on the border alone shifts every
valid prediction. Pass the transformed image footprint from `augment` through `Stream`; in training add
`mean(field) − mean_on_footprint(field)` to the field before both depth losses. Keep gradients through both;
full-frame inference is unchanged. Use image support, never LiDAR validity, for centering.
First log this offset on cached augmented train batches; negligible offsets and gradients weaken the case.
Same zoom and stream vs base (~23 min); reject if A absolute log size doesn't improve. Risk: holes still matter.

### 5. Supervise surface tilt directly from predicted depth
In `candidates.py:_MetricMixin.loss`, on H only back-project predicted and true Z using training K at stride 4.
Cross horizontal and vertical secants, normalize, add .1 mean `1−dot` on valid nondegenerate triples away
from GT jumps. Average per frame with zero for A. This tests orientation supervision without an inference head.
The copy gets normal labels (`moge_s.py:119-127`); its H non-edge advantage is .051.
One run vs base (~25 min); reject if H normal angle and non-edge scaled error don't both improve.
Risk: unstable normals near discontinuities; mask tiny cross products and check boundary F1.

### 6. Make sharp-loss weighting independent of microbatch order
`candidates.py:125-129,204-211` averages over nonempty images; `train.py:145-150` then weights each pair
by ¼. The two H frames together give edge coefficient .125, apart .25, versus .5 on an unsplit batch.
Use per-frame edge losses (zero for A). Replace `.5 * edge` with `(13/14) * mean_over_microbatch(edge_i)`.
After accumulation that's 13/56 ≈ .2321 times the H mean, preserving expected weight (together probability 1/7).
On fixed residual tensors compare both permutations to this full-batch gradient in seconds; require numerical agreement.
Only then test vs base (~23 min); unchanged H shape refutes practical benefit. Low priority: bias may be small.

## Predictions before results

Point guesses for dev raw AbsRel. Yes means ≥5% lower than the listed control; for pending controls I use
my forecasts. I expect both splits to improve for each yes. `reference_fit` has no registered win test;
I use the native readout on the same weights as a descriptive control.
Two caveats: `detail_patches` keeps both metric terms and averages local levels (`variants_loss.py:120-122,157-176`).
W5 swaps a bundle including auxiliary heads; its centered fit also gives zero gradient from center error
(`variants_loss.py:26-36,283-285,303-316`). Neither comparison alone identifies the value of patch loss.

| Run | Control | ≥5%? | Expected | Reason |
|---|---|:---:|---:|---|
| detail12 | detail_depth__long | Yes | .248 | Late context helps layout and scale. |
| detail_pyramid | detail12 | No | .241 | Wider layout path helps; taps and scale head also change. |
| detail_patches | detail_depth__long | Yes | .251 | Aligned gradients help despite the short encoder. |
| detail12_affine | detail12 | No | .238 | Better local shape; weak constraint on relative range. |
| reference_fit | moge_s__long (.227) | No | .231 | Ridge may stabilize flat views but trades shift bias. |
| reference_simple | reference_fit | No | .251 | Losing aligned and normal losses hurts; W5 reverse win expected. |
| detail_vitb | detail12 | Yes | .231 | Stronger context, limited by the same narrow decoder; 88 M is diagnostic only. |

## The one thing I would do first
Freeze and verify the 396 new ARKit visits, then run fix 1 against the original base.  
Keep Hypersim, architecture, loss and step budget fixed; compare paired visits, especially those below 1 m.  
Check whether absolute log size falls without sacrificing scaled shape, then apply the two-split screen.
