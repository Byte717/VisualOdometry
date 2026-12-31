# Test weight sharing before buying more training

**Hold GPU spending.** Finish the queued 8k runs unchanged. At 2k the six models span
0.32–0.36 raw AbsRel; even aligned (0.13–0.23) they trail released MoGe-2 S (0.05–0.07).
Fixing one scalar cannot close that shape gap. The released model (0.19 raw) has a different
training history; neither that comparison nor early convergence identifies an architectural effect.
Repeated processing could propagate room layout cheaply in parameters. It sees no new evidence,
can amplify mistakes, and an untied stack can learn the same function. Sharing saves weights,
not activation memory or forward work. Universal Transformers and iterative depth methods such
as IEBins already motivate refinement; the combination alone establishes no novelty.

## Reduce the matrix

1. Keep B0/B1 and the other finished runs as context. Merge E1 into `detail_depth` (D):
   same public DINOv2-S/14 prefix, supervised fine-tuning. Use D even if another baseline wins.
2. Diagnose E4 now without training. D already predicts fx, fy, centre and canonical scale;
   `ray_range` changes decoder and target too. Measure estimated vs supplied K and log focal error.
   In D only fx changes depth at substitution, by exactly fx_true/fx_est; compensation can hurt.
   On paired border-free crops resize back, transform K, compare overlapping Z and fx ratios at
   1.25 and 1.6 (latter beyond default training). Observed 1.02–1.19 vs expected 1.6 is weak.
   Zoom-out borders reveal zoom; stratify by padding and audit pixel-centre vs edge conventions
   (flip W−1−cx vs W−cx). Keep historical preprocessing fixed. If K matters, later compare
   estimated ray slopes vs UV through identical projections on D, with oracle rays separately.
3. Run E3 below first. Defer E6 until rays and recurrence independently win. Drop E5/E7.
   Defer E2: tiny correlated indoor data and replacing DINO confound initialization and compute.
   Any later masked EMA adaptation needs same-start extra supervised training at equal total FLOPs.
4. Drop E8 from training. Single-view projection is invariant to global point scaling. A latent
   predictor may complete semantics or copy contextualized targets. Before reconsidering, mask
   before encoding on every context path, use detached clean targets and compare true vs warped,
   shuffled, uniformly scaled and absent geometry at fixed context on held-out scenes. Require
   residuals to track local errors and residual-driven corrections to beat shuffled residuals.
   Earlier EMA hurt iPad (0.292→0.306); pose warp gave 0.283 and NYU 0.262→0.186.
   Different data, one seed, and EMA consistency isn't JEPA. Replicating pose supervision,
   which supplies independent metric evidence, is a stronger separate bet than E8.

## Exact small addition (`variant_recurrent.py`, shapes omit batch)

- At 480×640, concatenate normalized taps 2/4/6/8 → 1536×30×40; existing project → P
  128×30×40. Average pool 2/2 and flatten spatially → fixed E [300,128], gradients intact.
  H₀=E; q₀=center(Ew) [300,1]; s₀=log 3 + scene(pooled)[0] [1,1]. Pooled is 768-D
  CLS plus mean patches. Keep the other four scene outputs for the unchanged camera.
  s is canonical log scale; metric log scale is s+log(fx/W) for the camera actually used.
- Per step concatenate [H,E,q,broadcast(s)] → [300,258], affine → 128, then two distinct
  pre-LN residual blocks (global softmax attention, 4 heads × 32, divide logits by √32;
  GELU MLP 128→256→128), final LN → U. Reuse DINO spatial context; no extra tokens.
  H′=H+0.25U; q′=center(q+Uwq); s′=s+linear(mean_tokens U). Scalar heads start small.
  Center per image over all tokens, including padding, never label validity. No detach.
- Decode P+bilinear(H_T−E) once with D's unchanged RGB skips and convex head. Add separately
  resized q_T to resized raw output, recenter over all pixels, add s_T → field=log(ZW/fx).
  Return (field,Khat,None); inherited predict adds log(fx/W) once, clamps then exponentiates.
  Keep final-only metric + .5 calibrated + .4 camera + .5 sharp-edge loss. The decoder can
  compensate for q; centering fixes the mean, not the interpretation of intermediate geometry.

## Controls and decision rule (proposed thresholds, no new measurements)

- R=`share=True, iterations=2`; P1=`False,1` is a separately trained feedforward two-block
  addition with identical parameters; U2=`False,2` uses four blocks with independent mixers,
  norms and update heads, identical state equations and forward MACs. Only tying differs from R.
  If R wins, train R with `feedback=False`: condition every step on q₀,s₀, still accumulate
  deltas. Equality there rejects the need to feed back revised geometry/scale.
- Extra weights = 128 + distinct_steps × (33,152 mixer + 2×132,480 blocks + 513 LN/heads):
  R/P1 +298,753; U2 +597,378. Per step ~134.67M MAC/image:
  N[258d+2(8d²+2Nd)+d]+d, N=300,d=128. Excludes common initialization, resampling,
  norms and elementwise ops. Count 2 FLOPs/MAC; measure full train/inference costs,
  peak MPS memory and synchronized time including optimizer; U2 has more optimizer state.
- After queue, pair D/P1/R/U2 by seed, identical initial common weights and Stream(seed,step),
  batch 6 real + 2 synthetic, masks, splits, AdamW 1e−5/2e−4, warmup 200, cosine to .1.
  Log 2/4/8k, decide at 8k. Compare also at equal cumulative training FLOPs. Inspect R exits
  1/2 and stress-test 4 via `steps`; a truncated rollout cannot replace training P1.
- Primary: unknown-K raw AbsRel, average within visit/scene then equally across units per
  dataset, equal dataset weights. Report paired differences, aligned AbsRel, absolute mean
  log residual, RMSE, δ1, focal error, sharp boundaries and known-K results separately.
  Resample paired visits/scenes within source, not frames; show all five Hypersim scenes.
- Fund only a modest scaling pilot if R beats D, P1 and U2 by ≥5% relative each at 8k,
  improves both datasets, survives equal-compute comparison and three paired seeds with
  paired 95% intervals excluding zero, no material aligned/edge regression, and transfers
  to untouched indoor data. NYU already informed selection; no outdoor claim.
  A precise tie with P1 kills extra passes; U2 matching R leaves only parameter savings.
  Early-only or padding-only gains fail. Wide intervals mean inconclusive; keep spending on hold.
