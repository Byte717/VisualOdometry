# Shared distillation recipe (X35, X32b, X34): equal training across the three compression families

Written 2026-12-25 by X35 at the team lead's request, before any distilled number exists. X35's own use of it is in its RULES.md §3. The reference implementation is `code/x35.py` (`teacher_cache`, `distil`, `train_order`, `make_opt`, `set_lr`, `lr_factor`), frozen at X35's freeze commit. A family that uses the recipe states in its own rules any point where it departs from it, and why.

## Teacher and targets
- **Teacher:** the full MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5), frozen, run in fp32 with TF32 off, 3600 tokens.
- **Target per input:** the teacher's K-mode depth d_K,t, i.e. MoGe-2's depth with the true focal, written out as X32's `k_depth`. It is cached once per job:
  - ln d_K,t;
  - a validity mask: MoGe mask > 0.5, d_K,t finite and > 0.

## Unlabeled frame pool (calibration drives only)
- **Photos:** all 165 KITTI benchmark photos (MoGe loader, 750×375 cut) of the 7 calibration drives in X32's `sample.json`: 2011_09_28_drive_0002, 09_29_0071, 09_30_0016, 09_30_0018, 09_30_0027, 10_03_0027, 10_03_0047 (23–24 photos each).
- **Order:** the loader's `.index.txt` order.
- **Inputs:** each photo plus its left-right mirror, 330 inputs.
- **No depth truth:** the depth truth of these photos is deleted after loading and never used. The intrinsics are used (the K-mode focal).
- **Never used for training:** no held-out drive, and no drive of 2011-09-26.

## Student loss
For each input: the mean, over teacher-valid pixels where the student's d_K is finite, of (s(d_K,student) − ln d_K,t)².
- s(d) = ln d for d ≥ 0.1 m; below that, its tangent ln 0.1 + (d − 0.1)/0.1.
  - The tangent lets pixels that the student puts at ≤ 0 m get a gradient. A plain log would drop them, while evaluation scores them at 1e-3 m.
  - This was added at X35's review, after the first commit 2c20b04.
- The student's d_K is computed in fp32 from the network's outputs. It uses MoGe's own shift solver with the true focal, plus the implicit-function gradient of the shift (`k_depth(..., implicit=True)`).
- A step with no usable pixel is skipped and counted. The fraction of pixels below 0.1 m is logged every 50 steps.

## Optimization
- **Batch** 1.
- **Steps:** N = 1300 per arm (fixed), about 3.9 passes over the 330 inputs.
- **Order:** one fixed sequence of (photo, mirror) pairs, from concatenated permutations drawn with `numpy.random.default_rng([20261225, 3])` over the items `[(i, f) for i in range(165) for f in (0, 1)]`. Every arm of every family uses the same sequence.
- **Optimizer:** AdamW, β (0.9, 0.999), ε 1e-8, weight decay 0.
- **Learning rates by parameter kind:**
  - newly added parameters that start at zero effect (low-rank deltas, adapters): 3e-4;
  - per-branch scalars: 3e-3;
  - any parameter that starts from pretrained values (dense weights, SVD factors of pretrained matrices, kept channels): 3e-5 (X32 §8's value).
- **Schedule:** linear warm-up over 50 steps from 0, then cosine to 0 at step N.
- **Clipping:** gradient-norm clip 1.0 over all trainable parameters. A step with a non-finite gradient norm is skipped and counted.
- **Precision:** the network's forward and backward run under bf16 autocast; parameters, optimizer state, K depth and loss are fp32. Every evaluation is fp32 with TF32 off.
- **Seeds:**
  - new factors start from a `torch.Generator` seeded by the family's rule (X35: 20261225·100 + position);
  - zero-started factors start at 0, so every student starts at its untrained arm.
- **Frozen:** everything not trained stays frozen, and the family checks it bit-identical after each arm.

## Evaluation (unchanged from X32)
- **Photos:** X32's 200 held-out photos (21 drives of 2011-09-26), before and after distillation.
- **Metrics:** AbsRel and mean |ln scale|, with the camera given (K) and not given (U); raw metric depth.
- **Noise:** the drive-clustered interval (10,000 redraws, seed 20261225, percentile 95 %).
- **Distance to the teacher (description):** mean |ln d_K − ln d_K,full| over GT-valid pixels.

## Budget per arm (ilab3, RTX 4500 Ada; X35 probe 2109613)
| item | time |
|---|---|
| training step, 24-position student | 0.238 s (peak 8.4 GiB) |
| training step, 17-position student | 0.189 s |
| one arm's training (1300 steps), 24 positions | ≈ 5.2 min = 0.086 GPU h |
| one arm's training (1300 steps), 17 positions | ≈ 4.1 min |
| teacher cache (330 inputs, once per job) | ≈ 1.7 min |
| evaluation, 200 photos | ≈ 1.1 min per stage (before, after) |
| one trained arm with both evaluations, 24 positions | ≈ 7.4 min ≈ 0.12 GPU h |

So at a 1.5 GPU h cap, a family fits about 9 trained arms plus its fixed costs: loading ≈ 1.2 min, the full model ≈ 1.1 min, the teacher cache, and any scoring pass.

A student that is faster per step (narrower, or fewer positions) still trains N = 1300 steps. Equal training here means equal steps, inputs, order and recipe, not equal seconds.

## Limits
- **One seed per arm.** Seed-to-seed training noise is not measured by the drive-clustered interval.
- **Not tuned.** The learning rates and N were fixed before any distilled number and are not tuned.
- **KITTI only.** Distilling on KITTI drives flatters a KITTI test compared with other sets; say this beside every distilled number.
