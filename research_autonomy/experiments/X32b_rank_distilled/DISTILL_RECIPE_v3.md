# Distillation recipe v3 (X32b): frozen compressed matrices, trained zero-start residuals, both depth heads, a do-no-harm gate

Written 2026-12-25, at the team lead's request and before any distilled X32b number exists. It is v2 (`../X35_loops_lowrank/DISTILL_RECIPE.md` at 6117629) with the changes below.

X34's diagnostic (a427779 and 84aaea3, `../X34_width_pruning/RESULT.md` §6) motivates them. Fifty v2 steps tripled the error of a student that started near the teacher. The cause was AdamW at batch 1 moving the pretrained weight matrices; bf16, norms and LayerScales were not to blame.

The reference implementation is `code/x32b.py`: `distil_v3`, `loss_v3`, `probe`, `gate_ok`, `groups`, `LRLinear`, `build_student`, `teacher_cache_v3`. Order and schedule are x35's `train_order` and `lr_factor`, unchanged.

## What changes from v2, and why
| | v2 (6117629) | v3 | reason |
|---|---|---|---|
| Pretrained matrices and their SVD factors | trained at 3e-5 | **frozen** | X34 §6: moving them is what harms |
| What trains | everything not frozen by the family | a zero-start low-rank **residual** on each matrix (3e-4), plus each block's **norms, biases and LayerScales** (3e-5) | the lead's v3 point 1 |
| Loss | K head only | **K and U heads**, equal weights | X35 showed the K-only loss distorts the U error (lead's point 2) |
| Gate | none | **do-no-harm probe** at step 0 and after step 50 | lead's point 3 |

Unchanged from v2: teacher, photo pool, inputs, order, steps, optimizer, schedule, clipping, precision, soft log and evaluation.

## Teacher and targets
- **Teacher:** the full MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5), frozen, fp32 with TF32 off, 3600 tokens.
- **Targets per input,** cached once per job:
  - d_K,t: K-mode depth with the true focal, written out as X32's `k_depth`;
  - d_U,t: U-mode depth with the camera unknown, written out as `u_depth` (below).
  - Each is stored as its log, plus a validity mask: MoGe mask > 0.5, depth finite and > 0.
- **U-mode depth:** (z + s_U)·metric_scale, exactly as MoGe's `infer(fov_x=None)` computes it.
  - s_U is MoGe's own camera-unknown solve: `recover_focal_shift` with no focal, scipy LM with ftol 1e-3 on 64×64 nearest-downsampled masked points.
  - Its objective has the focal profiled out in closed form: E(s) = Σ|f(s)·p − uv|², with p = xy/(z+s) and f(s) = Σ(p·uv)/Σ(p·p).
  - Gate G1u checks it against `infer()`.

## Frame pool, inputs, order, steps (as v2)
- **Pool:** the 165 KITTI benchmark photos (MoGe loader, 750×375 cut) of the 7 calibration drives in `sample.json`, in the loader's order. Each is used with its left-right mirror: 330 inputs.
- **No truth:** depth truth is deleted after loading; the intrinsics are used. No held-out drive and no drive of 2011-09-26 is ever used for training.
- **Steps:** N = 1300 per arm, batch 1.
- **Order:** the one fixed sequence `x35.train_order(165, 1300)` (concatenated permutations from `numpy.random.default_rng([20261225, 3])`), the same for every arm.

## What trains and what is frozen
- **Frozen:**
  - each of the 96 matrices of the 24 blocks, either as its rank-r SVD truncation P = U_r·S_r, Q = V_rᵀ (fixed buffers) or, where the arm keeps it dense, as the pretrained matrix;
  - everything outside the blocks.
- **Trained, new (lr 3e-4):** a residual B·A on each of the 96 matrices.
  - B (m×q) starts at 0. A (q×n) starts at N(0, 1/n) from `torch.Generator` seeded with 20261225·1000 + 10·block + matrix index, so it is the same in every arm.
  - q = 31 on every matrix: the rank whose total over the 96 matrices (24·31·16,384 = 12,189,696) is closest to X35's 12,042,240 new parameters.
  - The matrix computes x(PQ + BA)ᵀ + bias, or x(W + BA)ᵀ + bias where dense. Every student therefore starts exactly at its untrained arm.
- **Trained, pretrained (lr 3e-5):** the 10 small tensors of each block, checked by name: norm1 and norm2 (weight and bias), the four matrix biases, ls1 and ls2.
- **Departure from the lead's wording, with its reason.** The lead wrote "a residual per *compressed* matrix". v3 puts one on all 96 matrices, dense ones included. In X32b's allocation the A, D and E arms keep 10 of 24 blocks dense, while C keeps none. A residual on compressed matrices only would give C 96 residuals and the others 56, and a different matrix budget. With all 96, every arm has the same trainable count and the same matrix budget, so the arms differ only in where the rank goes. The residual's parameters count toward the arm's size.

## Loss
For each input and each head h ∈ {K, U}:
- ℓ_h = mean, over pixels where the teacher is valid and the student's d_h is finite, of (s(d_h,student) − ln d_h,t)²;
- s(d) = ln d for d ≥ 0.1 m, and its tangent ln 0.1 + (d − 0.1)/0.1 below, as in v2.

The loss is (ℓ_K + ℓ_U)/2, i.e. equal weights; the mean keeps v2's scale for the clip.
- A head with no usable pixel is left out for that step, and counted.
- A step with no usable pixel in either head is skipped, and counted.

The student's depths are fp32 from the network's outputs. Each uses MoGe's own shift solve, plus the implicit-function gradient of the shift: one exact Newton step whose value is removed.
- K: X32's `implicit_shift`, with the focal fixed.
- U: `implicit_shift_u`, on the profiled objective, by autograd. Selftest: matches finite differences 0.977544 vs 0.977544; a uniform z change moves the shift by −1; scaling x and y leaves it unchanged.

## Optimization (as v2)
- AdamW, β (0.9, 0.999), ε 1e-8, weight decay 0.
- Schedule: linear warm-up over 50 steps from 0, then cosine to 0 at step N (`x35.lr_factor`).
- Gradient-norm clip 1.0 over all trainable parameters. A step with a non-finite norm is skipped and counted.
- bf16 autocast for the network's forward and backward; parameters, optimizer state, depths and loss in fp32. Every evaluation and probe is fp32 with TF32 off.

## Do-no-harm gate (fixed before the run)
- **Probe:** the v3 loss in fp32 against the fp32 teacher.
  - Photos: the first 20 of `sample.json`'s 64 calibration photos, not mirrored, their truth deleted. They are in the training pool; no held-out photo is ever probed.
  - Run at step 0 (before any update), after step 50, and at the end (description).
  - The probe is the mean over the 20 photos. A photo with no usable pixel makes it NaN, and NaN fails.
- **Arms:** pass if probe(50) ≤ probe(0).
- **Full-model control F:** the full model as the student, with every matrix dense plus the same residual and the same trainable tensors, trained 50 steps on the same schedule.
  - Its step-0 probe is 0 by construction, since the student equals the teacher in fp32, so the literal rule could never pass.
  - F instead passes if probe(50) ≤ τ = 1e-3, a root-mean-square log error of about 3.2 % from itself. Two anchors, both fixed before the run:
    - it is 25× the bf16 floor (4e-5, the full model under autocast against itself in fp32, X34 §6);
    - in RMS terms it is about 0.27 of X34's W-F, which reached 11.5 % (its K-only v2 probe, 0.0133) and was "little loss" on the held-out set.
- **If F fails,** the family is not read (`RULES.md` §5). The arms then run only their 50 gate steps, and nothing is evaluated after training.
- **If an arm fails,** its training stops at step 50 and its held-out "after" evaluation is not run. It is reported as "recipe harms", and its distilled number does not exist to be read.

## Evaluation (as X32)
- **Photos:** X32's 200 held-out photos (21 drives of 2011-09-26), evaluated before training (the untrained arm, description) and after.
- **Metrics:** AbsRel and mean |ln scale|, K and U, raw metric depth; drive-clustered 95 % interval, 10,000 redraws, seed 20261225.
- **Distance to the teacher (description):** mean |ln d_K − ln d_K,full| over GT-valid pixels.

## Limits
- **One seed per arm; not tuned.** No learning rate, q, N or τ was tuned. They were fixed before any X32b loss was seen, and the smoke run shows no loss, probe or gate outcome.
- **KITTI only.** Distilling on KITTI drives flatters a KITTI test compared with other sets.
- **Possible probe overlap.** The probe photos are in the training pool, so the gate checks that the training objective does not rise. It does not check generalization.
