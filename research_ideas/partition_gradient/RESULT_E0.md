# RESULT E0: exact checks of the theory behind split-train-merge

Experiment group E0 of `SPEC.md` (E0a, E0b, E0c). CPU only, float64 unless stated. No test split is read.
Status: done. All three parts ran in one process, exit status 0, `run_end` row status `ok`.

## Question

Before any learning experiment, check the mathematical facts that idea 1 (cut the data into chunks, train
each chunk on its own node, put the weights back together) rests on:

- **E0a.** For ridge regression, does a Gram-weighted merge of shard solutions reproduce the full-data
  solution exactly, for any partition? Does the plain average not?
- **E0b.** For logistic regression (not quadratic), how close do the plain and Hessian-weighted merges get
  to the full-data optimum, and how much does one full-data Newton step from the merge recover?
- **E0c.** In the weak base MLP, does one small gradient step on shard j change the loss of shard k by
  -eta * gbar_k . gbar_j (first-order prediction)? How aligned are the shard gradients for random vs
  clustered shards?

## Symbols

- K: number of shards (4 unless stated). Shard j holds rows X_j, targets y_j, n_j rows.
- G_j = X_j^T X_j: Gram matrix of shard j. lam: L2 strength (1e-3). I: identity.
- w_full: full-data solution. w_j: shard-j solution. w_merge: a merged vector.
- "rel dist" = ||w_merge - w_full|| / ||w_full|| (Euclidean norms).
- gbar_j: mean loss gradient on shard j, all MLP parameters as one vector (1761 numbers).
- L_k: mean BCE loss on shard k. eta: step size. theta0: base-model parameters.
- Relative error of the first-order prediction: |dL_meas - dL_pred| / |dL_pred|, with
  dL_meas = L_k(theta0 - eta gbar_j) - L_k(theta0) and dL_pred = -eta gbar_k . gbar_j.
- c_lit = sum_{j != k} gbar_j . gbar_k / sum_j |gbar_j|^2 (the SPEC formula, literally).
  c_norm = c_lit / (K - 1). See deviation 3: only c_norm has the stated "near 1 for random" behaviour.
- ARI: adjusted Rand index between a partition and the planted task's true sub-population id g
  (diagnostic only; 1 = identical up to relabelling, 0 = unrelated).

## Commands, script, code identity

```sh
cd /Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_ideas/partition_gradient/code
OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python e0_theory.py run all > ../logs/e0_theory.log 2>&1   # exit 0
OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python e0_theory.py summary
```

- Script: `code/e0_theory.py`. Records: `results/e0_theory.jsonl` (2610 rows). Machine-made tables:
  `results/e0_theory_summary.md`. Log: `logs/e0_theory.log`.
- Code identity (Recorder `code` field, sha256 prefix of e0_theory.py + common.py): **28c6de367855324b**.
  Run id `20261223-224838-6926`. The script was not edited after the run.
- Runtime: 3.2 s of compute in total (E0a 1.06 s, E0b 0.29 s, E0c 1.85 s), 1 thread, nice 15.
- Seeds: 0-4 (5 seeds, as the task asked). No tuning happens in E0, so tuning seeds 100-102 were not used.

## Configuration

- **E0a.** x ~ N(0, I_20), n = 4000, w* ~ N(0, I). Target `linear`: y = X w* + 0.1 eps (as specified).
  Extra target `misspec`: y = X w* + (x_1^2 - 1) + 0.1 eps (a curved truth, so shard optima differ).
  No intercept (zero-mean data). Full: w_full = (X^T X + lam I)^-1 X^T y. Shard j uses lam/K, so the
  shard objectives add up to the full one. Partitions: `random` (equal blocks of a permutation),
  `kmeans-x` (sklearn KMeans, n_init = 10, random_state = seed), `sorted-x1` (sort by x_1, cut into 4
  equal blocks: the deliberately extreme one), extra `random-400` (400 shards of 10 rows each, fewer rows
  than the 20 dimensions). Merges: `avg` (plain mean), extra `size-avg` (n_j-weighted), `regmean`.
- **E0b.** Planted task train split (6000 x 20, plus an intercept column, all 21 weights penalised).
  Objective F(w) = sum_i logloss_i(w) + (lam/2)|w|^2, lam = 1e-3; shard objectives use lam/K.
  Damped Newton (Armijo backtracking) until Newton decrement^2/2 < 1e-14; every full and shard run
  converged (full: 4 iterations; shards: at most 8). Merges: `avg`, `hess` = (sum_j H_j)^-1 sum_j H_j w_j
  with H_j the Hessian of shard j's objective at its own optimum w_j (one communication round).
  Reference `zero` = the usual Newton start w = 0. Then one and two **pure** (undamped) full-data Newton
  steps from each point. Val accuracy on the planted val split (3000).
- **E0c.** Base model: `common.MLP(20, [32, 32], 1, seed=s)` trained by
  `common.train_to_target(base, D, 0.80, lr=0.05, seed=s)` (SGD, momentum 0.9, batch 64): 100-150 steps,
  val acc 0.802-0.812. Shards: KMeans(4, n_init=10, random_state=s) on the base model's last hidden layer
  (`kmeans-h`, the specified one), plus `random` and `kmeans-x` (extras) for comparison, plus
  `oracle-g(diag)` (true sub-populations; alignment diagnostic only). For each ordered pair (j, k), 16 in
  all, and eta in {1e-1, 1e-2, 1e-3, 1e-4}: one plain step theta0 - eta gbar_j, no momentum. Done in
  float64 (main) and float32 (to show the rounding floor). Extra: the summed step
  theta0 - eta sum_j gbar_j (the `sum` merge of one-step updates) against its first-order prediction.

## E0a. Ridge: Gram-weighted merge vs plain average

The identity, in two lines. Shard j solves (G_j + (lam/K) I) w_j = X_j^T y_j. Summing over j:

    sum_j (G_j + (lam/K) I) w_j = sum_j X_j^T y_j = X^T y = (X^T X + lam I) w_full,   and   sum_j G_j + lam I = X^T X + lam I,
    so  w_regmean = (sum_j G_j + lam I)^-1 sum_j (G_j + (lam/K) I) w_j = w_full   for ANY partition.

The plain average equals w_full only if all (G_j + lam I/K) are equal or all w_j are equal.

Max absolute coordinate error |w_merge - w_full|, mean over the 5 seeds (max over seeds in brackets);
"spread" = mean_j ||w_j - w_full|| / ||w_full|| (how different the shard solutions are).

| target | partition | K | avg | size-avg | regmean | spread | max cond(G_j + lam I/K) |
|---|---|---|---|---|---|---|---|
| linear | random | 4 | 4.3e-4 (6.7e-4) | same | 4.9e-15 (6.2e-15) | 0.003 | 1.8 |
| linear | kmeans-x | 4 | 1.0e-3 (1.4e-3) | 1.0e-3 | 5.1e-15 (7.1e-15) | 0.003 | 3.7 |
| linear | sorted-x1 | 4 | 9.1e-4 (2.4e-3) | same | 5.6e-15 (7.1e-15) | 0.003 | 10.9 |
| linear | random-400 | 400 | 1.04 (1.30) | same | 6.0e-15 (8.9e-15) | 0.696 | 3.1e7 |
| misspec | random | 4 | 5.3e-3 (7.8e-3) | same | 4.8e-15 (6.7e-15) | 0.043 | 1.8 |
| misspec | kmeans-x | 4 | 2.9e-2 (4.9e-2) | 2.6e-2 | 5.1e-15 (7.6e-15) | 0.102 | 3.7 |
| misspec | sorted-x1 | 4 | 4.7e-2 (6.7e-2) | same | 5.6e-15 (7.1e-15) | 0.307 | 10.9 |
| misspec | random-400 | 400 | 1.02 (1.25) | same | 5.6e-15 (9.3e-15) | 0.756 | 3.1e7 |

("same": equal-size shards, so size-avg = avg.) Largest |w_full| coordinate per seed: 1.75 to 2.59.

Observed:
- RegMean matches w_full to about 1e-14 in every one of the 40 (seed, target, partition) cases, including
  400 shards that are each under-determined (10 rows, 20 unknowns, condition number 3e7). Worst
  max-error / max(1, max|w_full|) = 3.7e-15.
- Plain averaging is off by 3e-4 to 7e-2 with 4 shards, and by about 1.0 (half the norm of w_full) with
  400 tiny shards.
- The plain-average gap follows the spread of the shard solutions, not the partition type by itself. With
  the well-specified linear target every shard estimates the same w*; the spread is 0.003 for all three
  partitions and the ordering random < kmeans-x < sorted-x1 holds in only 1/5 seeds. With the curved
  target the spread grows (0.043 / 0.102 / 0.307) and so does the gap (5.3e-3 / 2.9e-2 / 4.7e-2 mean;
  ordered in 4/5 seeds; random smallest in 5/5).

## E0b. Logistic regression: plain vs Hessian-weighted merge, then Newton steps

Full-data optimum: val acc 0.652 mean (0.630-0.668 across seeds). A single linear rule cannot fit the 4
planted rules, so this is low by design. |w_full| = 1.43 mean. Means over 5 seeds:

| partition | ARI with g | merge | rel dist | val acc | gap/ex | rel dist, 1 Newton | val acc, 1 Newton | rel dist, 2 Newton |
|---|---|---|---|---|---|---|---|---|
| random | 0.00 | avg | 0.027 | 0.652 | 3.2e-5 | 1.2e-4 | 0.652 | 3.8e-9 |
| random | 0.00 | hess | 0.011 | 0.652 | 7.5e-6 | 4.1e-5 | 0.652 | 5.5e-10 |
| - | - | zero (reference) | 1.000 | 0.494 | 0.069 | 0.130 | 0.652 | 5.6e-3 |
| kmeans-x | 1.00 | avg | 4.50 | 0.545 | 2.03 | 186.7 | 0.444 | 1.4e6 |
| kmeans-x | 1.00 | hess | 0.612 | 0.644 | 0.023 | 0.079 | 0.652 | 2.0e-3 |
| sorted-x1 | 0.43 | avg | 0.607 | 0.597 | 0.160 | 0.885 | 0.575 | 7.6 |
| sorted-x1 | 0.43 | hess | 0.293 | 0.649 | 0.005 | 0.017 | 0.652 | 1.3e-4 |

gap/ex = (F(w) - F(w_full)) / 6000, the objective gap per training example.
Shard models applied to the whole val set: 0.647 (random), 0.614 (kmeans-x), 0.614 (sorted-x1) mean.

Paired val-accuracy differences against the full-data optimum, accuracy points, mean [95% bootstrap CI]
over 5 seeds (`common.paired_ci`):

| partition / merge | at the merge | after 1 Newton step |
|---|---|---|
| random / avg | +0.01 [-0.05, +0.06] | +0.00 [+0.00, +0.00] |
| random / hess | +0.03 [-0.01, +0.07] | +0.00 [+0.00, +0.00] |
| kmeans-x / avg | -10.65 [-12.82, -8.77] | -20.80 [-22.77, -18.83] |
| kmeans-x / hess | -0.77 [-1.18, -0.38] | +0.02 [-0.07, +0.11] |
| sorted-x1 / avg | -5.47 [-8.67, -2.26] | -7.70 [-15.16, -1.87] |
| sorted-x1 / hess | -0.30 [-0.48, -0.09] | +0.01 [-0.05, +0.05] |

Observed:
- The Hessian merge is closer to w_full than the plain average in 14/15 (seed, partition) cases (the
  exception: one random-partition seed, where both are within 0.015).
- One Newton step from the Hessian merge lands within rel dist 0.101 (worst seed, kmeans-x) and two steps
  within 3.9e-3; on random shards one step reaches 1e-4. It beats one Newton step from zero in 15/15.
- One pure Newton step from the plain average makes things worse on clustered shards: farther from w_full
  in 5/5 kmeans-x seeds (rel dist 4.5 -> 187, val acc below chance, 0.444) and 2/5 sorted-x1 seeds.
  Reason: the plain average of very different shard optima (|w_j| from 5.5 to 32 on kmeans-x shards,
  vs |w_full| = 1.4) lies far outside the region where undamped Newton converges.
- Interpretation: the Hessian-weighted merge is the E0a identity applied to each shard's local quadratic
  model; it is exact only if each shard loss is quadratic, so its error grows with shard heterogeneity
  (0.011 random, 0.29 sorted, 0.61 kmeans-x), but it stays in the Newton convergence basin.

## E0c. First-order interference in the base MLP

Base models: 100, 125, 125, 150, 150 SGD steps to reach 80% val (val acc 0.802-0.812), 1761 parameters.
kmeans-h shard sizes are unequal (smallest 618, largest 3020 of 6000). ARI with g: kmeans-h 0.42-0.89
(partial recovery); kmeans-x 1.000 in all 5 seeds (exact recovery; see Surprises).

Median relative error of the first-order prediction, float64, over the 16 ordered pairs x 5 seeds = 80
values per cell (j = k: 20 values; j != k: 60 values):

| shards | pairs | eta = 1e-1 | 1e-2 | 1e-3 | 1e-4 | log-log slope (1e-1 to 1e-3) |
|---|---|---|---|---|---|---|
| **kmeans-h** | all 16 | 0.305 | 0.039 | **0.003** | 3.9e-4 | **1.00** |
| kmeans-h | j = k | 1.098 | 0.127 | 0.012 | 9.7e-4 | 0.98 |
| kmeans-h | j != k | 0.212 | 0.020 | 0.002 | 2.2e-4 | 1.00 |
| random | all 16 | 0.417 | 0.041 | 0.004 | 4.2e-4 | 1.00 |
| kmeans-x | all 16 | 0.246 | 0.028 | 0.002 | 2.3e-4 | 1.03 |

Per-seed medians for kmeans-h at eta = 1e-3: 0.0017, 0.0059, 0.0027, 0.0040, 0.0022.
Scale-free error |dL_meas - dL_pred| / (eta |gbar_j| |gbar_k|) (does not blow up when gbar_j . gbar_k is
near 0), medians: kmeans-h 0.089 / 0.010 / 9.9e-4 / 1.1e-4; random 0.41 / 0.039 / 0.004 / 4.1e-4.

Float32 instead of float64: identical down to eta = 1e-3, but at eta = 1e-4 rounding takes over
(kmeans-h all pairs 0.002 instead of 3.9e-4; kmeans-x j != k 0.009 instead of 1.6e-4).

Why the slope is 1: L_k(theta0 - eta g_j) = L_k(theta0) - eta g_k.g_j + (eta^2/2) g_j^T H_k g_j + O(eta^3),
so the relative error is about (eta/2) |g_j^T H_k g_j| / |g_k.g_j|, proportional to eta (H_k: Hessian of L_k).

At practical step sizes the first-order picture breaks (the base was trained at lr 0.05 with momentum
0.9, an effective step near 0.5):
- At eta = 0.1, a step along a shard's own gradient **increased** that shard's loss in 10/20 kmeans-h and
  14/20 kmeans-x cases, and in 0/20 random cases. Clustered shard gradients are larger (mean |gbar_j|^2:
  2.87 kmeans-h, 2.36 kmeans-x, 0.61 random) and the loss is strongly curved along them.
- At eta = 0.1, the measured cross-shard change had the opposite sign from the prediction in 8/60
  (kmeans-h) and 4/60 (kmeans-x) pairs, 0/60 for random; at eta = 1e-3 in 0/60 for all.
- Extra, additivity of the summed step theta0 - eta sum_j gbar_j: median relative error 1.72 / 0.23 /
  0.021 / 0.002 (kmeans-h; eta = 1e-1 ... 1e-4), random 1.53 / 0.16 / 0.016 / 0.002. Merged updates
  add up linearly only for tiny steps.

Cross-shard gradient alignment (float64; c_norm: mean [95% bootstrap CI] over 5 seeds):

| shards | c_lit per seed (SPEC formula) | c_norm mean [95% CI] | c_norm per seed |
|---|---|---|---|
| random | 2.80, 2.79, 2.83, 2.91, 2.85 | 0.946 [0.934, 0.959] | 0.933, 0.930, 0.943, 0.971, 0.950 |
| **kmeans-h** | 0.12, 0.39, -0.02, 0.42, 0.08 | **0.067 [0.017, 0.117]** | 0.041, 0.130, -0.005, 0.141, 0.028 |
| kmeans-x | -0.01, 0.13, -0.10, -0.02, 0.01 | 0.001 [-0.021, 0.024] | -0.003, 0.042, -0.034, -0.006, 0.003 |
| oracle-g (diagnostic) | identical to kmeans-x (same shards, ARI 1) | 0.001 [-0.021, 0.024] | same |

Paired c_norm(kmeans-h) - c_norm(random): -0.879 [-0.927, -0.831].
So random shards give nearly parallel gradients (each shard step helps every shard), while k-means shards
of the base model's hidden layer give nearly orthogonal ones (a step on one shard barely moves the loss of
the others, to first order).

## Verdicts

The SPEC states the E0 claims but gives no numeric marks. I fixed operational marks in the script's
docstring before the first run (deviation 2).

| hypothesis | verdict | numbers |
|---|---|---|
| E0a: Gram-weighted (RegMean) merge = full ridge solution to float precision for any partition | **WORKS** | worst error 9.3e-15 absolute, 3.7e-15 relative to scale, over 40 cases incl. 400 under-determined shards; mark was <= 1e-9 x scale |
| E0a: plain average does not equal it | **WORKS** | avg error >= 1000 x RegMean error on sorted-x1 in 10/10 (seed, target); avg error 3e-4 to 7e-2 (K = 4), about 1.0 (K = 400) |
| E0a: plain-average gap grows with shard heterogeneity | no pre-set mark; **partly**: it grows with the spread of the shard solutions, not with the partition type | linear target: ordering held in 1/5 seeds (spread 0.003 for all); misspec target: 4/5 seeds, means 5.3e-3 < 2.9e-2 < 4.7e-2 |
| E0b: Hessian merge vs plain average, and one Newton step | descriptive (no SPEC mark) | Hessian merge closer in 14/15; after 1 Newton step rel dist <= 0.101 and val acc within +0.02 [-0.07, +0.11] points of the optimum; plain average + 1 pure Newton step diverges on kmeans-x (5/5) |
| E0c: one step on shard j changes L_k by -eta gbar_k . gbar_j as eta -> 0 | **WORKS** | float64, kmeans-h, all pairs: log-log slope 1.001 (mark 0.7-1.3), median rel err 0.003 at eta = 1e-3 (mark < 0.05) |
| E0c: c near 1 for random shards | **WORKS for c_norm** (literal formula gives about K - 1) | c_norm 0.946 [0.934, 0.959] random vs 0.067 [0.017, 0.117] kmeans-h; c_lit 2.84 mean for random |

## Deviations from the SPEC and the task

1. Seeds 0-4 (5 seeds), as the task asked; the SPEC default is final seeds 0-9. No tuning occurs in E0.
2. The SPEC gives no numeric marks for E0. Marks were written into `e0_theory.py` before the first run:
   E0a WORKS if RegMean error <= 1e-9 x max(1, max|w_full|) everywhere and avg >= 1000 x RegMean on
   sorted-x1 in every seed; E0b descriptive; E0c WORKS if the float64 kmeans-h median relative error has
   slope 0.7-1.3 over eta 1e-1 to 1e-3 and is < 0.05 at 1e-3.
3. **SPEC defect in the alignment c.** As written, c = sum_{j!=k} gbar_j.gbar_k / sum_j |gbar_j|^2 tends to
   K - 1 = 3 for IID shards (K(K-1) cross terms over K diagonal terms), not 1. Measured: 2.84 mean for
   random shards. The intended scale ("near 1 for IID, near 0 for orthogonal", used by H1.4) needs
   c_norm = c / (K - 1). I report both. E1's H1.4 should use c_norm or rescale its thresholds.
4. Additions beyond the task (all clearly labelled in tables): E0a `misspec` target, `size-avg` merge,
   `random-400` partition; E0b `zero` reference and a second Newton step; E0c `random` and `kmeans-x`
   pair checks, float32 duplicate, additivity check, `oracle-g(diag)` alignment row, ARI diagnostics.
5. Modelling choices the task left open: shard ridge and shard logistic objectives use lam/K (needed for
   the SPEC's RegMean formula to be exact); E0a has no intercept; E0b penalises the intercept too and uses
   the sum-form loss (lam = 1e-3 is then very weak); Hessians H_j taken at each shard's own optimum;
   the Newton steps after merging are pure (undamped), as the task asked.
6. **Pitfall in common.py (not a bug for its float32 use):** `loss_fn` casts the target with `y.float()`,
   so a float64 model gets a float32 loss back (checked: dtype torch.float32). E0c uses a local
   `bce` that casts the target to the output dtype; it is identical to `loss_fn` in float32. Anyone doing
   float64 checks with `common.loss_fn` would silently hit a float32 rounding floor.

## Surprises

- **k-means on raw inputs recovers the planted sub-populations exactly** (ARI 1.000 in 5/5 seeds, in both
  E0b and E0c). With sep = 4 in 20 dimensions the cluster means are about 18 units apart against noise of
  norm about 4.5. So in E1/E2, `kmeans-x` on `planted` is effectively the oracle partition; the hidden-layer
  version `kmeans-h` recovers g only partly (ARI 0.42-0.89).
- Clustered shards are not "gentle": a step of 0.1 along a shard's own gradient increased that shard's
  own loss in half (kmeans-h) to 70% (kmeans-x) of cases. Learning rates that are safe on random shards
  may be too large for specialised shards; E1's per-method LR grid matters.
- In well-specified linear regression, even the extreme sorted partition hurts plain averaging no more
  than a random one (errors around 1e-3 either way). Partition heterogeneity only matters when the shard
  optima actually differ.
- Plain averaging followed by a pure Newton step can be catastrophic (val acc 0.44 on kmeans-x shards),
  while the Hessian-weighted merge followed by the same step is essentially at the optimum.

## What this means for the owner's idea 1 (interpretation, not a measured claim)

- "Put the weights back together" can be exact, but only with the right weighting: for quadratic losses,
  weight each shard by its curvature (Gram / Hessian) matrix. Plain averaging is exact only when shards
  agree. This is known prior work in spirit (RegMean-style merging, Fisher-weighted averaging, one-shot
  distributed Newton methods; all from memory, unverified).
- The probe partitions the owner proposes (clusters of hidden activations) produce nearly orthogonal shard
  gradients (c_norm 0.07). To first order, specialists then do not interfere, which argues for a `sum`
  merge rather than `avg`. But the first-order picture holds only for steps around 1e-3 here, far smaller
  than one training run of 500 steps; whether it survives real local training is E1's question.
- Even exact merging only recovers the full-data solution of the SAME model class (E0b: 0.652 val acc for
  every good merge). Merging cannot beat full-data training of the same model; gains would have to come
  from optimisation effects or from routing (more parameters).

## What I would test next

- In E1, log c_norm per (task, partition) and use it, not c_lit, for H1.4.
- A non-linear analogue of RegMean for the MLP: merge layer by layer with each node's input-activation
  Gram matrix (exact for the last linear layer given fixed features). Cheap to add to E1 as a merge.
- Repeat E0c at the end of a 500-step local run (not at theta0) to see where the first-order interference
  picture stops predicting merged accuracy.
- A harder planted variant (smaller sep) where `kmeans-x` does not trivially recover g, so the positive
  control tests the probe rather than the input geometry.
