# SPEC E7: seed + low-rank update, with the low-rank part chosen by gradient information

Pre-registered 2026-12-24, before any E7 run. Continues E6 (`RESULT_E6.md`). The owner asked to keep this
direction: store a trained network as the seed of its random start plus a low-rank update, with the
low-rank part chosen using gradient information.

What the literature check (`LITERATURE_CHECK.md`, 2026-12-24) changes:
- Both halves are already published (Schuessler et al. 2020 for seed + update; GFWSVD and KFAC-SVD for
  truncation in the K-FAC metric). Only the combination was not found. So E7 makes **no novelty claim**.
  It asks the empirical questions the check named:
  1. When does keeping the seed pay? Does the advantage shrink as training moves W further from W_0?
     (ReLoRA's caution: long training gives a high-rank update.)
  2. At equal stored **bytes**, does seed + update beat compressing W itself in the same metric with the
     same allocator (the toy version of KFAC-SVD + LEMS)? Does the output-gradient side add anything to
     the delta beyond input whitening (D^2-MoE)? Do quantised factors, sparse deltas with indices
     counted, or 1-bit deltas (BitDelta) do better?
  3. Can gradient information pick the low-rank part **before or during** training? A network built as
     seed + trainable low-rank factors is then small from the start; E6f found a small dense net beats
     every post-hoc compression.

## 0. Shared rules (as in SPEC.md section 0)
- CPU only, `OMP_NUM_THREADS=1 nice -n 15`, Python `~/.venvs/orin/bin/python`, no downloads, no internet.
- Test bed: `code/common.py` (frozen: do not edit). Tasks `digits10`, `planted`, `global`. MLP 5 x [64]
  hidden layers, ReLU, SGD with momentum 0.9, batch 64. Base recipes for the 5 x 64 nets: the ones E6a
  picked (read from `results/e6_lead_a.jsonl` with `e6c_kfac.picked_recipes()`: digits10 lr 0.03 / 4000
  steps, planted 0.03 / 4000, global 0.1 / 2000).
- Seeds: tuning seeds 100, 101, 102 (val only); final seeds 0-9 (test read once per method and seed).
- Marks for a paired difference d (accuracy points, test, per-seed pairs, 95% percentile bootstrap CI over
  seeds, `common.paired_ci`): **WORKS** if mean >= +0.5 and CI lower > 0; **FAILS** if CI upper < +0.5;
  **UNCLEAR** otherwise.
- K-FAC moments as in E6c (`e6c_kfac.train_record`): S_h = mean h h^T over layer inputs, S_g = mean
  delta delta^T over per-example output gradients, recorded over the last 30% of training steps; damping
  0.01 x mean diagonal (`e6c_kfac.sqrt_pair`). A = S_h^1/2, B = S_g^1/2.
- Truncation in the metric: X_r = B^-1 [B X A]_r A^-1 for X = W (`kfac-W`) or X = Delta W = W_T - W_0
  (`seed+kfac-dW`, then W' = W_0 + X_r). One-sided: `act` uses B = I, `grad` uses A = I, `svd` both I.
- **Greedy allocation** (E6d's rule): one global list of singular components (sigma_k of the whitened
  matrix, per layer); take components in order of sigma_k^2 / cost_k until the budget is spent, where
  cost_k is the bytes of one more component in that layer. Every layer keeps at least rank 1 if the
  budget allows. Leftover budget too small for any component is left unused and recorded.
- Records: append-only JSONL through `common.Recorder` (code identity in each row). Logs in `logs/`.
  Every script follows the repository entry-point template. All rows written, none dropped; failures
  recorded with an `error` field.

## E7a. When does keeping the seed pay? (regime sweep)
Question: does the advantage of seed + update over compressing W shrink as training moves W further
from W_0?

- Nets: 5 hidden layers, width w, recipe lr and steps from E6a unless swept. One factor varied at a time
  around the recipe:
  - steps x {0.25, 1, 4, 8} of the recipe steps;
  - lr in {0.01, 0.03, 0.1, 0.3} at the recipe steps (a diverged run is recorded as such);
  - SGD weight decay (coupled L2) in {0, 1e-3, 1e-2, 3e-2};
  - width w in {32, 64, 128, 256}.
- Final seeds 0-9 for every configuration (no tuning: the training setting is the variable).
- Per net: per-layer |Delta W|_F / |W_0|_F, the pooled energy ratio R = sum_l |Delta W_l|^2 / sum_l |W_0,l|^2,
  90%-energy rank and stable rank of W and Delta W, full test accuracy.
- Compression arms at equal stored values (as E6, fp32 values, biases full): `kfac-W` and `seed+kfac-dW`,
  each with uniform rank fraction rho and with greedy allocation; plus `svd-W` and `seed+svd-dW` uniform.
  rho in {0.05, 0.1, 0.2}.
- Adv = acc(`seed+kfac-dW` greedy) - acc(`kfac-W` greedy) at rho = 0.1.
- **HA1 (primary)**: across configurations (pooled over the four sweeps, one point per configuration =
  mean over seeds), Spearman(Adv, R) <= -0.5 in at least 2 of 3 tasks: **supported**; > 0 in 2 of 3:
  **contradicted**; otherwise **unclear**.
- **HA2**: at steps x 8, Adv per task gets the usual marks (WORKS / FAILS / UNCLEAR).
- **HA3**: at weight decay 3e-2, Adv per task: prediction FAILS (decay erases W_0, so the seed gives
  nothing). Marks as usual.
- Exploratory: the rho at which the two arms cross, per configuration; the relation between Adv and the
  90%-energy rank of Delta W.

## E7b. Equal bytes: the full baseline panel, quantisation, sparse and 1-bit deltas, recovery tuning
Question: at equal stored bytes, what is the best way to store a trained net, and does a short
recovery fine-tune let a post-hoc method catch a net trained small?

- Base nets: 5 x 64 with E6a's recipes, final seeds 0-9 (and tuning seeds 100-102 where a choice is made).
- **Byte accounting** (everything counted, biases excepted):
  - fp32 value 4 bytes; seed 8 bytes per net.
  - Low-rank component in an m x n layer: (m + n) values. fp32: 4(m + n) bytes. int8: (m + n) bytes +
    8 bytes of scales (one fp32 scale per factor vector, symmetric per-vector quantisation). int4:
    (m + n)/2 bytes + 8 bytes.
  - Sparse delta with k kept entries in an m x n layer: 4k bytes of values + index bytes =
    min(ceil(mn / 8) (bitmap), ceil(k ceil(log2(mn)) / 8) (coordinate list)).
  - Sign delta (1 bit per entry) in an m x n layer: ceil(mn / 8) + 4 bytes (one fp32 scale).
  - Biases are stored in full in every arm and not counted (equal across post-hoc arms); the bias bytes
    of every arm are reported, since the small dense nets have fewer biases.
  - Budget = beta x (4 x sum_l m_l n_l) bytes, beta in {1/32, 0.05, 0.1, 0.2}. Every arm must fit;
    leftover is recorded.
- **Calibration data**: the first 1024 training examples (training data, never val or test). Used only by
  the loss-greedy allocator and by scale fits.
- **Arms** (post-hoc, no training unless stated):
  1. `kfac-W`: truncate W in the K-FAC metric, greedy. (Toy KFAC-SVD.)
  2. `kfac-W-lg`: same truncation, **loss-greedy** allocation: starting from rank 1 per layer, repeatedly
     add the next component to the layer whose addition lowers the calibration loss most per byte
     (all layers tried each step; stop when no component fits). (Toy version of an error-model allocator
     such as LEMS; it measures the loss instead of trusting sigma^2.)
  3. `seed+svd-dW`: plain SVD of Delta W, greedy by sigma^2 per byte. (Toy ERE.)
  4. `seed+act-dW`: input-side whitening only (B = I), greedy. (Toy D^2-MoE.)
  5. `seed+grad-dW`: output-gradient side only (A = I), greedy.
  6. `seed+kfac-dW`: both sides, greedy. (E6d's `kfac-greedy`.)
  7. `seed+kfac-dW-lg`: both sides, loss-greedy.
  8. `seed+kfac-dW-q8` and 9. `seed+kfac-dW-q4`: as arm 6, factors stored as int8 / int4 (factors
     U_r Sigma_r^1/2 and Sigma_r^1/2 V_r^T of the whitened matrix mapped back, quantised per vector),
     greedy with the int8 / int4 byte cost.
  10. `seed+sign-dW`: W_0 + s_l sign(Delta W_l), s_l = mean |Delta W_l| (least-squares scale). Natural
      size about beta = 1/32. (Toy BitDelta, without its distillation of scales.)
  11. `seed+sign+kfac-dW`: arm 10 plus arm 6 applied to the residual Delta W - s sign(Delta W) with the
      rest of the budget (beta >= 0.05).
  12. `seed+sparse-dW`: keep the k largest |Delta W| entries under one global threshold, indices counted.
  13. `seed+obs-dW`: keep entries by the diagonal K-FAC saliency (Delta W_ij)^2 (S_g)_ii (S_h)_jj, one
      global threshold, indices counted.
  14. `small-dense`: 5 hidden layers of the largest equal width that fits the budget in fp32, trained from
      scratch. `small-dense-q8`: the largest equal width that fits with int8 weights (per-row scales,
      4 bytes per row), trained in fp32 then quantised. Recipes picked on val with tuning seeds from
      lr {0.01, 0.03, 0.1} x steps {2000, 4000, 8000}.
  15. `lora-scratch`: frozen seeded W_0 + trainable fp32 U V of uniform rank fitting the budget, U = 0,
      V He-uniform. Grid lr {0.003, 0.01, 0.03, 0.1} x steps {4000, 8000} (E6f's grid was at its corner).
  16. **Recovery tuning** `+ft`: for the post-hoc arm picked on val (tuning seeds, among arms 1, 2, 6, 7,
      8, 9, at each beta), fine-tune only its stored factors and the biases for R in {250, 1000} steps
      (W_0 frozen; int8 factors are tuned in fp32 and re-quantised at the end), lr picked on val from
      {0.001, 0.003, 0.01}. Its fair rival is `small-dense` trained for (its picked steps + R) steps.
- **Primary beta = 0.05** (5% of the dense weight bytes), final seeds:
  - **HB1**: `seed+kfac-dW` - `kfac-W` (same greedy allocator). Base + update vs compressing W.
  - **HB2**: `seed+kfac-dW` - `seed+act-dW`. Does the output-gradient side add on deltas?
  - **HB3**: `seed+kfac-dW` - `seed+svd-dW`. Does any metric beat the delta's own spectrum?
  - **HB4**: `seed+kfac-dW-lg` - `seed+kfac-dW`. Does a measured-loss allocator beat sigma^2?
  - **HB5**: `seed+kfac-dW-q8` - `seed+kfac-dW`. More rank at lower precision?
  - **HB6**: picked post-hoc arm `+ft` (R = 1000) - `small-dense` (steps + 1000). Prediction: FAILS on
    planted and global, UNCLEAR on digits10.
  - Secondary: every arm at every beta in one table; `seed+sparse-dW` and `seed+obs-dW` vs arm 6 with
    indices counted; `seed+sign-dW` vs arm 6 at beta = 1/32; `small-dense-q8` vs `small-dense`;
    `lora-scratch` vs `small-dense`; HB1-HB5 at beta 0.1.

## E7c. Choose the low-rank part with gradients before training (small from the start)
Question: a network stored as seed + low-rank factors can be trained directly (frozen W_0 + U V). Can
gradient information at the start pick where the rank goes and which directions U V start in, enough to
beat (a) the same model with standard LoRA choices and (b) a small dense net with the same bytes?

- Budget: fp32 bytes of the weights equal to E7b's `small-dense` at beta in {0.05, 0.1} (0.1 = E6f).
- Model: W_l = W_0,l (seeded, frozen) + U_l V_l, rank r_l; biases trainable.
- Gradient statistics at the start: at W_0, over the first 50 minibatches of the training stream (no
  update applied): mean gradient G_l of the loss with respect to W_l, and K-FAC moments S_h, S_g of the
  same batches (damping as above).
- **Arms**:
  1. `lora-u`: uniform rank fraction to fit the budget; U = 0, V He-uniform (standard LoRA start).
  2. `lora-u-beta`: as 1, plus a trainable scalar per layer multiplying W_0 (LottaLoRA's beta), init 1.
  3. `lora-galloc`: ranks from the greedy rule (sigma^2 per byte) on the whitened start gradients
     B G_l A over all layers; U = 0, V He-uniform.
  4. `lora-ginit`: uniform ranks; V = the top r right singular vectors of B G_l A, mapped back by
     A^-1 (rows of V = q_k^T A^-1), each row rescaled to norm sqrt(2), the expected row norm of arm 1's
     He-uniform V (bound sqrt(6/n): row norm^2 = n x 2/n), so only the directions differ; U = 0.
  5. `lora-gboth`: ranks as arm 3 and directions as arm 4.
  6. `warm-proj`: train all weights for 10% of the steps, take Delta W of that warm-up truncated in the
     K-FAC metric of the warm-up's own moments with greedy allocation to the budget, reset W to
     W_0 + that truncation (stored: seed + factors), then train only the factors and biases for the
     remaining 90% of the steps. (Uses more compute in the warm-up than the others; reported.)
  7. `small-dense` (E7b's arm 14, same bytes) and, for reference, the post-hoc `seed+kfac-dW` at the
     same bytes (not the same compute).
- Each trained arm: lr {0.003, 0.01, 0.03, 0.1} x steps {4000, 8000}, picked on val with tuning seeds.
- **HC1 (primary, beta = 0.1)**: `lora-gboth` - `lora-u` per task.
- **HC2**: the best gradient-chosen arm (picked on val among arms 3-6) - `small-dense`. Prediction:
  FAILS on planted and global (E6f), UNCLEAR on digits10.
- **HC3**: `warm-proj` - `lora-u`.
- Secondary: everything at beta = 0.05; `lora-u-beta` - `lora-u`; arms 3 and 4 separately.

## What would change the plan
- If HA1 is supported and the advantage is gone at long training or with weight decay, the seed +
  update form is a short-training / fine-tuning tool only; say so plainly.
- If HB1 FAILS (compressing W in the metric is as good as seed + update at equal bytes), the E6a gain was
  only against a weak baseline.
- If HC2 WORKS anywhere, that setting is the one worth a GPU plan (owner's approval needed).
