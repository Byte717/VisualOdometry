# SPEC E8: the seed's share of the trained weights, and precision chosen by the K-FAC model

Pre-registered 2026-12-24, before any E8 run. Continues E7 (`RESULT_E7a.md`, `RESULT_E7b.md`,
`RESULT_E7c.md`, `REPORT.md` section 11). The owner's direction: store a trained network as its random
seed plus a low-rank update, with the low-rank part chosen using gradient information.

Both ideas below came from reasoning about E7's results, without new reading. No literature was searched
for E8. **No novelty claim is made.** If an E8 result looks useful, a narrow prior-work check can be run
afterwards in a separate chat, as the owner asked.

## Why E8

E7a's strongest negative result: with weight decay the seed stops paying (digits10 at decay 3e-2:
seed+kfac-dW 0.527 against kfac-W 0.952, Adv -42.5). E7a read this as "decay erases W_0". The recurrence
below says more: decay does not erase W_0 at an unknown rate, it scales it by a number that depends only on
the recipe. The E7 arms subtracted the full W_0, so under decay they had to compress a full-rank random
matrix that the network no longer contains.

E7b's largest effect was precision: int8 factors beat fp32 factors by 22-48 points at equal bytes. E7b
fixed one precision for all layers. The K-FAC quadratic model that already chooses the ranks can also
choose the precision of each layer.

## 0. Shared rules (as SPEC_E7.md section 0)

- CPU only, `OMP_NUM_THREADS=1 nice -n 15`, Python `~/.venvs/orin/bin/python`, no downloads, no internet.
- Test bed `code/common.py` (frozen). Tasks `digits10`, `planted`, `global`. MLP 5 x [64] hidden layers,
  ReLU, batch 64, recipes from `e6c_kfac.picked_recipes()` (digits10 lr 0.03 / 4000 steps, planted
  0.03 / 4000, global 0.1 / 2000).
- Seeds: tuning seeds 100-102 (val only); final seeds 0-9 (test read once per method and seed).
- Marks for a paired difference d (accuracy points, test, per-seed pairs, `common.paired_ci`):
  **WORKS** mean >= +0.5 and CI lower > 0; **FAILS** CI upper < +0.5; **UNCLEAR** otherwise;
  **HURTS** mean <= -0.5 and CI upper < 0.
- K-FAC moments, damping, whitened truncation, greedy allocation, byte accounting and factor balancing
  exactly as E7 (`e6c_kfac`, `e7b_lib`). Records append-only through `common.Recorder`.

## E8a. The seed's share under weight decay (SGD) and under AdamW

### Theory (exact, no approximation)
PyTorch SGD with momentum mu and coupled L2 decay lambda, constant lr eta, data gradient g_t:
  d_t = g_t + lambda W_t;  m_t = mu m_{t-1} + d_t (m_{-1} = 0);  W_{t+1} = W_t - eta m_t.
Write W_t = a_t W_0 + R_t and m_t = b_t W_0 + Q_t with a_0 = 1. Because the update is linear in (W, m)
and g_t enters additively, the coefficient of W_0 follows a scalar recurrence that does not depend on the
data:
  b_t = mu b_{t-1} + lambda a_t   (b_{-1} = 0),     a_{t+1} = a_t - eta b_t.
All of the data's effect is in R_T = W_T - a_T W_0, a weighted sum of data gradients. For long runs
a_T ~ (1 - eta lambda / (1 - mu))^T.

Worked example (digits10 recipe, eta 0.03, mu 0.9, T 4000): lambda 1e-3 gives a_T = 0.301;
lambda 1e-2 gives 4.4e-6; lambda 3e-2 gives 6.0e-18. Global (eta 0.1, T 2000): lambda 1e-3 gives 0.134.
So at E7a's decays 1e-2 and 3e-2 the network contains essentially no W_0, and seed+kfac-dW compressed
R_T - W_0 (a full-rank random part) instead of R_T.

AdamW (decoupled decay): W_{t+1} = (1 - eta lambda) W_t - eta u_t, with u_t the Adam step. The same
argument gives a_T = (1 - eta lambda)^T exactly, though u_t is not linear in g_t.

The theory predicts nothing about whether R_T is low rank; that is what the experiment measures.

### Arms (post-hoc, at equal stored values as E7a: fp32 factors, biases full, greedy allocation)
- `kfac-W`: truncate W in the K-FAC metric (as E7a).
- `seed`: W_0 + truncation of Delta W = W - W_0 (E7a's `seed+kfac-dW`).
- `seedA`: a_T W_0 + truncation of R = W - a_T W_0, with a_T from the recurrence (computed from the
  recipe, nothing stored; biases excluded as everywhere).
- `seedC`: c_l W_0,l + truncation of W_l - c_l W_0,l per layer, with c_l the projection of W_l on W_0,l in
  the K-FAC metric: c_l = <B W_l A, B W_0,l A> / |B W_0,l A|^2 (one fp32 number per layer; not counted in
  the values protocol, counted as 4 bytes in the bytes protocol).
- Primary rho = 0.1 (E7a's values protocol); secondary rho in {0.05, 0.2}; secondary bytes protocol:
  each arm with int8 factors at beta = 0.05 (E7b's accounting, greedy with int8 costs).

### Nets
- SGD (momentum 0.9, coupled L2 on all parameters, E7a's training function): per task, decay values =
  E7a's {0, 1e-3, 1e-2, 3e-2} plus the decays that give a_T = 0.9, 0.7, 0.5, 0.1 and 0.03 at that task's
  recipe (found by bisection on the recurrence, rounded to 3 significant digits, recorded with the exact
  a_T). Final seeds 0-9 and tuning seeds 100-102 at every decay.
- AdamW (torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8, same init, stream, steps and moment recording):
  lr picked per task at lambda = 0 on val (tuning seeds) from {3e-4, 1e-3, 3e-3} at the recipe steps.
  Then lambda set per task so that a_T = (1 - eta lambda)^T is 1, 0.7, 0.3 and 0.03. Final and tuning seeds.
- Per net and layer, record: a_T, c_l, |R_l| / |W_l|, the 90%-energy rank (relative to min(m, n)) of
  Delta W, R and W, in the plain and in the K-FAC-whitened metric.

### Built-in checks (must pass before any table)
1. Pure-decay run: train with every data gradient set to zero for the recipe steps; each W_T must equal
   a_T W_0 to relative error < 1e-5 (SGD and AdamW, at two decays each).
2. E7a reproduction: at decays {0, 1e-3, 1e-2, 3e-2}, the net test accuracies and the `kfac-W` and `seed`
   greedy rho = 0.1 accuracies equal E7a's rows exactly for every final seed.
3. At decay 0 (a_T = 1), `seedA` equals `seed` exactly.

### Hypotheses (rho = 0.1 greedy, final seeds, SGD unless stated)
- **HE1 (primary)**: Adv_A = acc(`seedA`) - acc(`kfac-W`). Predictions: (a) Adv_A is not HURTS in any
  (task, decay) cell; (b) on digits10, Adv_A WORKS in every cell with a_T >= 0.3. Per task: **supported**
  if (a) holds in all of its cells (and (b) for digits10), else **not supported**, listing the cells.
- **HE2**: `seedA` - `seed`. Prediction: WORKS in every cell with a_T <= 0.7, on every task.
- **HE3**: c_l against a_T. Prediction: the median over nets and hidden layers of |c_l - a_T| is <= 0.1 at
  every decay (the learned part is nearly orthogonal to W_0 in the metric). `seedC` - `seedA`: no
  prediction; marks reported.
- **HE4 (practical)**: per task, pick (decay, arm in {kfac-W, seed, seedA}) on val with tuning seeds;
  compare the pick on final-seed test with E7's default (decay 0, `seed`). Prediction: WORKS on digits10
  (decay raised its dense accuracy, 0.963 -> 0.979 at 1e-3), UNCLEAR on planted and global.
- **HE5 (AdamW)**: at lambda = 0, Adv_SGD - Adv_Adam paired by seed, with Adv = acc(`seed`) - acc(`kfac-W`).
  Prediction: WORKS on digits10 (Adam's per-coordinate step makes Delta W less low-rank, so the seed pays
  less); no prediction on planted and global. Also report the 90%-energy rank of Delta W under both.
- Secondary: HE1-HE2 under AdamW's decay grid; all arms at rho 0.05 and 0.2; the int8 bytes protocol;
  plots of Adv and Adv_A against a_T per task (data in CSV).

## E8b. Precision chosen per layer by the K-FAC model

### Setting
- Base nets: 5 x 64, recipes, no decay, `e6c_kfac.train_record` (as E7b), final seeds 0-9 and tuning seeds
  100-102. All arms are seed + K-FAC truncation of Delta W with balanced factors (E7b).
- Precisions b in {2, 3, 4, 8} bits, symmetric per-vector quantisation with qmax = 2^(b-1) - 1 (b = 2 gives
  the three levels -1, 0, +1 times the scale). Bytes of one component in an m x n layer:
  ceil(m b / 8) + ceil(n b / 8) + 8 (two fp32 scales). This equals E7b's int4 and int8 costs.
- Budgets beta in {1/32, 0.05, 0.1} of the dense fp32 weight bytes (E7b's accounting: seed 8 bytes,
  biases stored in full and reported, not counted). Primary beta = 0.05.

### Arms
1. `qb`, b in {2, 3, 4, 8}: one precision for all layers, E7b's greedy by sigma^2 / cost.
2. `qb-refit`: the ranks of `qb`; quantise U per column, then refit V to the quantised U in the K-FAC
   metric, V = (U_q^T G U_q + eps I)^-1 U_q^T G Delta W with G = B^T B (A drops out), eps = 1e-8 x
   tr(U_q^T G U_q) / r; then quantise V per row.
3. `best-fixed` and `best-fixed-refit`: b picked per (task, beta) on val with tuning seeds among the four
   `qb` (or the four `qb-refit`) arms.
4. `qmix`: choose (r_l, b_l) for every layer to minimise the K-FAC predicted loss increase
   sum_l E_l(r_l, b_l), E_l(r, b) = |B_l (Delta W_l - What_l(r, b)) A_l|_F^2 measured after quantisation,
   subject to total bytes <= budget. r_l from 0 to min(m, n) (E_l(0, b) = |B Delta W A|^2), b in the four
   precisions. Solve exactly by dynamic programming over layers with the budget in 1-byte units.
5. `qmix-refit`: the same, with E_l measured after the refit of arm 2.

### Built-in checks
1. Dense test accuracies equal E7b's / E6c's rows for every seed.
2. `q8` and `q4` at beta = 0.05 equal E7b's `seed+kfac-dW-q8` and `-q4` rows exactly (same ranks, same
   accuracy).
3. Byte functions unit-tested on hand-computed cases; every row asserts bytes <= budget.
4. With quantisation turned off, `qmix`'s DP reproduces greedy's total sigma^2 tail or better.

### Hypotheses (final seeds)
- **HE6 (primary)**: `qmix-refit` - `best-fixed-refit` at beta = 0.05. Prediction: UNCLEAR on all three
  tasks (per-layer precision adds under 1 point once the best single precision is known).
- **HE7**: `q3-refit` - `q3` and `q2-refit` - `q2` at beta = 0.05. Prediction: WORKS on all three tasks
  (at 2-3 bits the quantisation error dominates and the refit removes about half of it).
- **HE8**: the best E8b arm (picked on val with tuning seeds among all E8b arms, per task and beta) minus
  E7b's `small-dense` (its recorded final-seed test rows, its picked recipe) at beta = 0.05 and 1/32.
  Prediction: WORKS on digits10, UNCLEAR on planted, FAILS on global. Also report it against E7b's
  `small-dense-q8`, and on planted against the longer small-dense rival from `verify/E7b_r2/`
  (secondary, clearly labelled).
- Secondary: every arm at every beta; the chosen (r_l, b_l) per layer; an all-bytes accounting (biases
  counted in fp32 in every arm and in small-dense) for HE8; the headroom table acc(dense 5 x 64) -
  acc(small-dense) per task and beta, which bounds what any compressed net can gain over small-dense.

## What would change the plan
- If built-in check E8a.1 fails, the recurrence or the optimiser call is wrong: stop E8a and report.
- If HE1 is supported, the next step is real models. An AdamW-trained network keeps a known fraction
  a_T = prod_t (1 - eta_t lambda) of its initialisation. It depends on the run: sum_t eta_t lambda = 1.5
  gives a_T = 0.22, while 15 gives 3e-7. That needs a GPU and the owner's approval.
