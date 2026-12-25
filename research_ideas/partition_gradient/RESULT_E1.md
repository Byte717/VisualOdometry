# RESULT E1: probe a weak model, split the data, train K nodes in parallel, merge

Pre-registration: `SPEC.md` section E1 (hypotheses H1.1 to H1.4). Everything below is a small CPU toy.
Numbers are accuracies in percent. "Points" means percentage points.

## 1. Question

The owner's idea 1: take a weak model (about 80% on a balanced binary task). Probe it with something
small (k-means, a decision tree, an RBF-SVM, a kernel). Use the probe to cut the training data (and
possibly the weights) into K unique chunks. Train one copy of the model per chunk on K nodes in
parallel. Put the weights back together. Is the merged model better than ordinary data-parallel
training with the same number of training examples?

## 2. Short answer

| hypothesis | planted under | planted cap | global under | global cap | digits2 under | digits2 cap |
|---|---|---|---|---|---|---|
| H1.1 best one-model merge beats dp | FAILS | FAILS | FAILS | FAILS | FAILS | WORKS (*) |
| H1.2 best probe partition beats random | FAILS | FAILS | FAILS | FAILS | FAILS | FAILS |
| H1.3 route beats dp (K x params) | UNCLEAR | WORKS | FAILS | FAILS | FAILS | WORKS |
| H1.3 softmix beats dp (K x params) | UNCLEAR | WORKS | FAILS | FAILS | FAILS | WORKS |
| H1.4 alignment c predicts the merge | not supported (no SPEC mark; see 6.4) | | | | | |

(*) The arm that wins in digits2/cap uses a RANDOM partition (`random|lam|R1`), not a probe. Its
probe-only counterpart does not pass the mark. In that cell dp itself makes the base model worse.

Plain reading (interpretation, not a measured fact):
- Merging specialists into one model of the same size did not beat data-parallel training. When the
  probe found real structure, merging got WORSE, not better (section 6.2).
- The probes do find the structure. k-means on inputs recovers the 4 hidden sub-populations of the
  planted task exactly (NMI 1.00). The useful way to use them is to keep the specialists apart and
  route inputs (a mixture of experts). That costs K = 4 times the parameters.
- An exploratory check (E1y) shows that one plain model with the same 4x parameters beats routing
  by 3 to 13 points. So routing needs the extra parameters to beat dp, and a single dense model uses
  those parameters far better than 4 routed specialists do.
- All verdicts are unchanged when the learning-rate grid is extended downwards (E1x, exploratory).

## 3. Definitions

- K = 4 nodes. T = 500 local SGD steps per node, batch 64, momentum 0.9. Each arm sees K*T*64 = 128,000
  training examples (dp: 500 steps at batch 256; serial: 2000 steps at batch 64).
- theta0: base-model weights. theta_j: node j's weights after its local steps. Delta_j = theta_j -
  theta_start, where theta_start is the weights at the start of the round.
- R: number of rounds. R = 1: train T steps, merge once. R = 5: merge every 100 steps, restart all
  nodes from the merge, reset momentum.
- Merges. `lam`: theta = theta_start + lambda * sum_j Delta_j. `avg` is lambda = 1/K, `sum` is
  lambda = 1, `lam` picks lambda in {0.25, 0.5, 0.75, 1, 1.5} on val (one scalar per run). `fisher`:
  theta = sum_j F_j theta_j / sum_j F_j (elementwise; F_j = diagonal Fisher of node j on its own shard).
  `disjoint`: node j may only change its own block of layer-1 neurons (rows of layer 1, their biases,
  the matching columns of layer 2); merge = take each node's block. `route`: keep all K nodes; a
  depth-6 decision tree on x picks one node per input. `softmix`: per-input weights
  theta(x) = theta0 + sum_j a_j(x) Delta_j with a(x) = the router's class probabilities (true weight
  mixing, evaluated layer by layer; checked in `code/e1_test.py`). route and softmix use K x parameters.
- Baselines: `dp` (data-parallel, communicates every step: 500 rounds), `serial` (one node, 0 rounds),
  `localsgd` (= `random|avg|R5`).
- Arm names: `partition|merge|R1` or `R5`.
- c (SPEC H1.4): c = sum_{j != k} gbar_j . gbar_k / sum_j |gbar_j|^2, gbar_j = mean loss gradient of
  shard j at the base model. As written, c = K-1 = 3 when all shards have the same mean gradient and
  0 when they are orthogonal. I also report c_norm = c/(K-1) (1 = identical, 0 = orthogonal).
- NMI with g: normalised mutual information between a partition and the true sub-population g
  (planted) or the digit identity (digits2). Diagnostic only; g was never used for training or routing.
- Verdict marks (SPEC section 0): paired per-seed test differences, mean and 95% bootstrap CI over
  seeds. WORKS: mean >= +0.5 points and CI lower > 0. FAILS: CI upper < +0.5. Otherwise UNCLEAR.

Partitions (built from the base model and train data only):
`random`; `kmeans-x` (k-means on x); `kmeans-h` (k-means on the last hidden layer); `tree-err`
(decision tree, at most 4 leaves, min leaf 5%, last hidden layer -> base correct?); `svm-diff`
(RBF-SVM on x -> base correct?, 2000-example subsample; 4 quantile bins of its decision value);
`weightclust` (spectral clustering, RBF kernel, of layer-1 neurons' [incoming weights, bias]; each
example goes to the neuron group with the highest mean normalised activation); `coclust` (spectral
co-clustering of the example x layer-1-neuron activation matrix); `ntk` (spectral clustering of the
cosine similarity of per-example LOSS gradients, affinity max(cos, 0), 2000-example subsample, the rest
to the nearest cluster-mean gradient). Exploratory extra, not in the SPEC and excluded from every H1
pick: `ntk-f` (the same with per-example gradients of the LOGIT, which needs no label).

## 4. What was run

Tasks: `planted` (4 hidden sub-populations, each with its own linear rule), `global` (one curved rule),
`digits2` (sklearn digits, 0-4 vs 5-9). Regimes: `under` (MLP [32,32]; [16] on digits2; base = first
checkpoint with val >= 0.80, lr 0.05) and `cap` (width from {2,3,4,6,8} whose converged val accuracy on
the tuning seeds is closest to 0.82; 4000 steps, lr 0.05). Chosen cap widths (mean val, tuning seeds):
planted 6 ([6,6], 84.2), global 4 ([4,4], 81.5), digits2 2 ([2], 91.2: no width reached 82).

Tuning: every arm x LR in {0.01, 0.03, 0.1, 0.3} on tuning seeds 100-102, val only. The LR of each
(task, regime, arm) is the best val mean (ties: lower val loss). Then: H1.1 pick = best one-model
arm (all partitions x {avg, sum, lam, fisher, disjoint} x R), H1.2 pick = best probe arm (not random;
merges avg/sum/lam/fisher) and its random twin, H1.3 picks = best route and best softmix partition. All
picks on tuning-seed val. Final: seeds 0-9, every arm at its chosen LR, val and test read once per
(arm, seed). The full grid was fast enough; no tuning shortcut was used.

Base models, partitions and all arms of one seed share the same data split and the same base model
(paired comparisons).

### Exact commands (from `code/`; every Python run was prefixed with `OMP_NUM_THREADS=1 nice -n 15`)

```
/Users/<owner>/.venvs/orin/bin/python e1_test.py   # 11 correctness checks, all PASS (logs/e1_test.log, rerun on the final code)
/Users/<owner>/.venvs/orin/bin/python e1_run.py capwidth              # results/e1_capwidth.jsonl
/Users/<owner>/.venvs/orin/bin/python -W ignore e1_run.py tune <task> <regime>    # x6, 2 at a time
/Users/<owner>/.venvs/orin/bin/python -W ignore e1_run.py select
/Users/<owner>/.venvs/orin/bin/python -W ignore e1_run.py final <task> <regime>   # x6, 2 at a time
/Users/<owner>/.venvs/orin/bin/python -W ignore e1_analyze.py e1 [compact]
# exploratory
/Users/<owner>/.venvs/orin/bin/python -W ignore e1x_run.py tune|final <task> <regime>; e1x_run.py select
/Users/<owner>/.venvs/orin/bin/python -W ignore e1_analyze.py e1x [compact]
/Users/<owner>/.venvs/orin/bin/python -W ignore e1y_wide.py
```
Every run's exit status was checked: all 0 (`logs/e1_*.log`, `logs/e1x_*.log`, `logs/e1y_wide.log`).

### Code identity (Recorder `code` field)

| results | scripts hashed | code |
|---|---|---|
| e1_capwidth | e1_run.py, e1_lib.py, common.py (earlier revision; `make_base` unchanged since) | fb53a8c9c9dfc2c2 |
| e1_parts, e1_tune, e1_select, e1_final | e1_run.py, e1_lib.py, common.py (current) | 4f016b1df4c8665a |
| e1x_parts, e1x_tune, e1x_select, e1x_final | + e1x_run.py | 8e52e2051edfaa40 |
| e1y_wide | + e1y_wide.py | d8b84dbce0af61b0 |

Scripts: `code/e1_lib.py` (vectorised engine: all K x groups copies of the MLP are trained at once with
batched matmuls; partitions; merges; routing), `code/e1_run.py`, `code/e1_analyze.py`,
`code/e1_test.py`, `code/e1x_run.py`, `code/e1y_wide.py`. `common.py` and `SPEC.md` were not edited.

### Runtime

All E1 work ran between 22:51 and 23:24 (about 33 min wall-clock, at most 2 processes, machine load
11-46). Sum of per-seed process time: tuning 5.5 min (18 seed-runs, about 1,070 model copies each),
final 11.3 min (60 seed-runs), E1x 16.4 min, E1y about 2 min.

## 5. Base models (final seeds 0-9)

| cell | base val | base test | note |
|---|---|---|---|
| planted / under | 81.77 | 81.33 | 100-150 steps |
| planted / cap | 84.77 | 84.86 | bimodal: seed 2 stuck at 57.8 val, others 80-92 |
| global / under | 81.99 | 81.69 | 150-175 steps |
| global / cap | 79.76 | 79.43 | seed 4 at 71.4 val |
| digits2 / under | 89.83 | 90.14 | first check (25 steps) already 86-92 val |
| digits2 / cap | 91.59 | 90.64 | width 2; not near 82 |

## 6. Results (pre-registered E1; final seeds 0-9, test, paired by seed)

### 6.1 Hypothesis tests

diff = arm test - reference test, in points; [95% bootstrap CI over the 10 seeds]; W/L = seeds won/lost.
Tuning val = mean val accuracy of the arm on tuning seeds 100-102 at its chosen LR (what the pick used).

| cell | test | arm (lr) | reference | tune val arm / dp | arm test | ref test | diff [95% CI] | W/L | verdict |
|---|---|---|---|---|---|---|---|---|---|
| planted / under | H1.1 | random\|avg\|R1 (0.01) | dp (0.01) | 89.50 / 89.70 | 88.90 | 89.29 | -0.39 [-0.69, -0.09] | 3/7 | FAILS |
| planted / under | H1.2 | weightclust\|avg\|R5 (0.01) | random\|avg\|R5 | 89.03 / - | 88.31 | 89.45 | -1.14 [-1.82, -0.57] | 1/9 | FAILS |
| planted / under | H1.3 route | kmeans-x\|route\|R1 (0.03) | dp | 90.54 / 89.70 | 89.75 | 89.29 | +0.46 [-0.07, +1.23] | 6/4 | UNCLEAR |
| planted / under | H1.3 softmix | kmeans-x\|softmix\|R1 (0.03) | dp | 90.54 / 89.70 | 89.75 | 89.29 | +0.46 [-0.07, +1.23] | 6/4 | UNCLEAR |
| planted / cap | H1.1 | svm-diff\|avg\|R1 (0.01) | dp (0.03) | 86.90 / 86.92 | 86.25 | 86.17 | +0.08 [-0.26, +0.40] | 7/3 | FAILS |
| planted / cap | H1.2 | svm-diff\|avg\|R1 | random\|avg\|R1 | - | 86.25 | 86.24 | +0.01 [-0.11, +0.12] | 5/5 | FAILS |
| planted / cap | H1.3 route | kmeans-x\|route\|R1 (0.01) | dp | 87.77 / 86.92 | 87.60 | 86.17 | +1.42 [+0.60, +2.33] | 8/2 | WORKS |
| planted / cap | H1.3 softmix | kmeans-x\|softmix\|R1 (0.01) | dp | 87.77 / 86.92 | 87.60 | 86.17 | +1.42 [+0.60, +2.33] | 8/2 | WORKS |
| global / under | H1.1 | random\|avg\|R5 (0.03) | dp (0.03) | 89.94 / 90.20 | 89.99 | 90.09 | -0.10 [-0.34, +0.15] | 4/6 | FAILS |
| global / under | H1.2 | svm-diff\|avg\|R5 (0.1) | random\|avg\|R5 | - | 89.78 | 89.99 | -0.21 [-0.38, -0.03] | 3/7 | FAILS |
| global / under | H1.3 route | tree-err\|route\|R1 (0.03) | dp | 88.90 / 90.20 | 87.72 | 90.09 | -2.37 [-2.97, -1.75] | 0/10 | FAILS |
| global / under | H1.3 softmix | tree-err\|softmix\|R1 (0.1) | dp | 89.18 / 90.20 | 87.72 | 90.09 | -2.37 [-2.90, -1.87] | 0/10 | FAILS |
| global / cap | H1.1 | random\|fisher\|R1 (0.01) | dp (0.03) | 82.08 / 82.02 | 80.30 | 80.50 | -0.20 [-0.47, +0.02] | 4/6 | FAILS |
| global / cap | H1.2 | weightclust\|lam\|R5 (0.01) | random\|lam\|R5 | - | 80.29 | 80.38 | -0.09 [-0.38, +0.22] | 3/7 | FAILS |
| global / cap | H1.3 route | weightclust\|route\|R1 (0.01) | dp | 81.47 / 82.02 | 79.91 | 80.50 | -0.59 [-1.19, +0.01] | 2/8 | FAILS |
| global / cap | H1.3 softmix | kmeans-x\|softmix\|R1 (0.03) | dp | 82.23 / 82.02 | 80.25 | 80.50 | -0.25 [-0.63, +0.18] | 2/8 | FAILS |
| digits2 / under | H1.1 | tree-err\|avg\|R5 (0.3) | dp (0.3) | 97.21 / 97.40 | 96.61 | 96.89 | -0.28 [-0.78, +0.22] | 3/6 | FAILS |
| digits2 / under | H1.2 | tree-err\|avg\|R5 | random\|avg\|R5 | - | 96.61 | 97.03 | -0.42 [-0.89, +0.00] | 2/5 | FAILS |
| digits2 / under | H1.3 route | kmeans-x\|route\|R1 (0.3) | dp | 96.29 / 97.40 | 95.17 | 96.89 | -1.72 [-2.47, -0.94] | 1/9 | FAILS |
| digits2 / under | H1.3 softmix | kmeans-x\|softmix\|R1 (0.1) | dp | 96.66 / 97.40 | 95.69 | 96.89 | -1.19 [-1.81, -0.58] | 2/8 | FAILS |
| digits2 / cap | H1.1 | random\|lam\|R1 (0.3) | dp (0.3) | 92.39 / 91.46 | 91.69 | 90.22 | +1.47 [+0.25, +2.61] | 8/2 | WORKS (*) |
| digits2 / cap | H1.2 | svm-diff\|avg\|R1 (0.1) | random\|avg\|R1 (0.3) | - | 91.08 | 91.81 | -0.72 [-1.25, -0.11] | 1/8 | FAILS |
| digits2 / cap | H1.3 route | kmeans-x\|route\|R1 (0.1) | dp | 94.80 / 91.46 | 93.14 | 90.22 | +2.92 [+2.06, +3.83] | 10/0 | WORKS |
| digits2 / cap | H1.3 softmix | kmeans-x\|softmix\|R1 (0.1) | dp | 94.99 / 91.46 | 93.14 | 90.22 | +2.92 [+2.14, +3.75] | 10/0 | WORKS |

Win/loss counts below 10 mean ties (digits2 val and test have only 359-360 examples).

Context comparisons (not hypotheses; same seeds):

| cell | serial - dp | localsgd (random\|avg\|R5) - dp | H1.1 probe-only reading (post-hoc): best non-random one-model arm - dp |
|---|---|---|---|
| planted / under | -0.54 [-1.46, +0.28] | +0.16 [-0.24, +0.58] | weightclust\|avg\|R5: -0.98 [-1.48, -0.53] |
| planted / cap | +0.13 [-0.31, +0.64] | +0.13 [-0.21, +0.54] | svm-diff\|avg\|R1: +0.08 [-0.26, +0.40] |
| global / under | -0.22 [-0.48, +0.05] | -0.10 [-0.34, +0.15] | svm-diff\|avg\|R5: -0.31 [-0.55, -0.01] |
| global / cap | -0.50 [-0.77, -0.22] | -0.03 [-0.19, +0.12] | weightclust\|lam\|R5: -0.21 [-0.39, -0.04] |
| digits2 / under | +0.53 [+0.14, +0.86] | +0.14 [-0.33, +0.50] | tree-err\|avg\|R5: -0.28 [-0.78, +0.22] |
| digits2 / cap | +0.61 [-0.00, +1.22] | +1.42 [+0.44, +2.33] | svm-diff\|avg\|R1: +0.86 [-0.31, +1.81] |

Communication rounds per arm: dp 500, R1 arms 1, R5 arms 5, route/softmix 1 (plus K x parameters at
inference), serial 0. Improvement over the base model: third number in each cell of section 8.

What the H1.1 WORKS in digits2/cap means (observed facts): dp at its val-picked LR (0.3) ends 0.42
points BELOW the base model on test. Averaging 4 random-shard copies (`random|avg|R1`, +1.58 vs dp) and
local SGD (+1.42) do better. The probe-based arms do not beat the random ones (H1.2 FAILS, -0.72).
Interpretation: in this over-fitted 133-parameter model (train accuracy about 97%, val about 91%),
weight averaging acts as a regulariser. This is a property of averaging, not of the probe.

### 6.2 Why merging fails when the probe finds structure (planted / under, test)

| partition | NMI with g | c_norm | avg R1 | sum R1 | lam R5 | route R1 |
|---|---|---|---|---|---|---|
| random | 0.00 | 0.94 | 88.9 | 77.3 | 89.4 | 86.2 |
| kmeans-x | 1.00 | -0.00 | 82.7 | 74.2 | 86.6 | 89.7 |
| coclust | 0.94 | 0.03 | 82.6 | 73.6 | 86.7 | 89.5 |
| ntk-f (exploratory) | 0.99 | -0.00 | 82.8 | 73.1 | 86.8 | 89.3 |
| ntk (loss gradients) | 0.45 | -0.26 | 81.1 | 63.9 | 78.8 | 68.2 |
| dp (reference) | | | 89.3 | | | |

Observed: the partitions that recover the 4 planted sub-populations exactly (kmeans-x, coclust, ntk-f)
give the WORST merges and the BEST routers. Their shard gradients are orthogonal at the base model
(c_norm about 0), which by H1.4's first-order argument should make `sum` the right merge. `sum` is in
fact far worse than `avg` for every partition.
Interpretation: every node also moves the parameters shared by all sub-populations (output layer,
biases, shared hidden units). After 500 local steps the updates are far outside the first-order
regime. Summing 4 such moves overshoots the shared parameters; averaging keeps only 1/4 of each
node's specific progress. `disjoint` (each node owns a block of layer-1 neurons) does not escape
this: the blocks still add up in the shared layer-2 pre-activations. Observed: disjoint was below dp
in every cell where it exists (best: coclust R5 86.0 vs dp 89.3 in planted / under) and collapsed
with weightclust at R5 (61.1 in planted / under).

The loss-gradient `ntk` partition splits the data by LABEL: 219 of the 240 final-seed ntk shards
(6 cells x 10 seeds x 4 shards) have a positive-label fraction <= 0.02 or >= 0.98; all 200 shards
outside digits2 / cap are within 0.1 of pure. Reason: the
per-example loss gradient is (sigmoid(f) - y) grad f, whose sign flips with the label, and the affinity
max(cos, 0) cuts positive from negative examples. Each node then learns "always predict my class",
and every merge of them is poor (planted / under: sum R5 50.0, fisher R1 67.3). The label-free version
`ntk-f` recovers the sub-populations instead (NMI 0.99 on planted / under).

### 6.3 Routing

route and softmix gave identical numbers for kmeans-x and coclust. The depth-6 router tree has pure
leaves for these partitions, so a(x) is one-hot and weight mixing reduces to hard routing. softmix
differs from route only when the router is unsure (for example random: softmix about avg, route
worse). Routing WORKS against dp where capacity is short (planted / cap +1.42, digits2 / cap +2.92) and
FAILS where there is no sub-population structure (global: -2.37 under) or where a single model already
has enough capacity (digits2 / under: -1.72). Router val agreement with the partition's own label-free
val assignment: kmeans-x 0.999 (planted), 0.539 (global), 0.851 (digits2); see section 7.

E1y (exploratory, not pre-registered): one plain model with about K x the cap model's parameters,
trained with the cap recipe (4000 steps) plus the dp budget (LR picked on tuning-seed val), final seeds
0-9, test, paired by seed with the H1.3 route pick:

| cell | wide model (params; route params = 4 x small) | wide test | route test | route - wide [95% CI] | wide - small dp |
|---|---|---|---|---|---|
| planted / cap | [17,17] (681; 4 x 175 = 700) | 91.61 | 87.60 | -4.01 [-10.45, +0.33] | +5.44 [+1.24, +11.59] |
| global / cap | [12,12] (421; 4 x 109 = 436) | 92.61 | 79.91 | -12.70 [-14.76, -11.20] | +12.11 [+10.71, +14.20] |
| digits2 / cap | [8] (529; 4 x 133 = 532) | 96.28 | 93.14 | -3.14 [-4.03, -2.28] | +6.06 [+4.81, +7.47] |

(The route numbers here are the H1.3 route picks: kmeans-x in planted and digits2, weightclust in
global. The router tree's own parameters are not counted.) The same parameter budget in one dense model
is much better than splitting it into 4 routed specialists. The large planted CI comes from seed 2,
where the small [6,6] base got stuck at 58% and routing could not repair it.

### 6.4 H1.4: does the cross-shard gradient alignment c predict the best merge?

R = 1 lam arm at its chosen LR. One point per (partition, seed): 80 points per cell (60 in digits2 /
cap, where weightclust and coclust do not exist). Val accuracy. Prediction: higher c -> smaller lambda
(avg); lower c -> lambda near 1 (sum). So the predicted signs are rho(c, lambda) < 0 and
rho(c, val sum - val avg) < 0. CIs: bootstrap over seeds (all partitions of a seed kept together).

| cell | picked lambda counts | rho(c, lambda) [95% CI] | rho(c, sum - avg) [95% CI] | rho(c, val avg) | rho(c, val sum) |
|---|---|---|---|---|---|
| planted / under | 0.25: 74, 0.5: 6 | -0.06 [-0.18, +0.06] | -0.14 [-0.36, +0.03] | +0.59 | +0.20 |
| planted / cap | 0.25: 73, 0.5: 4, 0.75: 2, 1.5: 1 | -0.04 [-0.21, +0.19] | -0.01 [-0.21, +0.17] | +0.20 | +0.09 |
| global / under | 0.25: 77, 0.5: 3 | -0.29 [-0.42, -0.18] | +0.08 [-0.11, +0.34] | +0.65 | +0.43 |
| global / cap | 0.25: 80 | undefined (lambda constant) | +0.40 [+0.22, +0.57] | +0.27 | +0.33 |
| digits2 / under | 0.25: 55, 0.5: 20, 0.75: 3, 1.0: 2 | +0.19 [+0.05, +0.33] | +0.36 [+0.24, +0.48] | +0.53 | +0.51 |
| digits2 / cap | 0.25: 43, 0.5: 7, 0.75: 7, 1.5: 3 | +0.25 [-0.04, +0.52] | +0.16 [-0.22, +0.45] | -0.23 | -0.01 |
| pooled (460 points) | lambda = 1 picked 2 times of 460 | -0.16 | -0.11 | | |

Verdict: the SPEC gives no numeric mark for H1.4. Descriptively it is NOT SUPPORTED: lambda = 1/K
(avg) is picked in 402 of 460 cases and sum in 2; `sum` is worse than `avg` in almost every point
(figure `figures/e1_c_vs_merge.png`, data `figures/e1_c_vs_merge.json`); the correlations are weak
and change sign between cells. c mostly tracks how good `avg` is (rho(c, val avg) up to +0.65: aligned
shards are easy to average), not when `sum` is better.
Exploratory (E1x, LRs down to 0.001): with smaller steps the predicted sign appears on planted
(planted / under rho(c, lambda) = -0.48 [-0.64, -0.30], rho(c, sum - avg) = -0.65 [-0.78, -0.44];
pooled -0.27 and -0.30), and larger lambdas are picked more often in the lowest-c tercile (mean 0.44
vs 0.25). Still, `avg` beats `sum` on average even in that tercile (83.4 vs 79.3). Interpretation: the
first-order argument holds only for small local updates.

## 7. Partition diagnostics (final seeds 0-9)

Shard sizes are means over seeds, sorted. "pos. fraction" = range over shards and seeds of the
fraction of positive labels in a shard. No shard was ever empty; shards below 5% of train were still
trained for T steps.

| cell | partition | shard sizes | min shard % | shards < 5% (of 40) | pos. fraction | c_norm | NMI with g | router val agree |
|---|---|---|---|---|---|---|---|---|
| planted / under | random | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.47-0.55 | 0.940 | 0.001 | n/a |
| planted / under | kmeans-x | 1465, 1491, 1509, 1535 | 24.0 | 0 | 0.47-0.53 | -0.003 | 1.000 | 0.999 |
| planted / under | kmeans-h | 1045, 1266, 1505, 2184 | 10.3 | 0 | 0.10-0.92 | 0.066 | 0.763 | 0.894 |
| planted / under | tree-err | 391, 563, 809, 4237 | 5.0 | 0 | 0.03-0.97 | 0.226 | 0.360 | 0.827 |
| planted / under | svm-diff | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.42-0.58 | 0.339 | 0.044 | 0.385 |
| planted / under | weightclust | 976, 1397, 1615, 2012 | 8.7 | 0 | 0.29-0.78 | 0.248 | 0.366 | 0.681 |
| planted / under | coclust | 1360, 1410, 1510, 1720 | 12.3 | 0 | 0.20-0.81 | 0.030 | 0.942 | 0.936 |
| planted / under | ntk | 903, 1136, 1784, 2176 | 12.1 | 0 | 0.00-1.00 | -0.261 | 0.446 | n/a |
| planted / under | ntk-f (expl.) | 1469, 1488, 1508, 1535 | 24.3 | 0 | 0.47-0.53 | -0.003 | 0.991 | 0.996 |
| planted / cap | random | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.47-0.55 | 0.886 | 0.001 | n/a |
| planted / cap | kmeans-x | 1465, 1491, 1509, 1535 | 24.0 | 0 | 0.47-0.53 | -0.014 | 1.000 | 0.999 |
| planted / cap | kmeans-h | 497, 804, 1340, 3359 | 4.0 | 1 | 0.01-0.97 | 0.201 | 0.311 | 0.710 |
| planted / cap | tree-err | 484, 740, 1557, 3218 | 5.0 | 0 | 0.03-0.98 | 0.164 | 0.302 | 0.716 |
| planted / cap | svm-diff | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.03-0.74 | 0.415 | 0.049 | 0.390 |
| planted / cap | weightclust | 949, 1155, 1518, 2378 | 12.3 | 0 | 0.07-0.93 | 0.119 | 0.534 | 0.779 |
| planted / cap | coclust | 895, 1228, 1690, 2186 | 4.8 | 1 | 0.19-0.95 | 0.095 | 0.698 | 0.805 |
| planted / cap | ntk | 730, 961, 1704, 2605 | 10.0 | 0 | 0.00-1.00 | -0.185 | 0.345 | n/a |
| planted / cap | ntk-f (expl.) | 846, 1030, 1419, 2706 | 2.6 | 1 | 0.03-0.97 | 0.057 | 0.514 | 0.776 |
| global / under | random | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.48-0.53 | 0.699 | n/a | n/a |
| global / under | kmeans-x | 1455, 1487, 1513, 1545 | 23.1 | 0 | 0.45-0.56 | 0.451 | n/a | 0.539 |
| global / under | kmeans-h | 941, 1101, 1229, 2729 | 12.8 | 0 | 0.12-0.86 | 0.270 | n/a | 0.562 |
| global / under | tree-err | 432, 595, 937, 4037 | 5.4 | 0 | 0.06-0.92 | 0.195 | n/a | 0.702 |
| global / under | svm-diff | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.43-0.56 | 0.410 | n/a | 0.322 |
| global / under | weightclust | 1364, 1477, 1544, 1615 | 20.0 | 0 | 0.34-0.69 | 0.250 | n/a | 0.518 |
| global / under | coclust | 1311, 1428, 1543, 1719 | 18.6 | 0 | 0.29-0.72 | 0.242 | n/a | 0.476 |
| global / under | ntk | 1351, 1421, 1575, 1653 | 20.7 | 0 | 0.00-1.00 | -0.290 | n/a | n/a |
| global / under | ntk-f (expl.) | 1338, 1446, 1559, 1657 | 21.1 | 0 | 0.26-0.73 | 0.226 | n/a | 0.528 |
| global / cap | random | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.48-0.53 | 0.780 | n/a | n/a |
| global / cap | kmeans-x | 1455, 1487, 1513, 1545 | 23.1 | 0 | 0.45-0.56 | 0.559 | n/a | 0.539 |
| global / cap | kmeans-h | 550, 914, 1496, 3039 | 6.0 | 0 | 0.01-0.97 | 0.215 | n/a | 0.561 |
| global / cap | tree-err | 602, 1147, 1347, 2904 | 5.3 | 0 | 0.03-0.97 | 0.276 | n/a | 0.538 |
| global / cap | svm-diff | 1500, 1500, 1500, 1500 | 25.0 | 0 | 0.38-0.60 | 0.235 | n/a | 0.338 |
| global / cap | weightclust | 1034, 1335, 1680, 1951 | 12.2 | 0 | 0.04-0.83 | 0.261 | n/a | 0.534 |
| global / cap | coclust | 938, 1450, 1586, 2027 | 4.0 | 1 | 0.20-0.91 | 0.256 | n/a | 0.462 |
| global / cap | ntk | 601, 1119, 1490, 2790 | 4.3 | 1 | 0.00-1.00 | -0.162 | n/a | n/a |
| global / cap | ntk-f (expl.) | 660, 1367, 1764, 2210 | 6.1 | 0 | 0.03-0.97 | 0.106 | n/a | 0.551 |
| digits2 / under | random | 269, 269, 270, 270 | 25.0 | 0 | 0.45-0.56 | 0.435 | 0.007 | n/a |
| digits2 / under | kmeans-x | 177, 267, 302, 332 | 11.0 | 0 | 0.07-0.70 | -0.055 | 0.468 | 0.851 |
| digits2 / under | kmeans-h | 165, 215, 262, 435 | 10.5 | 0 | 0.01-0.98 | -0.076 | 0.428 | 0.784 |
| digits2 / under | tree-err | 82, 136, 266, 593 | 5.0 | 0 | 0.01-0.92 | 0.050 | 0.204 | 0.711 |
| digits2 / under | svm-diff | 269, 269, 270, 270 | 25.0 | 0 | 0.36-0.62 | 0.086 | 0.048 | 0.418 |
| digits2 / under | weightclust | 214, 259, 281, 324 | 10.1 | 0 | 0.06-0.97 | -0.011 | 0.332 | 0.702 |
| digits2 / under | coclust | 189, 232, 281, 375 | 11.6 | 0 | 0.02-0.99 | -0.052 | 0.404 | 0.666 |
| digits2 / under | ntk | 151, 252, 287, 388 | 10.9 | 0 | 0.00-1.00 | -0.231 | 0.627 | n/a |
| digits2 / under | ntk-f (expl.) | 205, 264, 286, 324 | 12.6 | 0 | 0.07-0.97 | -0.045 | 0.459 | 0.817 |
| digits2 / cap | random | 269, 269, 270, 270 | 25.0 | 0 | 0.45-0.56 | -0.055 | 0.007 | n/a |
| digits2 / cap | kmeans-x | 177, 267, 302, 332 | 11.0 | 0 | 0.07-0.70 | -0.141 | 0.468 | 0.851 |
| digits2 / cap | kmeans-h | 112, 159, 258, 549 | 6.6 | 0 | 0.00-1.00 | -0.037 | 0.361 | 0.718 |
| digits2 / cap | tree-err | 91, 172, 258, 558 | 5.0 | 0 | 0.00-1.00 | -0.037 | 0.351 | 0.747 |
| digits2 / cap | svm-diff | 269, 269, 270, 270 | 25.0 | 0 | 0.39-0.67 | -0.105 | 0.065 | 0.426 |
| digits2 / cap | ntk | 99, 142, 247, 590 | 2.3 | 5 | 0.00-1.00 | -0.177 | 0.379 | n/a |
| digits2 / cap | ntk-f (expl.) | 135, 198, 327, 418 | 2.4 | 1 | 0.00-1.00 | -0.084 | 0.421 | 0.771 |

"router val agree" is n/a for random and ntk: their val assignment needs labels or does not exist.
"NMI with g" is n/a for global (it has no sub-populations). For coclust the val assignment is approximate (the weightclust rule applied to coclust's
neuron blocks). digits2 / cap has width 2 < K, so weightclust and coclust (and disjoint) do not exist.

## 8. Full final-seed table of all arms (for transparency; NOT for picking)

Each cell: test mean / val mean / (test - base test), in percent, over final seeds 0-9, at the arm's
LR chosen on tuning-seed val. "-" = arm not defined. The long per-arm version with the chosen LR,
communication rounds, parameter factor and the paired CI against dp for every arm is in
`logs/e1_analyze.log` (machine-readable: `results/e1_summary.json`).

#### planted / under: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 81.33 / 81.77; dp 89.29 / 89.25; serial 88.75 / 88.64

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 88.9 / 88.9 / +7.6 | 89.4 / 89.6 / +8.1 | 77.3 / 77.9 / -4.1 | 53.6 / 53.2 / -27.7 | 88.9 / 88.9 / +7.6 | 89.4 / 89.6 / +8.1 | 88.3 / 88.4 / +7.0 | 88.3 / 88.2 / +7.0 | - | - | 86.2 / 86.2 / +4.9 | 88.9 / 88.8 / +7.5 |
| kmeans-x | 82.7 / 83.1 / +1.4 | 84.6 / 84.8 / +3.3 | 74.2 / 74.1 / -7.2 | 81.4 / 81.8 / +0.1 | 82.9 / 83.2 / +1.5 | 86.6 / 87.2 / +5.3 | 81.2 / 81.7 / -0.1 | 86.6 / 87.0 / +5.3 | - | - | 89.7 / 89.9 / +8.4 | 89.7 / 89.9 / +8.4 |
| kmeans-h | 83.6 / 83.9 / +2.3 | 86.6 / 86.7 / +5.2 | 70.4 / 70.3 / -10.9 | 69.5 / 69.3 / -11.9 | 83.7 / 84.0 / +2.4 | 87.2 / 87.5 / +5.9 | 80.3 / 80.6 / -1.1 | 87.2 / 87.5 / +5.9 | - | - | 88.9 / 88.9 / +7.6 | 89.1 / 89.2 / +7.8 |
| tree-err | 83.4 / 83.8 / +2.1 | 85.9 / 86.3 / +4.6 | 68.7 / 68.8 / -12.6 | 61.1 / 60.6 / -20.3 | 83.4 / 83.8 / +2.1 | 86.3 / 86.5 / +4.9 | 82.7 / 82.9 / +1.4 | 85.7 / 86.0 / +4.4 | - | - | 87.9 / 88.0 / +6.5 | 88.3 / 88.5 / +7.0 |
| svm-diff | 87.7 / 87.9 / +6.4 | 88.4 / 88.4 / +7.0 | 76.7 / 76.9 / -4.7 | 56.6 / 56.4 / -24.8 | 87.7 / 88.0 / +6.4 | 88.4 / 88.4 / +7.0 | 86.7 / 86.9 / +5.4 | 86.9 / 86.8 / +5.6 | - | - | 86.5 / 86.3 / +5.2 | 88.4 / 88.4 / +7.1 |
| weightclust | 86.0 / 86.2 / +4.6 | 88.3 / 88.4 / +7.0 | 71.6 / 71.4 / -9.8 | 58.9 / 58.9 / -22.4 | 86.0 / 86.2 / +4.6 | 88.3 / 88.4 / +7.0 | 85.5 / 85.7 / +4.1 | 88.3 / 88.2 / +7.0 | 80.4 / 80.3 / -1.0 | 61.1 / 60.9 / -20.2 | 87.9 / 88.2 / +6.5 | 88.6 / 88.8 / +7.2 |
| coclust | 82.6 / 82.9 / +1.2 | 85.5 / 85.7 / +4.2 | 73.6 / 73.3 / -7.7 | 78.3 / 78.1 / -3.1 | 82.7 / 83.0 / +1.4 | 86.7 / 86.9 / +5.3 | 81.2 / 81.6 / -0.2 | 87.0 / 87.2 / +5.6 | 78.8 / 79.0 / -2.5 | 86.0 / 86.2 / +4.6 | 89.5 / 89.4 / +8.1 | 89.5 / 89.5 / +8.2 |
| ntk | 81.1 / 81.5 / -0.2 | 78.8 / 78.9 / -2.5 | 63.9 / 63.5 / -17.4 | 50.0 / 49.7 / -31.3 | 81.1 / 81.5 / -0.2 | 78.8 / 78.9 / -2.5 | 67.3 / 67.4 / -14.0 | 58.8 / 58.6 / -22.5 | - | - | 68.2 / 68.1 / -13.1 | 72.8 / 72.5 / -8.5 |
| ntk-f (expl.) | 82.8 / 83.1 / +1.4 | 85.2 / 85.4 / +3.9 | 73.1 / 73.2 / -8.3 | 83.7 / 84.3 / +2.4 | 82.9 / 83.2 / +1.5 | 86.8 / 87.2 / +5.4 | 80.4 / 80.9 / -0.9 | 86.7 / 86.7 / +5.3 | - | - | 89.3 / 89.2 / +8.0 | 89.3 / 89.2 / +8.0 |

#### planted / cap: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 84.86 / 84.77; dp 86.17 / 85.83; serial 86.30 / 86.19

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 86.2 / 86.0 / +1.4 | 86.3 / 86.2 / +1.4 | 71.7 / 71.8 / -13.1 | 49.8 / 49.8 / -35.1 | 86.2 / 86.0 / +1.4 | 86.3 / 86.2 / +1.4 | 86.0 / 85.6 / +1.1 | 86.1 / 86.0 / +1.3 | - | - | 85.5 / 85.4 / +0.6 | 86.3 / 85.9 / +1.4 |
| kmeans-x | 84.6 / 84.5 / -0.2 | 84.9 / 84.8 / -0.0 | 74.9 / 75.0 / -10.0 | 73.1 / 73.2 / -11.7 | 84.6 / 84.5 / -0.2 | 84.9 / 85.0 / +0.1 | 80.8 / 81.1 / -4.1 | 83.3 / 83.4 / -1.6 | - | - | 87.6 / 87.6 / +2.7 | 87.6 / 87.6 / +2.7 |
| kmeans-h | 84.9 / 84.8 / +0.1 | 85.3 / 85.3 / +0.4 | 76.1 / 75.7 / -8.7 | 59.6 / 59.3 / -25.2 | 84.9 / 84.8 / +0.1 | 85.3 / 85.4 / +0.5 | 82.9 / 82.8 / -1.9 | 84.4 / 84.1 / -0.5 | - | - | 84.4 / 84.3 / -0.5 | 85.1 / 85.1 / +0.2 |
| tree-err | 85.0 / 85.0 / +0.2 | 85.6 / 85.5 / +0.8 | 73.0 / 73.0 / -11.9 | 52.5 / 52.5 / -32.4 | 85.0 / 85.0 / +0.2 | 85.6 / 85.6 / +0.7 | 82.3 / 82.5 / -2.6 | 84.4 / 84.5 / -0.4 | - | - | 84.2 / 84.0 / -0.6 | 84.9 / 84.8 / +0.1 |
| svm-diff | 86.3 / 86.0 / +1.4 | 86.1 / 85.9 / +1.2 | 74.7 / 74.3 / -10.2 | 50.3 / 50.3 / -34.6 | 86.3 / 86.0 / +1.4 | 86.2 / 86.0 / +1.4 | 84.7 / 84.4 / -0.1 | 85.2 / 84.9 / +0.3 | - | - | 86.8 / 86.8 / +1.9 | 87.7 / 87.4 / +2.8 |
| weightclust | 84.8 / 84.6 / -0.1 | 85.6 / 85.3 / +0.7 | 75.5 / 75.3 / -9.4 | 65.7 / 65.8 / -19.2 | 84.7 / 84.6 / -0.1 | 85.8 / 85.7 / +1.0 | 84.2 / 84.2 / -0.7 | 85.5 / 85.3 / +0.6 | 83.9 / 83.9 / -0.9 | 84.3 / 84.3 / -0.6 | 86.2 / 85.9 / +1.3 | 86.4 / 86.1 / +1.6 |
| coclust | 84.9 / 84.7 / -0.0 | 85.6 / 85.4 / +0.8 | 76.1 / 76.3 / -8.8 | 75.6 / 75.6 / -9.2 | 84.9 / 84.7 / -0.0 | 85.7 / 85.6 / +0.9 | 83.4 / 83.5 / -1.4 | 85.2 / 85.3 / +0.4 | 83.6 / 83.5 / -1.3 | 84.4 / 84.0 / -0.5 | 86.6 / 86.5 / +1.7 | 86.6 / 86.5 / +1.7 |
| ntk | 82.6 / 82.7 / -2.3 | 82.5 / 82.6 / -2.3 | 64.5 / 64.6 / -20.3 | 50.0 / 50.1 / -34.9 | 82.6 / 82.7 / -2.3 | 82.6 / 82.6 / -2.2 | 63.9 / 64.2 / -20.9 | 57.2 / 56.8 / -27.7 | - | - | 68.7 / 68.7 / -16.1 | 76.6 / 76.7 / -8.2 |
| ntk-f (expl.) | 84.8 / 84.6 / -0.1 | 85.6 / 85.4 / +0.8 | 78.4 / 78.2 / -6.5 | 75.7 / 75.2 / -9.2 | 84.8 / 84.7 / -0.0 | 85.8 / 85.7 / +1.0 | 84.4 / 84.4 / -0.5 | 85.3 / 85.3 / +0.4 | - | - | 86.3 / 86.5 / +1.4 | 86.5 / 86.6 / +1.7 |

#### global / under: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 81.69 / 81.99; dp 90.09 / 90.63; serial 89.87 / 90.41

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 88.3 / 88.5 / +6.6 | 90.0 / 90.5 / +8.3 | 82.2 / 82.6 / +0.5 | 65.9 / 65.8 / -15.8 | 88.3 / 88.5 / +6.6 | 90.0 / 90.5 / +8.3 | 88.7 / 89.2 / +7.0 | 89.5 / 89.8 / +7.8 | - | - | 86.2 / 86.6 / +4.5 | 88.0 / 88.2 / +6.3 |
| kmeans-x | 87.6 / 87.9 / +5.9 | 89.6 / 89.9 / +7.9 | 81.9 / 82.2 / +0.2 | 68.1 / 68.7 / -13.6 | 87.6 / 87.9 / +5.9 | 89.6 / 89.9 / +7.9 | 88.3 / 88.7 / +6.6 | 89.3 / 89.7 / +7.6 | - | - | 86.4 / 86.6 / +4.7 | 88.0 / 88.3 / +6.3 |
| kmeans-h | 87.2 / 87.7 / +5.5 | 88.5 / 88.9 / +6.8 | 75.7 / 75.8 / -6.0 | 66.4 / 66.4 / -15.3 | 87.2 / 87.7 / +5.5 | 88.6 / 89.2 / +6.9 | 87.8 / 88.2 / +6.2 | 88.9 / 89.3 / +7.2 | - | - | 86.9 / 87.4 / +5.2 | 88.1 / 88.5 / +6.4 |
| tree-err | 84.6 / 84.8 / +3.0 | 86.8 / 87.0 / +5.1 | 78.2 / 78.1 / -3.5 | 68.0 / 68.2 / -13.7 | 84.6 / 84.8 / +3.0 | 86.6 / 87.2 / +4.9 | 87.2 / 87.1 / +5.5 | 87.9 / 88.2 / +6.2 | - | - | 87.7 / 88.3 / +6.0 | 87.7 / 87.8 / +6.0 |
| svm-diff | 88.2 / 88.7 / +6.5 | 89.8 / 90.2 / +8.1 | 83.3 / 83.7 / +1.6 | 66.8 / 66.3 / -14.9 | 88.2 / 88.7 / +6.5 | 89.8 / 90.2 / +8.1 | 88.4 / 88.8 / +6.7 | 89.3 / 89.8 / +7.6 | - | - | 86.0 / 86.2 / +4.3 | 87.7 / 88.3 / +6.1 |
| weightclust | 87.8 / 88.2 / +6.1 | 89.1 / 89.5 / +7.4 | 76.7 / 76.7 / -5.0 | 70.9 / 70.9 / -10.8 | 87.8 / 88.2 / +6.1 | 89.1 / 89.5 / +7.4 | 88.3 / 88.5 / +6.6 | 89.2 / 89.5 / +7.5 | 83.9 / 83.8 / +2.2 | 81.1 / 81.2 / -0.6 | 86.3 / 86.5 / +4.6 | 88.1 / 88.5 / +6.4 |
| coclust | 87.7 / 88.0 / +6.0 | 88.6 / 89.0 / +6.9 | 76.7 / 76.7 / -5.0 | 70.0 / 70.5 / -11.7 | 87.7 / 88.0 / +6.0 | 89.1 / 89.7 / +7.4 | 88.3 / 88.7 / +6.6 | 89.0 / 89.3 / +7.3 | 83.3 / 83.6 / +1.7 | 80.3 / 80.6 / -1.4 | 86.0 / 86.5 / +4.3 | 87.9 / 88.4 / +6.2 |
| ntk | 83.1 / 83.2 / +1.4 | 84.7 / 84.8 / +3.0 | 74.9 / 74.8 / -6.8 | 50.1 / 49.6 / -31.6 | 83.1 / 83.3 / +1.4 | 84.7 / 84.8 / +3.0 | 80.8 / 81.0 / -0.9 | 78.1 / 78.0 / -3.6 | - | - | 59.2 / 59.0 / -22.5 | 72.5 / 72.9 / -9.2 |
| ntk-f (expl.) | 87.4 / 87.6 / +5.7 | 89.1 / 89.5 / +7.4 | 74.3 / 74.4 / -7.4 | 66.1 / 66.5 / -15.6 | 87.3 / 87.6 / +5.6 | 89.1 / 89.5 / +7.4 | 87.8 / 88.1 / +6.1 | 89.2 / 89.7 / +7.5 | - | - | 86.0 / 86.2 / +4.3 | 87.7 / 87.9 / +6.0 |

#### global / cap: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 79.43 / 79.76; dp 80.50 / 80.72; serial 80.00 / 80.29

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 80.1 / 80.3 / +0.7 | 80.5 / 80.7 / +1.0 | 73.6 / 73.9 / -5.9 | 49.9 / 49.9 / -29.5 | 80.1 / 80.3 / +0.7 | 80.4 / 80.8 / +1.0 | 80.3 / 80.5 / +0.9 | 80.4 / 80.7 / +1.0 | - | - | 79.5 / 79.7 / +0.1 | 80.4 / 80.6 / +0.9 |
| kmeans-x | 80.5 / 80.9 / +1.0 | 80.5 / 80.8 / +1.1 | 74.2 / 74.4 / -5.2 | 50.3 / 50.0 / -29.2 | 80.5 / 80.9 / +1.0 | 80.3 / 80.9 / +0.9 | 80.4 / 80.7 / +1.0 | 80.4 / 80.7 / +0.9 | - | - | 79.9 / 80.0 / +0.5 | 80.2 / 80.6 / +0.8 |
| kmeans-h | 79.7 / 80.1 / +0.3 | 80.0 / 80.3 / +0.6 | 70.3 / 70.6 / -9.2 | 54.7 / 54.6 / -24.7 | 79.7 / 80.1 / +0.3 | 80.0 / 80.3 / +0.6 | 79.6 / 79.9 / +0.2 | 79.6 / 79.9 / +0.2 | - | - | 79.6 / 79.9 / +0.1 | 80.3 / 80.6 / +0.9 |
| tree-err | 79.8 / 80.2 / +0.4 | 79.8 / 80.1 / +0.4 | 71.2 / 71.2 / -8.3 | 52.3 / 52.0 / -27.1 | 79.8 / 80.2 / +0.4 | 79.8 / 80.2 / +0.4 | 79.2 / 79.6 / -0.2 | 79.8 / 80.1 / +0.4 | - | - | 79.3 / 79.6 / -0.1 | 80.1 / 80.5 / +0.7 |
| svm-diff | 80.4 / 80.7 / +1.0 | 80.4 / 80.6 / +1.0 | 74.9 / 75.0 / -4.6 | 50.1 / 49.7 / -29.3 | 80.4 / 80.7 / +1.0 | 80.4 / 80.6 / +0.9 | 78.5 / 78.5 / -1.0 | 79.3 / 79.3 / -0.2 | - | - | 79.1 / 79.5 / -0.3 | 80.6 / 80.8 / +1.2 |
| weightclust | 79.5 / 80.0 / +0.1 | 80.3 / 80.4 / +0.9 | 71.1 / 71.3 / -8.3 | 53.7 / 53.8 / -25.7 | 79.5 / 80.0 / +0.1 | 80.3 / 80.6 / +0.9 | 79.4 / 79.8 / -0.1 | 80.2 / 80.5 / +0.8 | 78.1 / 78.2 / -1.3 | 77.6 / 78.0 / -1.9 | 79.9 / 80.3 / +0.5 | 80.3 / 80.7 / +0.9 |
| coclust | 77.1 / 77.2 / -2.4 | 80.2 / 80.4 / +0.7 | 71.2 / 71.2 / -8.3 | 59.0 / 59.0 / -20.4 | 77.1 / 77.2 / -2.4 | 80.2 / 80.5 / +0.7 | 79.4 / 79.6 / -0.0 | 79.9 / 80.0 / +0.5 | 77.8 / 77.8 / -1.6 | 78.0 / 78.5 / -1.4 | 79.6 / 80.0 / +0.2 | 80.3 / 80.7 / +0.9 |
| ntk | 73.4 / 73.4 / -6.0 | 73.8 / 73.7 / -5.7 | 53.0 / 52.9 / -26.4 | 50.1 / 49.9 / -29.4 | 73.4 / 73.4 / -6.0 | 73.8 / 73.7 / -5.7 | 58.9 / 58.8 / -20.5 | 49.2 / 49.3 / -30.3 | - | - | 59.6 / 59.6 / -19.8 | 70.8 / 71.1 / -8.6 |
| ntk-f (expl.) | 79.8 / 80.1 / +0.4 | 80.0 / 80.1 / +0.5 | 73.0 / 73.2 / -6.5 | 60.4 / 60.0 / -19.0 | 79.8 / 80.1 / +0.4 | 80.0 / 80.4 / +0.6 | 79.4 / 79.8 / +0.0 | 79.8 / 80.1 / +0.4 | - | - | 79.7 / 80.1 / +0.2 | 80.3 / 80.5 / +0.9 |

#### digits2 / under: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 90.14 / 89.83; dp 96.89 / 97.58; serial 97.42 / 97.55

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 96.3 / 96.7 / +6.2 | 97.0 / 97.2 / +6.9 | 95.4 / 96.2 / +5.3 | 84.0 / 85.2 / -6.2 | 95.5 / 96.8 / +5.4 | 96.7 / 97.2 / +6.6 | 95.4 / 96.3 / +5.3 | 96.6 / 97.4 / +6.4 | - | - | 95.0 / 95.5 / +4.9 | 96.2 / 96.3 / +6.1 |
| kmeans-x | 93.0 / 92.9 / +2.9 | 95.3 / 95.6 / +5.2 | 87.9 / 88.1 / -2.2 | 86.4 / 87.9 / -3.7 | 93.1 / 93.0 / +2.9 | 95.9 / 96.6 / +5.7 | 91.3 / 90.4 / +1.2 | 94.7 / 94.3 / +4.5 | - | - | 95.2 / 96.0 / +5.0 | 95.7 / 96.1 / +5.6 |
| kmeans-h | 94.0 / 94.4 / +3.8 | 96.5 / 97.0 / +6.4 | 86.4 / 87.0 / -3.7 | 77.7 / 79.0 / -12.5 | 93.6 / 94.2 / +3.4 | 96.5 / 97.3 / +6.3 | 94.1 / 94.2 / +4.0 | 95.3 / 95.8 / +5.2 | - | - | 94.7 / 94.9 / +4.6 | 95.1 / 95.6 / +5.0 |
| tree-err | 93.5 / 94.7 / +3.3 | 96.6 / 96.9 / +6.5 | 88.4 / 88.8 / -1.7 | 74.4 / 74.9 / -15.8 | 93.8 / 94.8 / +3.7 | 96.4 / 97.0 / +6.3 | 93.4 / 94.0 / +3.3 | 96.3 / 97.0 / +6.2 | - | - | 95.3 / 95.5 / +5.1 | 95.6 / 96.0 / +5.5 |
| svm-diff | 95.0 / 95.2 / +4.9 | 96.8 / 97.0 / +6.7 | 95.0 / 95.5 / +4.9 | 59.2 / 59.5 / -30.9 | 95.3 / 95.9 / +5.1 | 96.7 / 97.1 / +6.6 | 94.4 / 95.4 / +4.3 | 95.7 / 96.0 / +5.5 | - | - | 94.5 / 94.5 / +4.4 | 96.1 / 96.2 / +5.9 |
| weightclust | 93.8 / 93.7 / +3.7 | 96.1 / 96.6 / +6.0 | 85.5 / 85.3 / -4.6 | 69.3 / 69.4 / -20.9 | 93.7 / 93.8 / +3.6 | 96.1 / 96.6 / +6.0 | 93.7 / 94.0 / +3.6 | 96.1 / 96.4 / +6.0 | 90.2 / 89.6 / +0.1 | 94.4 / 94.7 / +4.3 | 94.4 / 94.5 / +4.3 | 95.0 / 95.6 / +4.9 |
| coclust | 93.6 / 93.8 / +3.4 | 96.2 / 96.4 / +6.0 | 86.8 / 86.4 / -3.4 | 76.3 / 77.9 / -13.9 | 93.6 / 93.8 / +3.4 | 96.2 / 97.0 / +6.1 | 93.1 / 93.5 / +3.0 | 95.8 / 95.9 / +5.7 | 89.4 / 88.9 / -0.7 | 94.5 / 94.5 / +4.3 | 95.1 / 94.8 / +5.0 | 95.6 / 95.3 / +5.4 |
| ntk | 91.6 / 91.1 / +1.5 | 94.6 / 94.7 / +4.5 | 85.2 / 86.4 / -4.9 | 76.6 / 78.7 / -13.5 | 91.5 / 91.5 / +1.3 | 94.3 / 94.8 / +4.2 | 91.1 / 90.6 / +1.0 | 93.0 / 93.1 / +2.9 | - | - | 88.9 / 89.1 / -1.2 | 90.3 / 90.5 / +0.1 |
| ntk-f (expl.) | 93.0 / 93.4 / +2.9 | 95.7 / 96.0 / +5.5 | 84.6 / 84.7 / -5.5 | 82.7 / 84.9 / -7.4 | 92.9 / 93.5 / +2.8 | 96.2 / 96.6 / +6.1 | 92.8 / 92.5 / +2.6 | 95.7 / 95.8 / +5.6 | - | - | 95.5 / 95.5 / +5.4 | 95.9 / 95.8 / +5.7 |

#### digits2 / cap: final seeds 0-9; cell = test mean / val mean / (test - base test), %; NOT for picking

base 90.64 / 91.59; dp 90.22 / 91.78; serial 90.83 / 91.48

| partition | avg R1 | avg R5 | sum R1 | sum R5 | lam R1 | lam R5 | fisher R1 | fisher R5 | disjoint R1 | disjoint R5 | route R1 | softmix R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 91.8 / 92.8 / +1.2 | 91.6 / 92.9 / +1.0 | 89.6 / 91.3 / -1.1 | 59.9 / 61.3 / -30.7 | 91.7 / 93.1 / +1.1 | 91.7 / 93.0 / +1.1 | 90.7 / 91.6 / +0.1 | 90.6 / 91.4 / +0.0 | - | - | 90.5 / 91.3 / -0.1 | 91.8 / 92.8 / +1.2 |
| kmeans-x | 90.4 / 91.2 / -0.2 | 89.7 / 90.3 / -0.9 | 88.4 / 88.8 / -2.2 | 83.1 / 83.8 / -7.5 | 90.4 / 91.3 / -0.2 | 89.6 / 90.4 / -1.1 | 88.9 / 89.1 / -1.7 | 89.9 / 90.4 / -0.7 | - | - | 93.1 / 94.2 / +2.5 | 93.1 / 94.1 / +2.5 |
| kmeans-h | 90.3 / 91.3 / -0.3 | 90.3 / 91.4 / -0.3 | 85.7 / 86.3 / -4.9 | 82.9 / 83.6 / -7.8 | 90.3 / 91.4 / -0.3 | 88.9 / 90.1 / -1.8 | 88.5 / 88.8 / -2.1 | 88.4 / 89.8 / -2.3 | - | - | 91.1 / 91.3 / +0.4 | 91.3 / 92.2 / +0.6 |
| tree-err | 90.5 / 91.1 / -0.1 | 89.8 / 90.3 / -0.9 | 86.4 / 86.5 / -4.3 | 76.9 / 78.2 / -13.7 | 90.2 / 91.2 / -0.4 | 89.7 / 90.5 / -0.9 | 88.4 / 88.7 / -2.2 | 89.1 / 90.2 / -1.5 | - | - | 91.1 / 91.7 / +0.5 | 91.4 / 91.8 / +0.7 |
| svm-diff | 91.1 / 91.9 / +0.4 | 90.9 / 92.0 / +0.2 | 90.4 / 91.5 / -0.2 | 69.7 / 70.9 / -20.9 | 91.1 / 92.2 / +0.4 | 90.8 / 92.1 / +0.2 | 89.2 / 89.9 / -1.4 | 90.1 / 90.9 / -0.6 | - | - | 90.8 / 91.5 / +0.2 | 91.4 / 91.9 / +0.7 |
| ntk | 90.5 / 91.3 / -0.1 | 89.3 / 90.0 / -1.3 | 88.4 / 88.8 / -2.2 | 82.8 / 83.1 / -7.9 | 90.5 / 91.6 / -0.1 | 89.3 / 90.6 / -1.4 | 89.2 / 90.3 / -1.4 | 87.9 / 88.0 / -2.8 | - | - | 91.3 / 92.8 / +0.7 | 92.1 / 93.3 / +1.4 |
| ntk-f (expl.) | 90.6 / 91.7 / -0.1 | 90.4 / 91.5 / -0.2 | 89.3 / 90.3 / -1.3 | 88.2 / 89.0 / -2.4 | 90.6 / 91.8 / -0.1 | 90.5 / 91.6 / -0.2 | 90.0 / 91.1 / -0.6 | 90.5 / 91.4 / -0.1 | - | - | 91.5 / 92.3 / +0.9 | 91.7 / 92.3 / +1.0 |

## 9. Exploratory runs (not pre-registered; separate result files)

- `ntk-f` partition (label-free NTK): added after the smoke test showed that loss-gradient ntk shards
  are label-pure. Excluded from every H1 pick. Planted / under: recovers the sub-populations (NMI 0.99),
  route 89.3 (vs dp 89.3), merges as poor as kmeans-x (avg R1 82.8).
- E1x, LR grid extended to {0.001, 0.003, 0.01, 0.03, 0.1, 0.3} (reason: in the pre-registered tuning
  most arms chose 0.01, the grid's lower edge: 84, 88, 46 and 84 of 96 arms in planted / under,
  planted / cap, global / under and global / cap). Same tuning seeds, same rules, separate files (`results/e1x_*.jsonl`,
  `logs/e1x_analyze.log`, `logs/e1x_compact.log`). With the wider grid many cap arms move to 0.001,
  that is, val prefers to barely move away from the converged base. Every verdict is unchanged:

| cell | H1.1 (E1x) | H1.2 (E1x) | H1.3 route (E1x) | H1.3 softmix (E1x) |
|---|---|---|---|---|
| planted / under | random\|avg\|R1 -0.44 [-0.71, -0.14] FAILS | kmeans-x\|lam\|R5 vs random -1.44 [-2.42, -0.55] FAILS | +0.37 [-0.18, +0.93] UNCLEAR | +0.37 [-0.18, +0.93] UNCLEAR |
| planted / cap | kmeans-x\|lam\|R5 -0.06 [-0.45, +0.33] FAILS | same vs random -0.18 [-0.36, -0.02] FAILS | +1.01 [+0.37, +1.68] WORKS | +1.01 [+0.37, +1.68] WORKS |
| global / under | random\|avg\|R5 -0.10 [-0.34, +0.13] FAILS | svm-diff\|avg\|R5 vs random -0.45 [-0.65, -0.27] FAILS | -2.01 [-2.70, -1.43] FAILS | -2.08 [-2.44, -1.69] FAILS |
| global / cap | weightclust\|lam\|R5 -0.10 [-0.28, +0.07] FAILS | same vs random +0.02 [-0.20, +0.23] FAILS | -0.01 [-0.25, +0.30] FAILS | +0.06 [-0.16, +0.36] FAILS |
| digits2 / under | tree-err\|avg\|R5 -0.53 [-0.97, -0.08] FAILS | same vs random -0.19 [-0.53, +0.14] FAILS | -1.44 [-2.11, -0.78] FAILS | -0.92 [-1.50, -0.33] FAILS |
| digits2 / cap | random\|lam\|R1 +1.56 [+0.31, +2.75] WORKS (random) | svm-diff\|avg\|R1 vs random -0.94 [-1.69, -0.17] FAILS | +2.75 [+2.03, +3.56] WORKS | +2.78 [+2.00, +3.64] WORKS |

  dp reproduces bit-for-bit between E1 and E1x in all 6 cells, and serial in the 4 cells where its LR
  did not change (same LR, same seeded sampler): a determinism check of the engine.
- E1y, equal-parameter dense model vs routing: section 6.3.

## 10. Deviations from the SPEC and from the guidance (with reasons)

1. Minibatches: the vectorised engine samples each node's batch WITH replacement from its own shard,
   instead of `common.Batches` (epoch permutations). Reason: one batched update for about 1,000 model
   copies at once. It is used for every E1 arm, including dp and serial. Base models use
   `common.train_to_target` / `common.Batches` unchanged.
2. c: as written in the SPEC it equals K-1 = 3, not 1, for identical shard gradients. I report c and
   c_norm = c/(K-1). Spearman correlations are unaffected.
3. `lam` with R = 5: lambda is one scalar per run, fixed for all 5 rounds, chosen on val among 5
   separate trajectories. With R = 1 it is chosen on val after training. In both cases lambda is
   picked per seed on val, so the `lam` arm's val accuracy is optimistically biased (best of 5); its
   test accuracy is not. This bias could favour `lam` in the H1.1 val pick; it was picked in 1 of 6
   cells (digits2 / cap).
4. route and softmix were run with R = 1 only (the SPEC does not say how rounds apply to routing).
5. Partition details not fixed by the SPEC: kmeans-h and tree-err use the last hidden layer;
   svm-diff uses raw x (digits are standardised) with SVC(C = 1, gamma = 'scale'); weightclust's RBF
   bandwidth is 1/median of pairwise squared distances of [incoming weights, bias]; "normalised
   activation" = activation / its mean over train; coclust adds 1e-6 to the activation matrix
   (sklearn needs no zero rows); ntk uses a 2000-example subsample (all of train for digits2).
6. digits2 / cap: no width in {2,...,8} came near 0.82 (width 2: 91.2). The rule picked width 2 anyway.
   With 2 neurons, weightclust, coclust and disjoint (which need >= K neurons) are not applicable.
7. digits2 / under: `train_to_target` checks every 25 steps, so the base model is already at 86 to
   92% val when first checked (target 80%).
8. H1.1 candidates include the random partition (per the guidance). Because the SPEC's wording says
   "some probe partition", I also report a post-hoc probe-only reading (section 6.1); it was not
   pre-registered and passes the mark in no cell.
9. H1.2 compares merges available for random too (avg, sum, lam, fisher); disjoint has no random twin.
10. Fisher merges use 32 extra minibatches per node per merge to estimate the Fisher. They do not
    update weights and are not counted in the equal-examples budget.
11. Router "val agreement" is not defined for random and ntk; for coclust it uses an approximate rule.
12. Added, clearly labelled and kept out of all H1 picks: the `ntk-f` partition, E1x and E1y.
13. LR ties broken by lower val loss. The full LR grid was used for every arm (no shortcut needed).

No bug was found in `common.py`. One note: `train_to_target`'s 25-step check granularity explains
deviation 7.

## 11. Surprises

- Finding the true structure made merging worse. kmeans-x on planted finds the 4 sub-populations
  exactly (NMI 1.00) and has near-orthogonal shard gradients (c_norm about 0), yet its avg R1 merge is
  6.6 points below dp and 6.2 below the random partition (planted / under).
- `sum` (task arithmetic, lambda = 1) was almost never best (2 of 460 val picks), even for orthogonal
  shards.
- The loss-gradient NTK is a label clusterer for BCE (sign of sigmoid(f) - y). The label-free logit
  NTK finds the sub-populations instead.
- c is noisy when the training loss is near zero: in digits2 / cap the random partition has c_norm
  -0.06 (expected about 1), because the mean gradient is dominated by the few misclassified examples.
- softmix equals route whenever the router tree has pure leaves (one-hot a(x)).
- The cap regime is not a clean "82% everywhere" regime: planted [6,6] is bimodal (one seed stuck at
  58%), and digits2 sits at 91%.
- In digits2 / cap, dp makes the base worse (-0.42 test) while plain weight averaging of random-shard
  copies helps (+1.2 over base).

## 12. What I would test next

1. Repair the merge instead of the partition: a RegMean-style merge (layer inputs' Gram matrices)
   for the last layers, or a few full-data steps after the merge, and count how many steps recover dp.
2. Keep one model but use the probe as a sampler: weight dp's minibatches by the tree-err / svm-diff
   strata (curriculum or error upweighting). This keeps gradients IID-like and avoids merging.
3. For routing, compare at equal parameters AND equal compute: learned soft gating trained jointly
   (mixture of experts) vs the post-hoc tree, against a dense model of equal size.
4. Weight averaging as a regulariser (digits2 / cap): compare random-shard averaging with
   stochastic weight averaging of one run and with an output ensemble.
5. Test the first-order H1.4 argument where it should hold: one local step (R large, small LR) and
   predicted vs measured loss change, as in E0c.

## 13. Independent review, round 1 (note added by the lead; the text above is unchanged)
Reviewer's structured verdict: `verify/E1_r1/REVIEW_round1.json`; checks in `verify/E1_r1/`.
Reproduction: seeds 2 and 7 in all 6 cells bit-identical (1104/1104 arm rows, 104/104 partition rows);
verdicts recomputed independently; **no blocking issue; every verdict follows the marks.** Corrections:
- **H1.1, strict reading.** The SPEC says "some PROBE partition". The only WORKS (digits2/cap) is a
  random partition, picked partly because `lam`'s val estimate is the best of 5 lambdas per seed
  (optimistic). The probe-only pick there is svm-diff|avg|R1, +0.86 [-0.31, +1.81]: **UNCLEAR**. So the
  owner's probe claim is FAILS in 5 cells and UNCLEAR in 1. (Random-shard averaging beating dp in that
  cell does not depend on any lambda choice.)
- **E1y is weaker than "3 to 13 points".** Route minus wide: planted/cap -4.01 [-10.45, +0.33] (CI
  includes 0; route wins 4/10); clear only on global (-12.70) and digits2 (-3.14). E1y's LRs sit on grid
  edges and the wide model had more compute. Exploratory.
- **route = softmix** holds exactly only for kmeans-x on planted; elsewhere they agree in 4-7 of 12 tuning
  pairs.
- `lam|R5` used 5 x the training compute of other R5 arms (never decisive for a WORKS).
- The E1x claim about the LR grid edge also holds upwards: dp's 0.3 remains the val pick on
  {0.1, ..., 1.5} in digits2 (`verify/E1_r1/dp_edge.py`).
- Regime departures limit interpretation: digits2 "under" starts near 90% val, digits2 "cap" is width 2
  at 91% val, planted/cap has one stuck seed. The 80%-base premise holds for planted and global only.
