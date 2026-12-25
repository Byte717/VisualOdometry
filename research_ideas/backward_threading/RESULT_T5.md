# RESULT T5: can a loop be trained so that extra passes do no harm?

Group T5, 2026-12-24. SPEC_T5.md. **T5 is exploratory:** its question was chosen after seeing T4 (RESULT_T4cd.md).
The hypothesis HT17 and the pass mark were fixed in SPEC_T5 before any T5 run and are not changed here. Items I added
after seeing results are labelled "post hoc". No literature was searched.

Every result number below is printed by `code/t5_analyze.py` (rerun:
`cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t5_analyze.py --figs`; saved output:
`logs/t5_analyze.log`). Exceptions: exit codes and timings come from the logs named in section 1.
CPU only, Apple M5, on a machine shared with other groups.

## Summary
- **HT17 (primary): no (variant, scheme) passes: 0 of 6.** The prediction ("no; fails on (ii)") holds. Every arm meets
  the hold criterion (i) and fails the extrapolation criterion (ii).
- **The hold is learned.** H (accuracy two passes past K minus accuracy at K, K = 1-3) is +0.00 to +0.91 points in
  the six arms. In T4c it was -56.59 to -61.81. `add` holds by switching its loop off (then it holds the way any
  plain net does); `lin` and `mlp` hold after 2-3 passes.
- **Extrapolation is lost.** P (mean accuracy at T = K over the unseen K = 4, 5, 6) is 29.59 to 33.35% in the six arms.
  T4c had 69.06 (`add`), 96.78 (`lin`), 85.94% (`mlp`). P - P_T4c is -39.05 to -66.12 points, 0 of 10 seeds better
  in every arm.
- **On unseen K the T5 loops score about like a plain net.** T3's 7-layer plain net has P = 28.65%; the T5 arms are
  +0.94 to +4.70 points above it (`lin` and `mlp` reliably, +2.01 to +4.70). Against T3's 5-layer plain net
  (P 30.12%), `add` and `lin` are level and `mlp` is about +3.2 (descriptive reference, not a hypothesis).
- **In-distribution cost (not in the pass mark).** At the T4c recipes, accuracy at K = 3, T = 3 falls from about 100%
  to 93.86-94.33% (`add`), 70.78-84.01% (`lin`) and 58.68-61.53% (`mlp`).
- **The T5 loops settle.** The per-pass change |z_(t+1) - z_t| / |z_t| at t = K + 4 is 4.43e-05 and 7.62e-06 (`add`),
  0.046 and 0.057 (`lin`), 0.013 and 0.010 (`mlp`) for multiT and randT. In T4c it stays at 1.07-1.43.
- **Post hoc: how.** The `add` loop switched its feedback off: alpha went from 1 to -0.038 (multiT) and -0.028 (randT),
  and one pass already gives the answer (acc(3, 1) = 92.8 and 93.7% vs acc(3, 3) = 93.86 and 94.33%). `lin` and `mlp`
  use 2-3 passes for K = 2-3, then their output stays fixed. The T5 nets read K from the one-hot bit: on unseen K, with
  the K bit replaced by the K = 3 bit, the `add` nets output pi^3(s) for 93.9-94.3% of inputs at T = K = 4..8 passes.
  With the real (never-trained) bit, the best single hop count matches only 41.8-45.8% of their outputs (39.1-48.5%
  including the scalarK arms).
- **Post hoc: not under-training.** At 20,000 steps instead of 5,000, `lin` and `mlp` multiT reach 99.59-99.98%
  in distribution, but P stays at 28.83 and 32.65%. (The `lin` randT run collapsed at 20,000 steps; section 4.9.)
- **scalarK (exploratory):** appending K / 8 to the input changes nothing measurable. P is 30.73-33.25%, and the
  paired difference to the one-hot run is -0.52 to +1.00 points.

## 0. Symbols
- Pointer task: n = 6 nodes; pi is a random map from nodes to nodes with no self-loops; s is a start node; K is the
  number of hops; the label is pi^K(s). Input: one-hot rows of pi (36) + one-hot s (6) + one-hot of K - 1 (8 bits,
  Kmax = 8) = 50 numbers; 6 classes. scalarK adds K / 8 as a 51st number.
- Net: `common.MLP` with 5 hidden layers of width 64. Loop at (i, j) = (2, 3): the output z of hidden layer 3 goes back
  into the input of hidden layer 2, and layers 2-3 run again. T = number of passes. u = input of layer 2 in pass 1.
  Feedback for pass t >= 2: `add` u + alpha z (alpha trained, starts at 1); `lin` u + F z (F starts at 0); `mlp`
  u + G2 relu(G1 z + c1) + c2 (G2, c2 start at 0).
- z_t = output of layer 3 after pass t. |.| = Euclidean norm. Per-pass change at pass t = mean over test examples of
  |z_(t+1) - z_t| / |z_t| (examples with |z_t| = 0 excluded and counted).
- acc(K, T) = test accuracy on the K-hop test set (5,000 examples, seed 80,000 + 100 s + K) with T passes.
- **P** = mean of acc(K, K) over K = 4, 5, 6 (unseen in training). **H** = mean over K = 1, 2, 3 of
  acc(K, K + 2) - acc(K, K). D = mean of acc(K, K) over K = 1, 2, 3 (in distribution). All in points (100 x).
- Training schemes (the label is always pi^K(s)); everything else is T4c's:
  - **multiT**: run K + 4 passes; loss = (1/5) x sum over o = 0..4 of the cross-entropy of the read-out after pass
    K + o (layers 4, 5 and the output layer applied to z_(K+o)).
  - **randT**: e drawn uniformly from {0, 1, 2, 3, 4} per training example (generator seed 71,000 + s); the example
    runs K + e passes; loss at the last pass only.
- T4c = the T4c final runs (`results/t4cd_extrap.jsonl`, protocol `final`) of the same variant, recipe and seed.
  P_T4c, H_T4c are their P and H.
- d = per-seed paired difference. CI = 95% percentile bootstrap over the 10 seeds (`common.paired_ci`, one list of
  per-seed values). wins/n = seeds with a value > 0. For H and P alone, the CI is over the per-seed values themselves.
- **Pass mark** (SPEC_T5 section 3, per variant and scheme, seeds 0-9): (i) mean H >= -5 points; (ii) mean P >= the
  SPEC's number for 0.9 x P_T4c: `add` 62.15, `lin` 87.10, `mlp` 77.35. PASS if both. **HT17**: at least one
  (variant, scheme) PASSes.
- b(K, T) = share of K-hop test inputs with pi^T(s) = pi^K(s): what a net that does exactly one hop per pass scores.
- MACs = multiply-accumulates of all linear maps per example. Training MACs = 3 x (forward MACs per training example)
  x 128 x steps.

## 1. Commands, code identities, exit statuses
All Python runs: `cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> [args]`.

| step | command | log | exit |
|---|---|---|---|
| smoke tests (40 steps, seeds 0-1; not analysed) | `t5_run.py unit --smoke`; `t5_run.py check/train ... --smoke` (6 commands) | `logs/t5_smoke_unit.log`, `logs/t5_smoke_runs.log` | 0 each (a first loop under zsh passed the arguments as one word; argparse refused it; rerun under bash) |
| unit checks | `t5_run.py unit` | `logs/t5_unit.log` | 0 |
| full-length check, randT with e = 0 | `t5_run.py check --scheme randT` | `logs/t5_check_randT.log` | 0 |
| full-length check, multiT with weights (1, 0, 0, 0, 0) | `t5_run.py check --scheme multiT` | `logs/t5_check_multiT.log` | 0 |
| randT, then scalarK randT | `t5_run.py train --scheme randT`; `t5_run.py train --scheme randT --scalarK --variants lin,mlp` | `logs/t5_train_randT.log` | 0, 0 |
| multiT, then scalarK multiT | `t5_run.py train --scheme multiT`; `t5_run.py train --scheme multiT --scalarK --variants lin,mlp` | `logs/t5_train_multiT.log` | 0, 0 |
| post hoc: hop counts | `t5_hops.py` (twice: randT nets, then multiT nets) | `logs/t5_hops_a.log`, `logs/t5_hops_b.log` | 0, 0 |
| post hoc: accuracy at T = 1..12 | `t5_posthoc.py curves` | `logs/t5_posthoc_curves.log` | 0 |
| post hoc: 20,000 steps | `t5_posthoc.py long` | `logs/t5_posthoc_long.log` | 0 |
| analysis | `t5_analyze.py --figs` | `logs/t5_analyze.log` (`logs/t5_analyze_draft.log`: first pass, before the post-hoc runs) | 0 |

Code identities (`common.code_identity`, stored in every row):
- `t5_run.py` with everything it imports (tcommon, common, t3_stack, t3_pointer, t3_extrap, t4cd_lib, t4cd_extrap,
  t4cd_extra): `fa561e47dd6d46ee`, all rows of `results/t5_unit.jsonl` (114), `t5_check_randT.jsonl` (1,680),
  `t5_check_multiT.jsonl` (1,680), `t5_randT.jsonl` (2,800), `t5_multiT.jsonl` (2,800) and `t5_posthoc_long.jsonl`
  (4,480; it imports `t5_run`).
- `t5_hops.py`: `bee9a78812c7827f`, `results/t5_hops.jsonl` (2,200 rows). `t5_posthoc.py curves`: `65be580020e4f698`,
  `results/t5_posthoc_curves.jsonl` (900 rows).
- Smoke records `results/t5_smoke_*.jsonl` (older code identities; nets in `results/t5_nets/smoke/`) are not analysed.
- No row has an `error` field. No file of T1-T4 or `../partition_gradient/` was changed. No git command that changes
  anything was run.

Rows: one per (run, K, T) evaluation (`kind = eval`: test accuracy, share of predictions equal to pi^T(s), b(K, T),
MACs), one per (run, K) (`kind = trace`: per-pass change and |z_t|), one per run (`kind = run`: val, path sizes,
training MACs, diverged flag, stacked-vs-frozen check). Every row carries the full configuration and seed.

Files: code `code/t5_run.py`, `code/t5_analyze.py`, `code/t5_hops.py`, `code/t5_posthoc.py`. Nets (git-ignored):
`results/t5_nets/*.pt` (100 nets of the main and scalarK runs). Figures: `figures/t5_acc_heatmaps.png` (data
`figures/t5_acc_heatmaps.csv`), `figures/t5_pchange.png` (data `figures/t5_pchange.csv`). Wall clock of all runs
17:48-18:11 (about 23 minutes).

## 2. Built-in checks (all passed)
Training is stacked, as in T4c: seeds 0-9 in one 10-net stack per (variant, scheme), `t3_stack`, scored with the frozen
`tcommon.Looped` forward. Both schemes use T4c's batch function (stream 70,000 + s) and T4c's per-example pass counts
(masking, as T3/T4c; equal to running each K group with its own T). Only the loss differs.

- **Unit checks** (`t5_run.py unit`, 114 checks, 114 passed), on T4c's trained final nets (seeds 0-9, all 3 variants):
  - the multiT batches equal T4c's batches; the multiT read-out at o = 0 equals T4c's stacked forward bit for bit;
  - with read-out weights (1, 0, 0, 0, 0), the multiT loss and every gradient equal T4c's loss and gradient bit for bit;
    with weights 1/5 each, the loss differs (first `add` net: 12.00 vs below 0.00001 for T4c's loss);
  - read-outs o = 1..4 equal the stacked forward at T = K + o bit for bit (36 of 36), and the frozen forward run per
    K group within 1.14e-05;
  - randT with e = 0 gives T4c's batches (200 of 200 steps) and T4c's loss bit for bit; drawing e leaves X and y equal
    to T4c's (200 of 200), so the data stream is untouched; e is in {0..4} and about uniform; a seed's e does not
    depend on the other nets in the stack;
  - scalarK inputs are T4c's inputs plus a K / 8 column; the recipes read from T4c's rows equal SPEC_T5's.
- **Full-length reproduction of T4c** (seeds 0-9, same 10-net stacks):
  - randT with e forced to 0 for every example: **10 of 10 seeds bit-equal to T4c** for each of `add`, `lin`, `mlp`, in
    val K = 1-3, every recorded test (K, T) (K = 1..8; T = K - 1, K, K + 1, K + 2, K + 4) and every per-pass trace.
  - multiT with read-out weights (1, 0, 0, 0, 0): **10 of 10 seeds bit-equal to T4c** for each variant, same fields.
  - So the T5 code differs from T4c only in the loss.
- **Stacked vs frozen forward** at every checkpoint (64 val examples per K, at T = K and up to T = K + 4): max
  |difference| = 0 in every run.
- **Post-hoc reload checks**: each saved net reproduces its recorded acc(K, T) exactly (hops: 100 of 100 nets;
  curves: 100 of 100). The 5,000-step checkpoint of each 20,000-step run equals the main T5 run bit for bit in every
  (K, T) (10 of 10 seeds, all 4 arms).

## 3. Pre-registered pass mark (primary; seeds 0-9; recipes as T4c)
Recipes (T4c picks, fixed in SPEC_T5): `add` SGD 0.01 / 20,000 steps; `lin` SGD 0.03 / 5,000; `mlp` SGD 0.01 / 5,000
(momentum 0.9, batch 128, no schedule).

| variant | scheme | H, mean [CI] wins/n | (i) H >= -5 | H - H_T4c | P %, mean [CI] | (ii) P >= | P - P_T4c, mean [CI] wins/n | mark |
|---|---|---|---|---|---|---|---|---|
| `add` | multiT | +0.00 [-0.00, +0.01] 6/10 | met | +61.81 [+61.04, +62.50] 10/10 | 30.01 [28.80, 31.19] | 62.15: no | -39.05 [-41.44, -36.57] 0/10 | **FAIL** |
| `lin` | multiT | +0.28 [+0.16, +0.41] 10/10 | met | +56.87 [+56.66, +57.09] 10/10 | 30.66 [29.76, 31.85] | 87.10: no | -66.12 [-67.36, -64.46] 0/10 | **FAIL** |
| `mlp` | multiT | +0.88 [+0.73, +1.04] 10/10 | met | +58.27 [+58.06, +58.51] 10/10 | 33.26 [31.94, 34.63] | 77.35: no | -52.68 [-54.61, -50.92] 0/10 | **FAIL** |
| `add` | randT | +0.01 [-0.00, +0.03] 5/10 | met | +61.82 [+61.05, +62.50] 10/10 | 29.59 [28.46, 30.67] | 62.15: no | -39.46 [-42.17, -36.84] 0/10 | **FAIL** |
| `lin` | randT | +0.42 [+0.19, +0.59] 9/10 | met | +57.01 [+56.67, +57.32] 10/10 | 30.84 [29.98, 31.71] | 87.10: no | -65.94 [-66.97, -64.92] 0/10 | **FAIL** |
| `mlp` | randT | +0.91 [+0.71, +1.11] 10/10 | met | +58.29 [+57.90, +58.67] 10/10 | 33.35 [31.72, 35.03] | 77.35: no | -52.58 [-54.86, -50.43] 0/10 | **FAIL** |

- **HT17: NO** (0 of 6 PASS). Prediction: no, failing on (ii). It holds as stated.
- T4c references recomputed from the records: P_T4c 69.06, 96.78, 85.94; H_T4c -61.81, -56.59, -57.38.
- The exact 0.9 x P_T4c is 62.1498, 87.1008, 77.3436. Every P is more than 32 points below either form of the
  threshold, so the rounding has no effect.
- Per SPEC_T5 section 3, T5 stops here: no further variant was tried. (The post-hoc 20,000-step runs in 4.9 use the same
  variants and cannot change HT17.)

## 4. Exploratory items (labelled)
### 4.1 acc(K, T) (mean over seeds; T = K - 1, K, K + 1, K + 2, K + 3, K + 4; see `figures/t5_acc_heatmaps.png`)
| arm | K = 2 | K = 3 | K = 5 | K = 6 |
|---|---|---|---|---|
| `add` T4c | 0.00 / 100.00 / 0.00 / 39.19 / - / 41.97 | 0.00 / 100.00 / 1.87 / 39.32 / - / 44.45 | 9.88 / 69.98 / 15.95 / 37.89 / - / 41.11 | 12.89 / 61.62 / 13.28 / 35.94 / - / 37.69 |
| `add` multiT | 98.98 / 99.40 / 99.40 / 99.41 / 99.41 / 99.41 | 93.77 / 93.86 / 93.88 / 93.88 / 93.87 / 93.88 | 43.43 / 43.43 / 43.44 / 43.43 / 43.43 / 43.43 | 25.06 / 25.06 / 25.07 / 25.07 / 25.07 / 25.07 |
| `add` randT | 99.16 / 99.36 / 99.37 / 99.37 / 99.37 / 99.37 | 94.32 / 94.33 / 94.34 / 94.34 / 94.34 / 94.34 | 43.86 (all six) | 24.00 (all six) |
| `lin` T4c | 0.00 / 100.00 / 0.00 / 45.37 / - / 59.06 | 0.00 / 100.00 / 0.05 / 48.84 / - / 62.48 | 0.84 / 96.68 / 1.40 / 48.44 / - / 60.62 | 1.33 / 95.68 / 1.54 / 48.73 / - / 61.22 |
| `lin` multiT | 66.34 / 98.30 / 98.52 / 98.70 / 98.71 / 98.76 | 75.50 / 84.01 / 84.26 / 84.37 / 84.53 / 84.88 | 44.13-44.31 | 28.24-28.32 |
| `lin` randT | 69.29 / 95.71 / 95.87 / 96.47 / 96.44 / 96.58 | 68.31 / 70.78 / 71.00 / 71.40 / 71.49 / 71.62 | 44.06-44.28 | 27.90-28.10 |
| `mlp` T4c | 0.00 / 99.97 / 0.00 / 44.26 / - / 56.71 | 0.01 / 99.89 / 0.33 / 47.36 / - / 59.70 | 4.62 / 84.99 / 6.21 / 45.59 / - / 52.94 | 5.27 / 83.30 / 5.12 / 45.96 / - / 53.76 |
| `mlp` multiT | 57.94 / 93.68 / 96.07 / 96.10 / 96.04 / 95.90 | 56.14 / 61.53 / 61.38 / 61.64 / 61.61 / 61.78 | 42.46-42.68 | 29.74-29.81 |
| `mlp` randT | 60.11 / 92.02 / 94.31 / 94.38 / 94.33 / 94.18 | 54.40 / 58.68 / 58.61 / 58.68 / 58.77 / 58.81 | 42.84-42.94 | 29.64-29.72 |
("-": T4c did not record T = K + 3. A range: all six T values lie in it. Every K = 1-8 is in `logs/t5_analyze.log`.)
- On unseen K, every T5 arm's acc(K, K + o) - acc(K, K), o = 1..4, is within 0.17 points of 0 (mean over K 4-6 and
  over K 7-8). Extra passes do no harm there either, but the level is low.
- Accuracy at T = K, K = 4..8 (%): `add` multiT 21.53 / 43.43 / 25.06 / 41.14 / 22.32; `lin` multiT 19.52 / 44.17 /
  28.31 / 38.11 / 24.12; `mlp` multiT 27.48 / 42.49 / 29.81 / 36.93 / 28.46. The randT rows are within 2.5 points of
  these. Every per-K difference to T4c at K = 4..8 is negative with 0 of 10 seeds better (-20.40 to -78.46 points).
- The odd-even pattern (K = 5 and 7 higher) is like T3's plain nets (13.05 / 45.10 / 27.81% at K = 4 / 5 / 6).

### 4.2 Per-pass change (descriptive, as SPEC; see `figures/t5_pchange.png`)
Mean over test examples, then seeds; summarised over K = 1-8:
| arm | before pass K (t < K) | t = K..K + 4 | at t = K + 4 |
|---|---|---|---|
| `add` T4c / multiT / randT | 1.14 / 0.0212 / 0.0165 | 1.09 / 0.00288 / 0.00198 | 1.07 / 4.43e-05 / 7.62e-06 |
| `lin` T4c / multiT / randT | 1.5 / 0.321 / 0.311 | 1.43 / 0.0941 / 0.105 | 1.43 / 0.046 / 0.0569 |
| `mlp` T4c / multiT / randT | 1.22 / 0.17 / 0.155 | 1.17 / 0.0388 / 0.0328 | 1.16 / 0.0132 / 0.0101 |
- The T5 loops' per-pass change falls at almost every pass. On the K = 6 set, the factor from one pass to the next is
  2.69-5.80 (`add` multiT) and 2.18-8.39 (`add` randT), reaching 8.14e-07 and 6.87e-08 at t = 10; 1.09-1.71 and
  0.97-1.60 (`lin`); 1.23-2.06 and 1.25-2.21 (`mlp`). T4c's factors are 0.92-1.09: no fall. After pass K, T4c's
  per-pass change stays between 0.90 and 1.66.
- The T5 per-pass trace is nearly the same for every K (for example `lin` multiT at t = 1: 0.625-0.708 for K = 2..8).
- Mean |z_t| on the K = 6 set, t = 1 and t = 11: `add` multiT 9.21 and 9.28; `lin` multiT 2.44 and 2.59; `mlp`
  multiT 5.16 and 5.59 (T4c: 7.06 and 9.56; 4.17 and 6.16; 5.35 and 8.78). No loop grows without bound.
- Excluded (example, pass) pairs with |z_t| = 0: 7 (`lin` randT) and 168 (`lin` scalarK-randT), of 3,400,000 per arm;
  0 in the other arms.

### 4.3 In-distribution accuracy (descriptive, not in the pass mark)
D = mean of acc(K, K) over K = 1-3. T4c: 100.00 (`add`, `lin`), 99.96 (`mlp`).
| arm | D | D - D_T4c | at K = 3 only |
|---|---|---|---|
| `add` multiT / randT | 97.73 / 97.87 | -2.27 [-2.71, -1.97] / -2.13 [-2.66, -1.70] | -6.14 / -5.67 |
| `lin` multiT / randT | 93.99 / 88.58 | -6.01 [-7.19, -5.01] / -11.42 [-12.55, -10.29] | -15.99 / -29.22 |
| `mlp` multiT / randT | 84.93 / 83.33 | -15.03 [-15.96, -14.13] / -16.63 [-17.44, -15.93] | -38.37 / -41.21 |
All 0 of 10 seeds better. So at T4c's recipes the T5 loss also costs in-distribution accuracy. H does not see this,
because it compares two pass counts of the same net.

### 4.4 Reference: T3's plain net (descriptive; not rerun; not a hypothesis)
T3's `ex-plain-param` finals (plain MLP, 7 hidden layers, 28,614 parameters, SGD 0.03 / 20,000; same seeds, same test
sets): P = 28.65 +- 1.24. Arm - plain-param, P: `add` +1.36 [-0.10, +2.85] (multiT), +0.94 [-0.57, +2.51] (randT);
`lin` +2.01 [+0.68, +3.32], +2.18 [+1.04, +3.29]; `mlp` +4.61 [+3.05, +6.07], +4.70 [+2.87, +6.40]. The T5 loops
extrapolate about as badly as a plain net. T4c's loops are +40.40 (`add`), +68.13 (`lin`) and +57.28 (`mlp`) over the
same net.

### 4.5 Post hoc: does the loop still compute one hop per pass? (`t5_posthoc.py curves`; saved nets)
acc(K, T = 1) (one pass), K = 1..8, mean over seeds, %:
| arm | K=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| `add` T4c (from `t4cd_hops.jsonl`) | 100.0 | 0.0 | 35.6 | 25.5 | 49.1 | 4.9 | 62.3 | 0.5 |
| `add` multiT | 99.9 | 99.0 | 92.8 | 21.8 | 43.3 | 25.0 | 41.2 | 22.2 |
| `add` randT | 99.9 | 99.2 | 93.7 | 21.0 | 43.8 | 24.0 | 42.2 | 21.3 |
| `lin` multiT | 99.7 | 66.3 | 55.4 | 25.2 | 34.8 | 28.7 | 30.0 | 27.9 |
| `mlp` multiT | 99.6 | 57.9 | 44.4 | 27.8 | 41.2 | 24.7 | 40.3 | 22.6 |
(`lin` and `mlp` randT are within 3 points of their multiT rows.)
- `add`: one pass gives almost the final answer; 94.7% (multiT) and 95.6% (randT) of predictions at T = 1 equal those at
  T = 12. Its alpha went from 1 to -0.038 +- 0.041 (multiT) and -0.028 +- 0.034 (randT) (T4c: 0.714). The `add` loop
  switched its feedback off and acts as a plain 5-layer net.
- `lin` and `mlp`: accuracy at K = 2 and 3 rises over the first 2-3 passes, then stays flat to T = 12 (for example
  `lin` multiT K = 3: 55.4, 75.5, 84.0, 84.3, ... 84.9). 95.3-96.3% of predictions at T = K equal those at T = 12 (95.2 with scalarK).
  Their paths did not switch off (|F|_F 7.16 and 7.10 vs T4c 6.59; |G2|_F 4.26 and 4.22 vs 4.58).
- On the K = 1-3 test sets at T = K + 1, only 0.8-7.7% of T5 predictions equal pi^(K+1)(s) (8.1 with scalarK) (T4c: 96.8-99.9%, from
  RESULT_T4cd 4.5). So the T5 loops do not hop once per pass after pass K.

### 4.6 Post hoc: does the net read K from the one-hot bit? (`t5_hops.py`; saved nets; unseen K = 4..8 at T = K)
Shares of test inputs whose prediction equals pi^h(s), %, mean over K 4-8 and seeds:
| arm | = pi^K(s) (acc) | best single h | on none of pi^1..12(s) | K bit set to K = 3: = pi^3(s) | acc at K = 3 (in distribution) |
|---|---|---|---|---|---|
| `add` multiT / randT | 30.70 / 30.48 | 44.3 / 45.7 | 8.1 / 8.2 | 93.9 / 94.3 | 93.86 / 94.33 |
| `lin` multiT / randT | 30.84 / 31.30 | 45.8 / 44.3 | 8.1 / 9.4 | 84.8 / 71.5 | 84.01 / 70.78 |
| `mlp` multiT / randT | 33.04 / 33.22 | 42.2 / 41.8 | 7.4 / 7.8 | 61.9 / 58.5 | 61.53 / 58.68 |
- With the K bit set to the K = 3 bit, each net outputs pi^3(s) about as often as it is right on K = 3 itself. So these
  nets take the hop count from the K bit. With the real K bit (never on in training), no single hop count describes
  their output. Because of cycles, pi^h(s) coincides for many h, so the shares for different h overlap.
- Contrast (from the T4cd review, `verify/T4cd_r1/REVIEW.md` item 5.1): T4c's nets ignore the K bit on trained values.
- This supports the SPEC's reason for the prediction ("to stop after K hops the loop has to read K ... for unseen K
  the stopping rule is untrained"). It is a post-hoc test on the same nets, not a pre-registered one.

### 4.7 Exploratory (SPEC section 4): scalarK, K / 8 appended (`lin`, `mlp`; seeds 0-9)
The base net has 51 inputs, so its init differs from T4c's. Its reference is the same variant and scheme without the
scalar (paired by seed; same stream).
| arm | H | P | scalarK - one-hot: H | scalarK - one-hot: P |
|---|---|---|---|---|
| `lin` scalarK-multiT | +0.40 [+0.20, +0.60] 9/10 | 30.73 [29.70, 31.90] | +0.12 [-0.12, +0.38] 6/10 | +0.07 [-1.47, +1.41] 6/10 |
| `mlp` scalarK-multiT | +0.90 [+0.69, +1.11] 10/10 | 33.25 [31.88, 34.70] | +0.02 [-0.17, +0.24] 4/10 | -0.02 [-1.65, +1.63] 6/10 |
| `lin` scalarK-randT | +0.55 [+0.38, +0.75] 10/10 | 31.84 [31.05, 32.70] | +0.13 [-0.16, +0.44] 6/10 | +1.00 [+0.03, +1.95] 7/10 |
| `mlp` scalarK-randT | +1.01 [+0.80, +1.19] 10/10 | 32.84 [31.80, 33.84] | +0.10 [-0.19, +0.37] 5/10 | -0.52 [-2.45, +1.22] 5/10 |
- Descriptively, all four meet the numeric threshold (i) and none meets (ii) (not a pass mark; the net is not T4c's).
- The scalar does not give a count-down past K = 3 here. The `lin` randT +1.00 is the only CI above 0, and it is small.

### 4.8 Exploratory: K bit zeroed on unseen K
P with the one-hot K bit set to 0 (scalar kept for scalarK) minus P: -0.34 to +0.87 points with CIs that include 0,
except `mlp` scalarK-multiT +1.42 [+0.53, +2.28] and scalarK-randT +2.05 [+1.49, +2.71]. Zeroing is itself an input
never seen in training.

### 4.9 Post hoc: is the loss of P under-training? `lin` and `mlp` at 20,000 steps (same optimiser and lr)
Decided after seeing the results. It cannot change HT17. Seeds 0-9; 5,000-step checkpoint bit-equal to the main runs.
| arm (20,000 steps) | D (K 1-3) | H | P | P - P_T4c | P(20,000) - P(5,000) |
|---|---|---|---|---|---|
| `lin` multiT | 99.59 | +0.05 [+0.00, +0.15] | 28.83 [27.70, 30.13] | -67.95 [-69.25, -66.23] 0/10 | -1.84 [-2.42, -1.24] |
| `mlp` multiT | 99.98 | +0.01 [+0.00, +0.03] | 32.65 [30.79, 34.77] | -53.29 [-55.57, -51.05] 0/10 | -0.62 [-2.00, +0.98] |
| `mlp` randT | 97.42 | +0.26 [+0.01, +0.72] | 30.86 [29.36, 32.57] | -55.07 [-56.98, -53.23] 0/10 | -2.49 [-3.75, -1.27] |
| `lin` randT | 17.39 | +0.00 | 17.07 | -79.71 | -13.76 |
- With more training the loops fit K = 1-3 almost fully and still hold, but P does not rise (it falls by 0.6-2.5
  points). So the failure of (ii) is not explained by too few steps.
- `lin` randT at SGD 0.03 became unstable after 5,000 steps: 5 of 10 seeds diverged (non-finite loss; scored at the
  majority rate). The other 5 end at val 16.52-22.25% (majority-class rate of the test sets 17.30-17.54%) with |F|_F 62-124; their training loss
  in the log is about 1.79 = ln 6, the loss of a uniform guess. Its row says nothing about the question.

## 5. Costs (parameters; inference MACs per example; training MACs per final run)
| arm | parameters | inference MACs per example | training MACs per example | training MACs per run |
|---|---|---|---|---|
| `add` multiT / randT | 20,295 | 19,968 at T = 1, + 8,192 per extra pass (44,544 at T = 4; 60,928 at T = 6) | 95,232 / 44,543 | 7.314e11 / 3.421e11 |
| `lin` multiT / randT | 24,390 | 19,968 + 12,288 per extra pass (56,832; 81,408) | 115,712 / 56,832 | 2.222e11 / 1.091e11 |
| `mlp` multiT / randT | 28,614 | 19,968 + 16,384 per extra pass (69,120; 101,888) | 136,192 / 69,121 | 2.615e11 / 1.327e11 |
| `lin` scalarK multiT / randT | 24,454 | 20,032 + 12,288 per extra pass | 115,776 / 56,896 | 2.223e11 / 1.092e11 |
| `mlp` scalarK multiT / randT | 28,678 | 20,032 + 16,384 per extra pass | 136,256 / 69,185 | 2.616e11 / 1.328e11 |
| T4c (reference; same architectures) | as above | as above | `add` 28,160; `lin` 32,256; `mlp` 36,352 | 2.163e11 / 6.193e10 / 6.980e10 |
- Inference cost per pass is the same as T4c's (same nets). Training MACs per example: multiT = K + 4 passes plus 5
  read-outs (layers 4, 5 and output, 8,576 MACs each), mean over K = 1-3; randT = the realised mean of K + e passes
  (3.9996-3.9998). The stacked code computes the largest pass count of the batch for every example and masks the rest,
  as in T4c, so its real compute is higher.
- Post-hoc 20,000-step runs: 8.887e11 (`lin` multiT), 1.046e12 (`mlp` multiT), 4.365e11 (`lin` randT), 5.308e11 (`mlp`
  randT) per run. Training time per 10-net stack: 22-143 s (main runs; run rows), 88-189 s including evaluation
  (20,000-step runs; from the log).
- A T5 net gives the same answer at any T >= K (4.1), so extra passes are pure cost: T = K + 4 uses 1.42-4.28 times the
  MACs of T = K (more for small K), for no change in accuracy.

## 6. Divergences and failures
- Main and scalarK runs: 0 of 100 runs diverged. Checks: 0 of 60. No non-finite test logit in any (K, T) cell, no
  non-finite trace.
- Post hoc 20,000 steps: `lin` randT 5 of 10 diverged (the other 5 collapsed; 4.9); the other 3 arms 0 of 30.
- Rows with an `error` field: 0. Process failures: none (the zsh argument slip in section 1 happened before Python
  parsed its arguments).

## 7. Deviations from the SPEC, with reasons
1. **Stacked training**, as T4c (10-net stacks of seeds 0-9, `t3_stack`). Verified bit-exact against T4c (section 2).
   Per the T4cd review, single-seed P is rounding-sensitive (up to 6.8 points for `add` between faithful
   implementations); the T5 differences are 39-66 points, so this does not matter here.
2. **"Run in K groups"**: as in T3/T4c, examples of different K share a batch with per-example pass counts (masking).
   This equals running each K group with its own T (unit check: within 1.14e-05 of the frozen grouped forward).
3. **multiT read-outs** use the free-running z_t of each pass (not a frozen z). The read-out for offset o is z after
   pass K + o. Loss = 0.2 x sum of the 5 per-read-out mean cross-entropies (float 0.2), i.e. the mean over the 5
   read-outs of each example, then over examples.
4. **T = K - 1 for K = 1** (zero passes) is not defined; it is skipped, as in T4c.
5. **Thresholds**: the SPEC's rounded numbers (62.15, 87.10, 77.35) were used. The exact 0.9 x P_T4c values differ by
   at most 0.006; no P is near either.
6. **CIs for H and P alone**: `common.paired_ci` applied to the list of per-seed values (one list, as instructed).
   H - H_T4c and P - P_T4c are paired by seed.
7. **Records**: besides the (run, K, T) rows, one trace row per (run, K) and one summary row per run, for fields that
   are not per T. The per-pass change runs to t = K + 4 on the K-hop test set, as T4c.
8. **scalarK reference**: the same variant and scheme without the scalar (paired by seed); its init differs.
9. **T4c's pick under another implementation**: the T4cd review found that an unstacked rerun would pick Adam 0.003
   for `add` and `mlp`. SPEC_T5 fixes the recorded picks, so T5 uses them. T5 was not run at the alternative recipes.
10. **Post-hoc additions** (labelled; decided after seeing the results): 4.5, 4.6, 4.9. SPEC_T5 says "if nothing
    passes, T5 stops there: no further variants are tried". No other variant was tried. The 20,000-step runs are the
    same variants with more steps, run as a diagnostic of the failure, not as a rescue; HT17 is decided by section 3.
11. **Process count**: at most 2 Python processes of mine at a time, with one possible exception: right after launching
    the multiT lane, a read-only analysis command (seconds, JSONL only) may have overlapped with the last seconds of
    the randT lane.

## 8. What I could not do, cut, or did not test
- Nothing was cut. scalarK ran in full. Total wall clock of runs about 23 minutes.
- No recipe search (SPEC). In particular, T5 was not run at T4c's other near-tied recipes, at which T4c extrapolated
  better (for example `add` Adam 0.003 / 20,000, P_T4c 93.44).
- Not tested: other ways to tell the loop when to stop, for example K only as a scalar without the one-hot, a
  learned halting output, or a curriculum that grows K. Whether any loop can both hold and extrapolate here is open.
- "The T5 net reads K from the one-hot bit and the unseen bit gives no stopping rule" (4.6) is supported by a
  post-hoc probe on the same nets. I did not test it with a pre-registered experiment.
- The per-pass change of `lin` and `mlp` falls but is still 0.01-0.06 at t = K + 4; I did not run passes far beyond
  T = 12, so convergence to an exact fixed point is not shown.
- As in T4c, almost all (pi, s) inputs were seen in training. "Extrapolation" means more hops with a never-trained
  K bit, not new graphs.

## Review notes added by the orchestrator (round 1, `verify/T5_r1/REVIEW.md`; no blocking issues)
The reviewer recomputed 885 numbers (0 mismatches), reran 6,720 of 6,720 rows bit for bit, and an independent
unstacked reimplementation gave FAIL in all 6 arms (seed-mean P within 0.4 points of the builder's). The
orchestrator recomputed `lin` multiT P = 30.66% from `results/t5_multiT.jsonl`. Notes applied above (ranges that
included the scalarK arms; the plain-net comparison; how `add` holds). Further notes:
- **HT17 = NO does not depend on the T4c recipe pick.** At T4c's best-extrapolating recipes (Adam 0.003 / 20,000 for
  `add`, `lin`, `mlp`; Adam 0.003 / 5,000 for `mlp`), which include the picks an unstacked T4c run makes (T4cd review
  B1), the T5 schemes still give P 27.7-31.4% (in-distribution 92-99%), against thresholds of 84-89 at those recipes.
- **A K-bit swap on the trained K = 1-3 sets** at T = K: T5 nets follow the swapped bit for 75.5-97.8% of inputs, T4c
  nets for 12%. This supports section 4.6 without using an input never seen in training. In all 130 nets (100 T5,
  30 T4c) the layer-1 K-bit columns for K = 4-8 are still at their initial values.
- The post-hoc 20,000-step runs are a new recipe and go beyond the SPEC's stop rule; they are diagnostics and cannot
  change HT17. Their rows carry `t5_run.py`'s code identity, not `t5_posthoc.py`'s (which set the steps); that
  script is unchanged since.
- Small: training MACs per example in the table are seed 0's; "training time 22-143 s" includes the scalarK runs; in
  `t5_posthoc_long.jsonl` the stacked-vs-frozen check cannot be computed for the `lin` randT 20,000-step stack (10 of
  80 rows NaN from diverged nets).
