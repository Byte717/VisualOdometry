# RESULT T4cd: which backward path extrapolates on pointer chasing (T4c), and a harder pointer task (T4d)

Group T4cd, 2026-12-24. SPEC_T4.md sections T4c and T4d. **Everything in T4 is exploratory:** the questions were
chosen after seeing T1-T3. The hypotheses and marks were fixed in SPEC_T4.md before any T4 run and are not changed
here. Items added by me after seeing results are labelled "post hoc".

Every result number below is printed by `code/t4cd_analyze.py` (rerun:
`cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t4cd_analyze.py --figs`; saved output:
`logs/t4cd_analyze.log`). Exceptions: exit codes and timings come from the logs named in section 1.
CPU only, Apple M5, on a machine shared with other groups.

## Summary
- **HT14 (primary T4c): input injection is needed to extrapolate.** `add` - `rep`, mean test accuracy over the
  unseen K = 4, 5, 6: **+49.47 [+46.86, +51.92] 10/10, WORKS** (prediction WORKS). `rep` stays near the majority-class
  rate on every unseen K (18.1-20.9% vs 17.3-17.5%); `add` reaches 69.06%.
- **HT15 (the owner's variation): new layers on the backward path.** `mlp` - `add` **+16.88 [+13.99, +20.02]
  10/10, WORKS**; `lin` - `add` **+27.72 [+25.37, +30.08] 10/10, WORKS** (no direction predicted). `lin` is the best
  variant at its picked recipe (96.78% over K = 4-6).
- **The ranking among the injected variants depends on the training recipe.** At one shared recipe (T3's, robustness
  table) both HT15 differences still WORK (+32.39, +23.85), but `mlp` - `lin` changes sign (-10.84 at the picks,
  +8.54 at the shared recipe). Post hoc, I trained every recipe whose val score is within 50 of 18,000 answers of
  the pick: val at K <= 3 is at or near 100% for most of them, yet the K = 4-6 accuracy ranges from 62.48 to 93.44%
  (`add`), 68.34 to 97.63% (`lin`) and 85.94 to 98.46% (`mlp`). Over all pairs of near-tied recipes, HT14 WORKS in
  15 of 15, `mlp` - `add` in 30 of 35 and `lin` - `add` in 25 of 35 (the rest FAILS or UNCLEAR).
- **HT16 (overthinking): FAILS for every variant, as predicted.** Two passes more than the number of hops lower
  accuracy by 56.59 (`lin`) to 71.65 (`rep`) points (mean over K = 1-3). One pass more drops it to 0.0-1.9% for the
  injected loops (`rep` 0.5-12.2%).
- **Post hoc: why.** The trained `lin` and `mlp` loops compute one hop per pass and ignore the K input: their output
  after T passes equals pi^T(s) for about 95-100% (`lin`) and 82-99% (`mlp`) of inputs at every T from 1 to 12
  (mean over the 8 test sets). With
  T = K + 2 their accuracy (43.41%, 42.57%) is the rate at which pi^(K+2)(s) happens to equal pi^K(s) (43.66%).
- The per-pass change |z_(t+1) - z_t| / |z_t| does not fall toward 0: it stays between about 1.0 and 1.7 for `add`,
  `lin` and `mlp` at every pass up to t = K + 4. For `rep` it falls to about 0.8 while |z| grows from about 10 to 192.
  No loop settles to a fixed point.
- **T4d (secondary): n = 8, K = 6, no K input.** Best loop picked on val: `mlp` (2, 3), T = 6. Best loop - `plain-param`
  (7 hidden layers, equal parameters): **+1.41 [+0.68, +2.09] 9/10, WORKS** (prediction WORKS); fresh seeds 10-19
  (post hoc) +1.49, WORKS. But every arm sits near 58-60% test accuracy, and against the 5-layer plain net the loop's
  lead is +0.83 [-0.41, +1.86], UNCLEAR. Nearly every pick is at the grid edge (Adam 0.003, 20,000 steps); at 80,000
  steps (post hoc) all arms gain about 6 points, the loop stays ahead of `plain-param` (+1.08, WORKS) and level with
  the 5-layer net (+0.28, UNCLEAR). The loop uses 3.5 times the MACs of `plain-param`.

## 0. Symbols
- Pointer task: n nodes; pi is a random map from nodes to nodes with no self-loops; s is a start node; K is the
  number of hops; the label is pi^K(s). T4c: n = 6, input = one-hot rows of pi (36) + one-hot s (6) + one-hot of
  K - 1 (8) = 50 numbers, 6 classes. T4d: n = 8, K = 6, input = 64 + 8 = 72 numbers, 8 classes, no K input.
- Net: `common.MLP` with 5 hidden layers of width 64. Thread (i, j) = (2, 3): the output z of hidden layer 3 goes
  back into the input of hidden layer 2, and layers 2-3 run again; T = number of passes. u = input of layer 2 in pass
  1. Feedback into layer 2 for pass t >= 2: `rep` z; `add` u + alpha z (alpha trained, starts at 1); `lin` u + F z
  (F starts at 0); `mlp` u + G2 relu(G1 z + c1) + c2 (G2, c2 start at 0). p = path layers (0, 0, 1, 2).
- z_t = output of layer 3 after pass t. |.| = Euclidean norm. Per-pass change at pass t: the mean over test
  examples of |z_(t+1) - z_t| / |z_t|.
- T4c: the loop runs T = K passes for an example with K hops (c = 0). acc(K, T) = test accuracy on the K-hop test set
  with T passes. **P (primary metric, per seed) = mean of acc(K, K) over K = 4, 5, 6.**
- b(K, T) = share of K-hop test inputs with pi^T(s) = pi^K(s): the accuracy of a net that does exactly one hop per
  pass and runs T passes.
- d = per-seed paired difference in accuracy points, 100 x (first arm - second arm). Pairs share the seed, hence the
  init seed, the data and the training stream. CI = 95% percentile bootstrap over seeds (`common.paired_ci`).
  wins/n = seeds with d > 0.
- Marks: WORKS if mean d >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise. For HT16 I also give,
  as a descriptive extra fixed before the runs, "falls" if the mean drop >= 0.5 and the drop's CI lower end > 0.
- "x of 18,000" (T4c) or "x of 15,000" (T4d): correct val answers summed over the 3 tuning seeds. Picks use these
  exact counts (equal to the mean-val rule without float ties).
- Recipe = optimiser, lr and steps from T3's grid: SGD (momentum 0.9) lr 0.01, 0.03, 0.1 and Adam lr 0.001, 0.003,
  times 5,000 or 20,000 steps; batch 128.
- `plain_dN` = plain MLP with N hidden layers of width 64. `plain-same` 5 layers; `plain-param` 5 + round(path
  parameters / (64^2 + 64)) layers; `plain-flop` 5 + (T - 1)(j - i + 1 + p) layers (exact MAC match for i = 2).
- MACs = multiply-accumulates of all linear maps per example. Training MACs = 3 x MACs x batch x steps (for T4c
  loops, MACs = mean over the training K = 1-3, as in T3).

## 1. Commands, code identities, exit statuses
All Python runs: `cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> [args]`.

| step | command | log | exit |
|---|---|---|---|
| T4c smoke test (tiny grid, not analysed) | `t4cd_extrap.py stage2 --smoke --rec t4cd_smoke_extrap`, then `final` | `logs/t4cd_smoke_extrap.log` | 0, 0 |
| T4d smoke test (not analysed) | `t4cd_hard.py s2loop`, `pick`, `s2plain --depths auto`, `final --which loops/plain`, all `--smoke --rec t4cd_smoke_hard` | `logs/t4cd_smoke_hard.log` | 0 for each step (my first shell loop passed "s2plain --depths auto" as one word; argparse refused it and the loop stopped; rerun with bash) |
| T4c built-in check | `t4cd_extrap.py check` | `logs/t4cd_check.log` | 0 |
| T4c stage 2, picks, finals, robustness | `t4cd_extrap.py all` | `logs/t4cd_extrap_all.log` | 0 |
| T4d stage 2, loops rep and add; plain_d5 | `t4cd_hard.py s2loop --variants rep,add`; `t4cd_hard.py s2plain --depths 5` | `logs/t4cd_hard_laneB1.log` | 0, 0 |
| T4d stage 2, loops lin and mlp | `t4cd_hard.py s2loop --variants lin,mlp` | `logs/t4cd_hard_laneA1.log` | 0 |
| T4d picks, plain stage 2, finals | `t4cd_hard.py pick`; `s2plain --depths auto`; `final --which loops`; `final --which plain` | `logs/t4cd_hard_laneA2.log` | 0, 0, 0, 0 |
| T4c post hoc: near-tied recipes; hop test | `t4cd_extra.py neartie`; `t4cd_extra.py hops` | `logs/t4cd_extra.log` | 0, 0 |
| T4d post hoc: fresh seeds; 80,000 steps | `t4cd_hard_extra.py fresh`; `t4cd_hard_extra.py long` | `logs/t4cd_hard_extra_{fresh,long}.log` | 0, 0 |
| analysis | `t4cd_analyze.py --figs` | `logs/t4cd_analyze.log` (`logs/t4cd_analyze_draft.log`: first pass, before the post-hoc runs) | 0 |

Code identities (`common.code_identity` of the files each script lists, stored in every row):
- `t4cd_extrap.py` (with tcommon, common, t3_stack, t3_pointer, t3_extrap, t4cd_lib): `455b21672767909f`, all 210
  rows of `results/t4cd_extrap.jsonl` (protocols check-t3 10, s2 120, final 40, shared 40).
- `t4cd_extra.py`: `f3f2109372baf5b9`, `results/t4cd_extrap_neartie.jsonl` (170 rows) and `results/t4cd_hops.jsonl`
  (90 rows).
- `t4cd_hard.py`: `0c6b80073289decc`, all 281 rows of `results/t4cd_hard.jsonl` (s2 210, pick 1, final 70).
- `t4cd_hard_extra.py`: `a9c93fb6693d1479`, all 120 rows of `results/t4cd_hard_extra.jsonl`.
- No row in any of these files has an `error` field. No git command that changes anything was run.

Files: code `code/t4cd_lib.py`, `code/t4cd_extrap.py`, `code/t4cd_hard.py`, `code/t4cd_extra.py`,
`code/t4cd_hard_extra.py`, `code/t4cd_analyze.py`. Cached final nets (git-ignored): `results/t4cd_nets/*.pt`
(T4c check, final and shared nets; T4d finals); smoke-test nets moved to `results/t4cd_nets/smoke/`. Figures:
`figures/t4cd_extrap.png` (data `figures/t4cd_extrap.csv`) and `figures/t4cd_pchange.png` (data
`figures/t4cd_pchange.csv`). Wall clock of all runs: about 32 minutes (16:26-16:58), at most 2 of my training
processes at a time.

## 2. Built-in checks
- **T4c check (a)**: my val and test sets equal `t3_extrap.Data`'s for K <= 6 (seeds 0, 9 and 100, exact tensor
  equality). The K = 7 and 8 test sets follow the same seed rule. Passed.
- **T4c check (b), must pass**: my pipeline, run with T3's ex-loop configuration (`mlp_12`, c = 0) and recipe (SGD
  0.01, 5,000 steps), seeds 0-9 in one 10-net stack as in T3, reproduces T3's recorded rows **bit for bit in 10 of 10
  seeds** (val K = 1-3 and test K = 1-6, exact float equality). Training is stacked, as in T3 (`t3_stack`).
- **Stacked vs frozen forward** (`check_maxdiff`, every checkpoint): max |difference| = 0 in every row where it can be
  computed. It cannot be computed for a stack that holds a diverged net: 75 of 120 T4c stage-2 rows and 105 of 280
  T4d stage-2/final rows (all stage 2).
- **Same run twice**: `mlp`'s pick equals the shared recipe; the two runs are bit-equal in test K = 1-8 for 10 of 10
  seeds.
- **Hop test reload check**: each of the 90 saved nets, reloaded, reproduces its recorded acc(K, K) exactly for all
  8 K; the labels decoded from the inputs equal the stored labels.
- **T4d long-run check**: the 20,000-step checkpoint of each 80,000-step run equals the recorded 20,000-step final in
  val, 10 of 10 seeds for each of the 3 arms (constant lr, same stacks).

## 3. Pre-registered hypotheses (T4c; final seeds 0-9; each variant at its own recipe; test read once)
Recipes picked on val (K <= 3, tuning seeds 100-102, of 18,000):
| variant | pick | val | runner-up | recipes tied with the pick |
|---|---|---|---|---|
| `rep` | Adam 0.001 / 20,000 | 17,695 | SGD 0.01 / 20,000: 17,679 | 0 |
| `add` | SGD 0.01 / 20,000 | 18,000 | SGD 0.03 / 20,000: 18,000 | 1 |
| `lin` | SGD 0.03 / 5,000 | 18,000 | Adam 0.001 / 20,000: 18,000 | 4 |
| `mlp` | SGD 0.01 / 5,000 | 18,000 | SGD 0.03 / 5,000: 18,000 | 4 |
Ties went to fewer steps, then the smaller lr, then SGD before Adam (SPEC_T4). No picked recipe had a diverged
tuning run.

**HT14 (primary T4c): `add` - `rep`, P.** Prediction: WORKS.
| difference | mean [95% CI] wins/n | mark |
|---|---|---|
| `add` - `rep` | +49.47 [+46.86, +51.92] 10/10 | **WORKS** |

**HT15 (the owner's variation): `mlp` - `add` and `lin` - `add`, P.** No direction predicted.
| difference | mean [95% CI] wins/n | mark |
|---|---|---|
| `mlp` - `add` | +16.88 [+13.99, +20.02] 10/10 | **WORKS** |
| `lin` - `add` | +27.72 [+25.37, +30.08] 10/10 | **WORKS** |
Descriptive (not pre-registered): `mlp` - `lin` -10.84 [-11.86, -9.73] 0/10; `mlp` - `rep` +66.35; `lin` - `rep`
+77.19.

**HT16 (overthinking): acc(K, K + 2) - acc(K, K), averaged over K = 1, 2, 3, per variant.** Prediction: FAILS
(accuracy falls) for every variant.
| variant | mean [95% CI] wins/n | mark | drop criterion (descriptive) |
|---|---|---|---|
| `rep` | -71.65 [-73.64, -69.71] 0/10 | **FAILS** | falls |
| `add` | -61.81 [-62.50, -61.03] 0/10 | **FAILS** | falls |
| `lin` | -56.59 [-56.79, -56.41] 0/10 | **FAILS** | falls |
| `mlp` | -57.38 [-57.70, -57.09] 0/10 | **FAILS** | falls |
The prediction holds for all four variants.

## 4. Secondary and exploratory items (labelled)
### 4.1 Secondary: accuracy per K at T = K (picked recipes; seeds 0-9; % mean +- sd)
| variant | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | P |
|---|---|---|---|---|---|---|---|---|---|
| `rep` | 99.93 | 99.53 | 94.92 | 20.88 +- 2.52 | 18.95 +- 2.02 | 18.93 +- 2.45 | 18.06 +- 1.91 | 18.49 +- 1.47 | 19.59 +- 1.92 |
| `add` | 100.00 | 100.00 | 100.00 | 75.57 +- 3.51 | 69.98 +- 5.04 | 61.62 +- 6.37 | 62.30 +- 4.16 | 57.48 +- 3.33 | 69.06 +- 4.41 |
| `lin` | 100.00 | 100.00 | 100.00 | 97.97 +- 0.75 | 96.68 +- 0.90 | 95.68 +- 1.60 | 95.59 +- 0.61 | 94.63 +- 1.44 | 96.78 +- 0.82 |
| `mlp` | 100.00 | 99.97 | 99.89 | 89.52 +- 3.52 | 84.99 +- 2.52 | 83.30 +- 2.59 | 82.01 +- 4.11 | 79.53 +- 5.42 | 85.94 +- 1.65 |
| majority class | 17.39 | 17.30 | 17.36 | 17.54 | 17.31 | 17.30 | 17.38 | 17.36 | |
- Per K, every HT14 and HT15 difference WORKS at each of K = 4, 5, 6, 7, 8 (10/10 seeds each). K = 7 / 8:
  `add` - `rep` +44.24 / +39.00; `mlp` - `add` +19.71 / +22.05; `lin` - `add` +33.29 / +37.15.
- Lowest single seed at K = 4 / 5 / 6: `lin` 96.66 / 94.40 / 92.92; `mlp` 83.10 / 80.66 / 80.72; `add` 70.36 /
  60.54 / 52.28; `rep` 16.74 / 15.46 / 14.94.
- `rep` is already below 95% at K = 3 (inside the training range) and at the majority rate beyond it.
- See `figures/t4cd_extrap.png`.

### 4.2 Robustness table (not pre-registered; it does not replace section 3): all variants at T3's ex-loop recipe (SGD 0.01, 5,000 steps), seeds 0-9
| variant | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | P |
|---|---|---|---|---|---|---|---|
| `rep` | 68.44 | 21.50 | 19.97 | 17.42 | 18.84 | 18.45 | 19.63 +- 1.45 |
| `add` | 95.99 | 57.57 | 55.90 | 47.16 | 52.71 | 45.97 | 53.55 +- 6.08 |
| `lin` | 99.97 | 81.96 | 78.14 | 72.08 | 72.42 | 65.71 | 77.39 +- 3.48 |
| `mlp` | 99.89 | 89.52 | 84.99 | 83.30 | 82.01 | 79.53 | 85.94 +- 1.65 |
- HT14 `add` - `rep` +33.92 [+30.16, +37.44] 10/10 WORKS. HT15 `mlp` - `add` +32.39 [+28.47, +36.68] 10/10 WORKS;
  `lin` - `add` +23.85 [+20.11, +27.68] 10/10 WORKS. All per-K differences at K = 4-8 WORK.
- `mlp` - `lin` +8.54 [+6.03, +11.11] 10/10: the opposite sign to the picked recipes (-10.84).
- HT16 at this recipe: -59.06 (`rep`), -62.97 (`add`), -59.05 (`lin`), -57.38 (`mlp`), all FAILS.
- `mlp`'s pick is this recipe, so its row is the same runs as in section 3 (bit-equal).

### 4.3 Post hoc: every recipe within 50 of 18,000 val answers of the pick (seeds 0-9)
Decided after seeing sections 3 and 4.2. The threshold 50 is about the median float-rounding movement of a stage-1
total that T3's round-2 review measured (49 of 15,000). 17 new recipe runs of 10 seeds; the others reuse section 3
and 4.2 runs.
| variant | recipe | val (gap to pick) | test % K = 4 / 5 / 6 / 7 / 8 | P (mean +- sd) |
|---|---|---|---|---|
| `rep` | Adam 0.001 / 20,000 (pick) | 17,695 (0) | 20.9 / 19.0 / 18.9 / 18.1 / 18.5 | 19.59 +- 1.92 |
| `rep` | SGD 0.01 / 20,000 | 17,679 (16) | 20.7 / 18.6 / 16.7 / 17.3 / 16.9 | 18.64 +- 1.47 |
| `rep` | Adam 0.003 / 20,000 | 17,665 (30) | 24.6 / 22.1 / 18.4 / 18.6 / 17.5 | 21.70 +- 1.92 |
| `add` | SGD 0.01 / 20,000 (pick) | 18,000 (0) | 75.6 / 70.0 / 61.6 / 62.3 / 57.5 | 69.06 +- 4.41 |
| `add` | SGD 0.03 / 20,000 | 18,000 (0) | 72.4 / 74.1 / 65.3 / 69.6 / 60.6 | 70.57 +- 24.89 |
| `add` | Adam 0.001 / 20,000 | 17,979 (21) | 68.9 / 63.8 / 56.0 / 57.1 / 52.2 | 62.92 +- 7.84 |
| `add` | Adam 0.003 / 20,000 | 17,975 (25) | 96.0 / 93.3 / 91.0 / 89.9 / 88.6 | 93.44 +- 1.67 |
| `add` | SGD 0.03 / 5,000 | 17,954 (46) | 63.1 / 67.0 / 57.3 / 61.4 / 56.7 | 62.48 +- 25.05 |
| `lin` | SGD 0.03 / 5,000 (pick) | 18,000 (0) | 98.0 / 96.7 / 95.7 / 95.6 / 94.6 | 96.78 +- 0.82 |
| `lin` | Adam 0.001 / 20,000 | 18,000 (0) | 91.5 / 87.9 / 86.1 / 83.8 / 81.7 | 88.51 +- 2.79 |
| `lin` | Adam 0.003 / 20,000 | 18,000 (0) | 98.4 / 97.7 / 96.8 / 96.3 / 96.3 | 97.63 +- 3.22 |
| `lin` | SGD 0.01 / 20,000 | 18,000 (0) | 84.7 / 80.3 / 74.4 / 74.2 / 67.7 | 79.77 +- 3.50 |
| `lin` | SGD 0.03 / 20,000 | 18,000 (0) | 98.0 / 96.8 / 95.9 / 95.9 / 95.0 | 96.89 +- 0.91 |
| `lin` | SGD 0.01 / 5,000 (= 4.2) | 17,981 (19) | 82.0 / 78.1 / 72.1 / 72.4 / 65.7 | 77.39 +- 3.48 |
| `lin` | Adam 0.001 / 5,000 | 17,975 (25) | 71.8 / 67.9 / 65.3 / 64.7 / 58.9 | 68.34 +- 3.74 |
| `mlp` | SGD 0.01 / 5,000 (pick, = 4.2) | 18,000 (0) | 89.5 / 85.0 / 83.3 / 82.0 / 79.5 | 85.94 +- 1.65 |
| `mlp` | SGD 0.03 / 5,000 | 18,000 (0) | 96.3 / 95.9 / 94.8 / 94.8 / 94.1 | 95.70 +- 3.17 |
| `mlp` | Adam 0.001 / 20,000 | 18,000 (0) | 93.8 / 92.7 / 91.8 / 90.2 / 89.1 | 92.76 +- 2.12 |
| `mlp` | SGD 0.01 / 20,000 | 18,000 (0) | 91.4 / 87.2 / 85.7 / 83.9 / 81.8 | 88.11 +- 2.03 |
| `mlp` | SGD 0.03 / 20,000 | 18,000 (0) | 97.7 / 97.1 / 96.4 / 96.2 / 95.7 | 97.06 +- 1.21 |
| `mlp` | Adam 0.003 / 20,000 | 17,999 (1) | 99.0 / 98.1 / 98.2 / 97.4 / 97.2 | 98.46 +- 1.22 |
| `mlp` | Adam 0.003 / 5,000 | 17,993 (7) | 93.8 / 92.7 / 92.6 / 92.1 / 90.3 | 93.04 +- 2.86 |
- Marks over all pairs of near-tied recipes (each paired over seeds 0-9, on P):
  - `add` - `rep`: 15 pairs, WORKS 15. Mean d from +40.79 to +74.80.
  - `mlp` - `add`: 35 pairs, WORKS 30, UNCLEAR 2, FAILS 3. Mean d from -7.51 to +35.98.
  - `lin` - `add`: 35 pairs, WORKS 25, UNCLEAR 6, FAILS 4. Mean d from -25.10 to +35.15.
  - `mlp` - `lin` (descriptive): 49 pairs, WORKS 28, UNCLEAR 8, FAILS 13.
  - HT16 is FAILS at every near-tied recipe of every variant (3 + 5 + 7 + 7 recipes).
- Reading (measured): val at K <= 3 cannot separate recipes whose extrapolation differs by up to 31 points. HT14 does
  not depend on the recipe. The sign of HT15 holds in most recipe pairs but not all: `add` at Adam 0.003 / 20,000
  (93.44%) beats `mlp`'s pick (85.94%). The order between `lin` and `mlp` is not determined by the protocol.
- Two `add` recipes have a sd of about 25 points over seeds; I did not look at their per-seed values here.
- No run in this item diverged.

### 4.4 Overthinking details (descriptive; picked recipes)
Accuracy % by K and T (mean over seeds), T = K - 1 / K / K + 1 / K + 2 / K + 4:
| variant | K = 2 | K = 3 | K = 6 |
|---|---|---|---|
| `rep` | 0.56 / 99.53 / 0.48 / 27.19 / 19.42 | 0.40 / 94.92 / 12.19 / 19.84 / 17.81 | 17.88 / 18.93 / 16.07 / 17.77 / 17.59 |
| `add` | 0.00 / 100.00 / 0.00 / 39.19 / 41.97 | 0.00 / 100.00 / 1.87 / 39.32 / 44.45 | 12.89 / 61.62 / 13.28 / 35.94 / 37.69 |
| `lin` | 0.00 / 100.00 / 0.00 / 45.37 / 59.06 | 0.00 / 100.00 / 0.05 / 48.84 / 62.48 | 1.33 / 95.68 / 1.54 / 48.73 / 61.22 |
| `mlp` | 0.00 / 99.97 / 0.00 / 44.26 / 56.71 | 0.01 / 99.89 / 0.33 / 47.36 / 59.70 | 5.27 / 83.30 / 5.12 / 45.96 / 53.76 |
(All K = 1-8 are in `logs/t4cd_analyze.log`.) Mean over K = 1-3 of acc(K, K + off) - acc(K, K): off +1: `rep`
-93.67, `add` -99.37, `lin` -99.98, `mlp` -99.84; off +4: -79.20, -57.77, -42.80, -44.63; off -1 (K = 2, 3 only):
-96.75, -100.00, -100.00, -99.93.

Per-pass change |z_(t+1) - z_t| / |z_t| (mean over test examples, then seeds), K = 3 test set, t = 1..7:
| variant | t = 1 | 2 | 3 (= K) | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| `rep` | 1.23 | 1.09 | 1.17 | 1.01 | 0.996 | 0.962 | 0.905 |
| `add` | 1.25 | 1.23 | 1.19 | 1.12 | 1.07 | 1.11 | 1.07 |
| `lin` | 1.71 | 1.53 | 1.40 | 1.44 | 1.38 | 1.48 | 1.37 |
| `mlp` | 1.38 | 1.33 | 1.19 | 1.16 | 1.15 | 1.19 | 1.16 |
- The same holds on every K = 1-8 test set (up to t = K + 4): `add` 1.03-1.26, `lin` 1.36-1.71, `mlp` 1.13-1.39,
  `rep` 0.79-1.25. None falls toward 0. No example had |z_t| = 0.
- Mean |z_t| on the K = 6 test set, t = 1 and t = 11: `rep` 10.2 and 192 (it grows every pass); `add` 7.06 and 9.56;
  `lin` 4.17 and 6.16; `mlp` 5.35 and 8.78 (bounded). So `rep`'s falling ratio comes with a growing norm.
- See `figures/t4cd_pchange.png`.

### 4.5 Post hoc: does the loop do one hop per pass? (saved final nets; tests the explanation of HT16)
Share of predictions after T passes that equal pi^T(s), mean over the 8 test sets (K = 1-8), T = 1..12, picked
recipes:
| variant | T=1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| `rep` | 92.4 | 87.3 | 73.5 | 21.1 | 19.2 | 18.6 | 18.4 | 17.2 | 17.3 |
| `add` | 99.3 | 98.4 | 96.5 | 79.4 | 72.6 | 63.3 | 59.4 | 58.7 | 55.0 |
| `lin` | 100.0 | 100.0 | 99.9 | 98.5 | 97.4 | 96.5 | 95.4 | 95.1 | 94.9 |
| `mlp` | 99.2 | 98.6 | 97.4 | 91.7 | 89.2 | 85.8 | 83.6 | 83.0 | 81.7 |
- On the K = 1-3 test sets, with T = K + 1, the prediction equals pi^(K+1)(s) for 99.9% (`lin`), 99.3% (`mlp`), 96.8%
  (`add`), 65.5% (`rep`) of inputs. The K input does not stop the loop.
- acc(K, K + 2) vs b(K, K + 2), mean over K = 1-3: `lin` 43.41 vs 43.66; `mlp` 42.57 vs 43.66; `add` 38.19 vs 43.66;
  `rep` 26.47 vs 43.66. acc(K, K + 4) vs b(K, K + 4): `lin` 57.20 vs 57.70; `mlp` 55.32 vs 57.70.
- So, for the injected loops, the "overthinking" drop is what a one-hop-per-pass machine must show: pi^(K+1)(s) never
  equals pi^K(s) (no self-loops), and pi^(K+2)(s) equals it only on a 2-cycle. This was tested here, but post hoc.
- Extrapolation in these terms: on unseen K the `lin` loop still hops correctly at each pass (95.7% at K = 6); the
  `add` loop loses the hop after about 3 passes.
- T3's `mlp_12` net (rerun): agreement 99.1, 98.2, 97.0, 91.3 at T = 1-4, and acc(K, K + 2) 42.70 vs 43.66; the same
  picture. T3's reviewer had reported this for rerun T3 nets.

### 4.6 Exploratory (fixed before the runs): K bit zeroed on unseen K
For K >= 4 the one-hot K bit is never on in training. With i = 2 the K-bit columns of layer 1 get no gradient in any
variant, so they stay at their init. Accuracy at T = K with that bit set to 0 (no K bit on), P change:
`rep` +0.36 [-0.04, +0.76]; `add` +6.27 [+5.09, +7.38]; `lin` +1.24 [+0.91, +1.59]; `mlp` +6.73 [+5.70, +7.83]
(picked recipes). At the shared recipe: +0.31, +6.80, +7.74, +6.73. So part of the loss on unseen K comes from this
untrained input. The primary metric uses the normal input.

### 4.7 Reference (not rerun, not part of the hypotheses): T3's plain net and T3's loop
- T3's `ex-plain-param` finals (7 layers, 28,614 parameters, SGD 0.03 / 20,000; same test sets, K = 1-6 only):
  P = 28.65 +- 1.24. Variant - `ex-plain-param`, P: `rep` -9.06 [-10.46, -7.83]; `add` +40.40 [+37.84, +42.76];
  `lin` +68.13 [+67.35, +68.78]; `mlp` +57.28 [+56.45, +58.24].
- T3's ex-loop `mlp_12`, rerun bit-exactly by the check: K = 7 78.75 +- 6.34, K = 8 72.86 +- 5.30; P = 83.29
  +- 5.20. `lin_23` - `mlp_12` +13.49 [+10.73, +16.99]; `mlp_23` - `mlp_12` +2.65 [-0.41, +6.57]; `add_23` - `mlp_12`
  -14.24; `rep_23` - `mlp_12` -63.70.

### 4.8 Path sizes after training (picked recipes, mean +- sd over seeds)
`add`: alpha 0.714 +- 0.074 (starts at 1). `lin`: |F|_F 6.593 +- 0.183 (starts at 0). `mlp`: |G1|_F 11.569 +- 0.084,
|G2|_F 4.584 +- 0.116 (G2 starts at 0). No path switched itself off.

### 4.9 T4d (secondary): n = 8, K = 6, no K input; loop (2, 3), T = 6
Picks on val (tuning seeds, of 15,000; ties as in T4c; no ties occurred):
| arm | pick | val | runner-up gap | tuning runs diverged |
|---|---|---|---|---|
| `rep_23_T6` | Adam 0.003 / 20,000 | 7,960 | 279 | 1 of 15 |
| `add_23_T6` | Adam 0.003 / 20,000 | 8,427 | 92 | 3 of 15 |
| `lin_23_T6` | Adam 0.003 / 20,000 | 8,749 | 62 | 3 of 15 |
| `mlp_23_T6` | Adam 0.003 / 20,000 | 8,851 | 155 | 2 of 15 |
| `plain_d5` (`plain-same`) | Adam 0.003 / 20,000 | 8,918 | 463 | 0 |
| `plain_d7` (`plain-param` for `mlp`) | Adam 0.003 / 20,000 | 8,746 | 359 | 0 |
| `plain_d25` (`plain-flop` for `mlp`) | SGD 0.01 / 20,000 | 7,151 | 280 | 0 |
Best loop on val: `mlp` (order `mlp`, `lin`, `add`, `rep`). Note that `plain_d5` has more val answers than every loop.

Finals, seeds 0-9, test % (majority-class rate 13.32%):
| arm | test % | parameters | MACs / example |
|---|---|---|---|
| `rep_23_T6` | 53.66 +- 1.47 | 21,832 | 62,464 |
| `add_23_T6` | 57.90 +- 0.74 | 21,833 | 62,464 |
| `lin_23_T6` | 58.27 +- 0.72 | 25,928 | 82,944 |
| `mlp_23_T6` | 60.16 +- 1.60 | 30,152 | 103,424 |
| `plain_d5` | 59.33 +- 0.65 | 21,832 | 21,504 |
| `plain_d7` | 58.75 +- 1.06 | 30,152 | 29,696 |
| `plain_d25` | 47.34 +- 1.08 | 105,032 | 103,424 |

**T4d difference (pre-registered in SPEC_T4): best loop - `plain-param`.** Prediction: WORKS.
| difference | mean [95% CI] wins/n | mark |
|---|---|---|
| `mlp_23_T6` - `plain_d7` | +1.41 [+0.68, +2.09] 9/10 | **WORKS** |
Other controls (secondary): - `plain-same` +0.83 [-0.41, +1.86] 8/10 UNCLEAR; - `plain-flop` +12.82 [+11.63, +14.12]
10/10 WORKS (the 25-layer net trains badly). `plain_d5` - `plain_d7` +0.58 [-0.20, +1.40] (descriptive).
Descriptive: `rep` - `plain-param` -5.09, `add` -0.85, `lin` -0.48 (all FAILS); `add` - `rep` +4.24 WORKS; `mlp` -
`add` +2.26 WORKS; `lin` - `add` +0.37 UNCLEAR. Learned paths: alpha 0.011 (the `add` loop nearly switched its
feedback off), |F|_F 10.0, |G2|_F 9.30.

Post hoc checks (decided after seeing the finals; same picked recipes):
| check | `mlp_23_T6` | `plain_d7` | `plain_d5` | loop - `plain-param` | loop - `plain-same` |
|---|---|---|---|---|---|
| fresh seeds 10-19, 20,000 steps | 59.80 +- 1.03 | 58.31 +- 0.95 | 59.10 +- 0.55 | +1.49 [+1.00, +2.04] 10/10 WORKS | +0.70 [+0.02, +1.44] 7/10 WORKS |
| seeds 0-9, 80,000 steps | 66.08 +- 1.22 | 65.00 +- 0.61 | 65.80 +- 0.69 | +1.08 [+0.41, +1.60] 9/10 WORKS | +0.28 [-0.29, +0.80] 6/10 UNCLEAR |
- Mean val at 20,000 / 40,000 / 80,000 steps: loop 60.30 / 63.94 / 66.14; `plain_d7` 58.69 / 62.89 / 65.43;
  `plain_d5` 59.00 / 63.01 / 65.76. All arms are still improving: at this budget the task is far from solved.
- `plain_d5` - `plain_d7`: +0.79 [+0.15, +1.58] (fresh), +0.80 [+0.47, +1.16] (80,000 steps). The parameter-matched
  control is deeper and trains worse than the 5-layer net. The loop's lead over `plain-same` is 0.28-0.83 points in
  the three runs, against 1.08-1.49 over `plain-param`. Reading: part of the T4d WORKS comes from the deeper control's
  handicap, not from the loop.

## 5. Costs (parameters; inference MACs per example; training MACs per final run)
| part | arm | parameters | MACs / example | training MACs |
|---|---|---|---|---|
| T4c, picked | `rep_23` (Adam 0.001 / 20,000) | 20,294 | 19,968 + 8,192 per extra pass: 44,544 at K = 4, 60,928 at K = 6, 77,312 at K = 8 | 2.163e11 |
| T4c, picked | `add_23` (SGD 0.01 / 20,000) | 20,295 | as `rep` | 2.163e11 |
| T4c, picked | `lin_23` (SGD 0.03 / 5,000) | 24,390 | 19,968 + 12,288 per extra pass: 56,832 / 81,408 / 105,984 | 6.193e10 |
| T4c, picked | `mlp_23` (SGD 0.01 / 5,000) | 28,614 | 19,968 + 16,384 per extra pass: 69,120 / 101,888 / 134,656 | 6.980e10 |
| T4c, shared | `rep_23`, `add_23` (5,000 steps) | 20,294 / 20,295 | as above | 5.407e10 |
| T4c, shared | `lin_23`, `mlp_23` | as above | as above | 6.193e10 / 6.980e10 |
| T4c, check | `mlp_12` (T3's configuration) | 27,704 | 19,968 at K = 1 to 122,112 at K = 8 | 6.636e10 |
| T4c, reference | T3 `ex-plain-param` (7 layers) | 28,614 | 28,160 | (T3) |
| T4c | stage 2, 60 runs of 20,000 steps | | | 1.439e13 in all |
| T4d | `mlp_23_T6` / `lin` / `add` / `rep` | 30,152 / 25,928 / 21,833 / 21,832 | 103,424 / 82,944 / 62,464 / 62,464 | 7.943e11 / 6.370e11 / 4.797e11 / 4.797e11 |
| T4d | `plain_d5` / `plain_d7` / `plain_d25` | 21,832 / 30,152 / 105,032 | 21,504 / 29,696 / 103,424 | 1.652e11 / 2.281e11 / 7.943e11 |
| T4d | stage 2, 105 runs of 20,000 steps | | | 5.367e13 in all |
| T4d post hoc | 80,000 steps: loop / `plain_d7` / `plain_d5` | as above | as above | 3.177e12 / 9.123e11 / 6.606e11 |
- T4c loop MACs grow with K because T = K. Training MACs of T4c loops use the mean over the training K = 1-3 (the
  stacked code ran 3 passes for every example and masked the extra ones, as in T3; outputs identical).
- `mlp_23` (T4c) and T3's 7-layer `ex-plain-param` have exactly the same parameter count; so do `mlp_23_T6` and
  `plain_d7` in T4d.

## 6. Divergences and failures
Counted as runs; a stage-2 run has two rows (5,000 and 20,000 steps).
- T4c: stage 2 6 of 60 runs (10 of 120 rows), all SGD 0.1 (`add` 2, `lin` 2, `mlp` 2); check 0 of 10; finals 0 of
  40; shared 0 of 40; near-tie runs 0 of 170. No final-type row has non-finite test logits or a non-finite trace.
- T4d: stage 2 9 of 105 runs (14 of 210 rows), all SGD 0.1 (`add` 3, `lin` 3, `mlp` 2, `rep` 1); finals 0 of 70;
  fresh 0 of 30; 80,000-step runs 0 of 30.
- No picked recipe had a diverged tuning run. Rows with an `error` field: 0. Process failures: none (the smoke-test
  argument slip in section 1 was a shell quoting error before Python parsed its arguments correctly).

## 7. Deviations from the SPEC, with reasons
1. **Stacked training**, as in T3 (`t3_stack`; same procedure up to float rounding, scored with the frozen forward).
   The T3 reproduction check is bit-exact, so the pipeline matches T3's.
2. **T = K - 1 for K = 1 is not defined** (zero passes is not a loop). The "T = K - 1" summaries average K = 2 and 3.
3. **Per K for the extra pass counts**: SPEC asks for T = K - 1, K + 1, K + 4 "per K". I recorded them for every K in
   1..8 and summarised K = 1-3 (the HT16 range) plus a few K in the tables; all are in the log.
4. **Per-pass change** is the mean over test examples of the per-example ratio (as `t1_lib.fixed_point_ratio`);
   examples with |z_t| = 0 would be excluded and counted; there were none.
5. **Test set size for K = 7 and 8** (not given): 5,000, with T3's seed rule 80,000 + 100 s + K.
6. **T4d tie rules.** SPEC_T4 gives T4c's recipe tie rule; for T4d it says only "T3's grid". I used T4c's rule for every
   T4d arm, and for the best loop: more val answers, then fewer MACs, fewer parameters, variant order. No ties occurred
   in T4d (smallest gap 62 answers), so the choice had no effect.
7. **Exact counts** instead of float means for selection (equal to the mean-val rule without float ties).
8. **Post-hoc additions** (labelled where they appear): the near-tied recipe runs (4.3), the hop test (4.5), the T4d
   fresh seeds and 80,000-step runs (4.9). The K-bit diagnostic (4.6) and the HT16 "falls" criterion were written into
   the code before any T4 run, but are not in SPEC_T4.
9. **Process count.** At most 2 training processes at a time. Once, an analysis command (a shell pipeline that ran
   the analysis script twice) briefly made 3 Python processes of mine (seconds; inference on JSONL only).

## 8. What I could not do, cut, or did not test
- Nothing was cut. T4d (secondary) and the K = 7, 8 columns were run in full; total wall clock about 32 minutes.
- Not tested: why some recipes extrapolate far better than others with identical val (4.3); why two `add` recipes are
  bimodal across seeds; why the `add` loop's alpha goes to 0.011 in T4d but stays at 0.71 in T4c.
- The pointer inputs (pi, s) for n = 6 were almost surely all seen in training (T3 section 4.6). On unseen K only the
  K bit and the label are new. So "extrapolation" here means running more passes than trained with an input bit
  never seen in training, not generalising to new graphs.
- The near-tie threshold (50 answers) is a choice made after seeing results; a different threshold changes the counts
  of pairs in 4.3, not the per-recipe numbers.
- HT15's "better" is about extrapolation accuracy per seed; the `lin` and `mlp` loops also use more MACs per pass than
  `add` (section 5). No compute-matched comparison between the variants was run.
- T4d: the protocol's step grid is too short for this task (all arms still improving at 80,000 steps). Whether the loop
  would beat the 5-layer net with full training is unknown.
