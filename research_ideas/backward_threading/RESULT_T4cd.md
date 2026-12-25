# RESULT T4cd: which backward path extrapolates on pointer chasing (T4c), and a harder pointer task (T4d)

Group T4cd, 2026-12-24. SPEC_T4.md sections T4c and T4d. **Everything in T4 is exploratory:** the questions were
chosen after seeing T1-T3. The hypotheses and marks were fixed in SPEC_T4.md before any T4 run and are not changed
here. Items added by me after seeing results are labelled "post hoc".

Every result number below is printed by `code/t4cd_analyze.py` (rerun:
`cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t4cd_analyze.py --figs`; saved output:
`logs/t4cd_analyze.log`). Exceptions: exit codes and timings come from the logs named in section 1.
CPU only, Apple M5, on a machine shared with other groups.

**Repaired after review round 1** (`verify/T4cd_r1/REVIEW.md`). Both blocking issues were confirmed with my own runs:
two recorded marks (HT15 `mlp` - `add`, and the T4d mark) are **not determined by the protocol**. The recorded numbers
and marks are unchanged; the wording, two deviations and several secondary items changed. Section 9 lists every
change and every verdict before and after. The text before the repair is kept in `logs/RESULT_T4cd_before_r1.md`.

## Summary
- **HT14 (primary T4c): input injection is needed to extrapolate.** `add` - `rep`, mean test accuracy over the
  unseen K = 4, 5, 6: **+49.47 [+46.86, +51.92] 10/10, WORKS** (prediction WORKS). `rep` stays near the majority-class
  rate on every unseen K (18.1-20.9% vs 17.3-17.5%); `add` reaches 69.06%. Determined by the protocol: WORKS in every
  faithful implementation I checked (+47.36 to +74.80, section 9).
- **HT15 (the owner's variation): new layers on the backward path.** Recorded: `mlp` - `add` **+16.88 [+13.99,
  +20.02] 10/10, WORKS**; `lin` - `add` **+27.72 [+25.37, +30.08] 10/10, WORKS** (no direction predicted).
  **`mlp` - `add` is not determined by the protocol.** Val at K <= 3 is at 100% (18,000 of 18,000) for several
  recipes; float rounding decides which ones, and the tie rule then picks. An unstacked run of the same protocol picks
  `add` Adam 0.003 / 20,000 and `mlp` Adam 0.003 / 5,000 (exact ties at 18,000, broken by the lr rule). There
  `mlp` - `add` is UNCLEAR: -2.25 [-5.52, +0.78] 4/10 with unstacked finals, -0.41 [-2.24, +1.39] 5/10 with the
  stacked finals at the same recipes. `lin` - `add` WORKS in every implementation, but its size is +2.02 to +27.72
  points depending on the pick. So `lin` beats `add` in every implementation; whether `mlp` beats `add` depends on a
  recipe pick that val at K <= 3 cannot make.
- **The ranking among the injected variants depends on the training recipe.** At one shared recipe (T3's, robustness
  table) both HT15 differences still WORK (+32.39, +23.85), but `mlp` - `lin` changes sign (-10.84 at the picks,
  +8.54 at the shared recipe). Post hoc, I trained every recipe whose val score is within 50 of 18,000 answers of
  the pick: val at K <= 3 is at or near 100% for most of them, yet the K = 4-6 accuracy ranges from 62.48 to 93.44%
  (`add`), 68.34 to 97.63% (`lin`) and 85.94 to 98.46% (`mlp`). Over all pairs of near-tied recipes, HT14 WORKS in
  15 of 15, `mlp` - `add` in 30 of 35 and `lin` - `add` in 25 of 35 (the rest FAILS or UNCLEAR). An unstacked
  implementation of the protocol actually lands on one of the pairs where `mlp` - `add` is UNCLEAR (section 9).
- **HT16 (overthinking): FAILS for every variant, as predicted**, in every implementation. Two passes more than the
  number of hops lower accuracy by 56.59 (`lin`) to 71.65 (`rep`) points (mean over K = 1-3). One pass more drops it
  to 0.0-1.9% for the injected loops (`rep` 0.5-12.2%).
- **Post hoc: why.** The trained `lin` and `mlp` loops compute one hop per pass and ignore the K input: their output
  after T passes equals pi^T(s) for about 95-100% (`lin`) and 82-99% (`mlp`) of inputs at every T from 1 to 12
  (mean over the 8 test sets). With
  T = K + 2 their accuracy (43.41%, 42.57%) is the rate at which pi^(K+2)(s) happens to equal pi^K(s) (43.66%).
- The per-pass change |z_(t+1) - z_t| / |z_t| does not fall toward 0: it stays between about 1.0 and 1.7 for `add`,
  `lin` and `mlp` at every pass up to t = K + 4. For `rep` it falls to about 0.8 while |z| grows from about 10 to 192.
  No loop settles to a fixed point.
- **T4d (secondary): n = 8, K = 6, no K input.** Best loop picked on val: `mlp` (2, 3), T = 6, ahead of `lin` by
  102 of 15,000 val answers (8,851 vs 8,749). Recorded: best loop - `plain-param` (7 hidden layers, equal parameters):
  **+1.41 [+0.68, +2.09] 9/10, WORKS** (prediction WORKS); fresh seeds 10-19 (post hoc) +1.49, WORKS.
  **Not determined by the protocol**: an unstacked run of the same protocol picks `lin` as the best loop (8,793 vs
  `mlp` 8,660), and `lin` - its own `plain-param` control (`plain_d6`, 25,992 vs 25,928 parameters) FAILS:
  -0.35 [-0.97, +0.33] 3/10 with unstacked finals, -0.44 [-0.99, +0.00] 3/10 with stacked finals. The `mlp` loop beats
  `plain_d7` in both implementations (+1.41 stacked, +2.03 unstacked). The loop, `plain-same` and `plain-param` sit
  near 58-60% test accuracy (`rep` loop 53.66%, `plain_d25` 47.34%). Against the 5-layer plain net the `mlp` loop is
  0.28-1.22 points ahead: UNCLEAR on seeds 0-9 (+0.83 [-0.41, +1.86]) and at 80,000 steps (+0.28), WORKS on fresh
  seeds (+0.70 [+0.02, +1.44]) and in an unstacked rerun of seeds 0-9 (+1.22 [+0.70, +1.73]). Nearly every pick is at
  the grid edge (Adam 0.003, 20,000 steps); at 80,000 steps (post hoc) all arms gain about 6 points and the loop stays
  ahead of `plain-param` (+1.08, WORKS). The loop uses 3.5 times the MACs of `plain-param`.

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
- Faithful implementations (section 9). All use the same data, streams, inits, grid, scoring and tie rule; they
  differ only in float rounding. `B15`: the recorded runs (stacked training, `t3_stack`, one 15-net stack per
  configuration in stage 2, 10-net stacks in finals). `S5`: the builder's code with one 5-net stack per tuning seed
  (the reviewer's run). `S1`: the builder's code with one net per stack (mine). `U`: unstacked, each net trained alone
  through the frozen forward with `torch.optim` (mine). `Ur`: the reviewer's unstacked runs (`verify/T4cd_r1/indep.py`).
  `S15`: the builder's code and stack layout for runs the record lacked (mine). A mark is **determined by the
  protocol** if the picks of every implementation give the same mark; otherwise it is **not determined by the
  protocol** (rule fixed in `code/t4cd_r1.py` before its runs).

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
| repair smoke test (tiny grid, records `t4cd_r1_smoke_*`, not analysed) | every mode of `t4cd_r1.py` with `--smoke` | `logs/t4cd_r1_smoke.log` | 0 for each of 10 modes |
| repair lane A (T4c) | `bash t4cd_r1_pipeline.sh A`: `t4cd_r1.py c_s2u`, `c_finu`, `c_s2s1`, `c_fins` | `logs/t4cd_r1_laneA.log` | 0, 0, 0, 0 (`c_fins` had nothing to run) |
| repair lane B (K check, T4d) | `bash t4cd_r1_pipeline.sh B`: `t4cd_r1.py kswap`, `d_plain6`, `d_s2u`, `d_finu`, `d_s2s1`, `d_fins` | `logs/t4cd_r1_laneB.log` | 0, 0, 0, 0, 0, 0 (`d_fins` had nothing to run) |
| analysis | `t4cd_analyze.py --figs` | `logs/t4cd_analyze.log` (`logs/t4cd_analyze_draft.log`: first pass, before the post-hoc runs; `logs/t4cd_analyze_before_r1.log`: before the repair) | 0 |

Code identities (`common.code_identity` of the files each script lists, stored in every row):
- `t4cd_extrap.py` (with tcommon, common, t3_stack, t3_pointer, t3_extrap, t4cd_lib): `455b21672767909f`, all 210
  rows of `results/t4cd_extrap.jsonl` (protocols check-t3 10, s2 120, final 40, shared 40).
- `t4cd_extra.py`: `f3f2109372baf5b9`, `results/t4cd_extrap_neartie.jsonl` (170 rows) and `results/t4cd_hops.jsonl`
  (90 rows).
- `t4cd_hard.py`: `0c6b80073289decc`, all 281 rows of `results/t4cd_hard.jsonl` (s2 210, pick 1, final 70).
- `t4cd_hard_extra.py`: `a9c93fb6693d1479`, all 120 rows of `results/t4cd_hard_extra.jsonl`.
- `t4cd_r1.py` (repair; with every file of the T4c and T4d scripts it imports): `aba3086c620b5f1a`, all 310 rows of
  `results/t4cd_r1_c.jsonl`, 390 rows of `results/t4cd_r1_d.jsonl` and 80 rows of `results/t4cd_r1_kswap.jsonl`.
- No row in any of these files has an `error` field. No git command that changes anything was run. No script that
  produced a recorded row was changed, so the stored code identities still equal the files.

Files: code `code/t4cd_lib.py`, `code/t4cd_extrap.py`, `code/t4cd_hard.py`, `code/t4cd_extra.py`,
`code/t4cd_hard_extra.py`, `code/t4cd_analyze.py`. Cached final nets (git-ignored): `results/t4cd_nets/*.pt`
(T4c check, final and shared nets; T4d finals); smoke-test nets moved to `results/t4cd_nets/smoke/`. The repair
runs saved no nets. Figures:
`figures/t4cd_extrap.png` (data `figures/t4cd_extrap.csv`) and `figures/t4cd_pchange.png` (data
`figures/t4cd_pchange.csv`). Wall clock of all runs: about 32 minutes (16:26-16:58), at most 2 of my training
processes at a time. Repair: `code/t4cd_r1.py`, `code/t4cd_r1_pipeline.sh`; repair runs 18:03-18:44, two lanes with
one training process each. A partial analysis run (about 18:43) ran after lane A had ended. While both lanes ran, a
few helper commands of a few seconds each (two read-only JSON comparisons, and file edits done with the system
`python3`; no training) briefly made 3 Python processes of mine.

## 2. Built-in checks
- **T4c check (a)**: my val and test sets equal `t3_extrap.Data`'s for K <= 6 (seeds 0, 9 and 100, exact tensor
  equality). The K = 7 and 8 test sets follow the same seed rule. Passed.
- **T4c check (b), must pass**: my pipeline, run with T3's ex-loop configuration (`mlp_12`, c = 0) and recipe (SGD
  0.01, 5,000 steps), seeds 0-9 in one 10-net stack as in T3, reproduces T3's recorded rows **bit for bit in 10 of 10
  seeds** (val K = 1-3 and test K = 1-6, exact float equality). Training is stacked, as in T3 (`t3_stack`).
  The script's own check passes with at least 2 of 10 bit-equal seeds; the strict version (all 10 required, in
  `t4cd_analyze.py`) also passes: 10 of 10.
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
Ties went to fewer steps, then the smaller lr, then SGD before Adam (SPEC_T4), read literally in that order. No lr
is shared between SGD (0.01, 0.03, 0.1) and Adam (0.001, 0.003), so the clause "SGD before Adam" can never decide a
tie, and every Adam lr is smaller than every SGD lr: an Adam recipe wins any exact tie with an SGD recipe of the same
step count. The other reading (fewer steps, then SGD before Adam, then the smaller lr) gives the same picks for these
recorded runs, but not for an unstacked run (section 9). No picked recipe had a diverged tuning run.

**HT14 (primary T4c): `add` - `rep`, P.** Prediction: WORKS.
| difference | mean [95% CI] wins/n | mark | determined by the protocol? (section 9) |
|---|---|---|---|
| `add` - `rep` | +49.47 [+46.86, +51.92] 10/10 | **WORKS** | yes: WORKS in every implementation (+47.36 to +74.80) |

**HT15 (the owner's variation): `mlp` - `add` and `lin` - `add`, P.** No direction predicted.
| difference | mean [95% CI] wins/n | mark | determined by the protocol? (section 9) |
|---|---|---|---|
| `mlp` - `add` | +16.88 [+13.99, +20.02] 10/10 | **WORKS** | **no**: UNCLEAR at an unstacked run's picks (-2.25 unstacked finals, -0.41 stacked finals) |
| `lin` - `add` | +27.72 [+25.37, +30.08] 10/10 | **WORKS** | yes: WORKS in every implementation; size +2.02 to +27.72 |
Descriptive (not pre-registered): `mlp` - `lin` -10.84 [-11.86, -9.73] 0/10; `mlp` - `rep` +66.35; `lin` - `rep`
+77.19. Reading: `lin` beats `add` in every implementation. Whether `mlp` beats `add` depends on which of several
recipes at 100% val the pick lands on; val at K <= 3 cannot make that choice.

**HT16 (overthinking): acc(K, K + 2) - acc(K, K), averaged over K = 1, 2, 3, per variant.** Prediction: FAILS
(accuracy falls) for every variant.
| variant | mean [95% CI] wins/n | mark | drop criterion (descriptive) |
|---|---|---|---|
| `rep` | -71.65 [-73.64, -69.71] 0/10 | **FAILS** | falls |
| `add` | -61.81 [-62.50, -61.03] 0/10 | **FAILS** | falls |
| `lin` | -56.59 [-56.79, -56.41] 0/10 | **FAILS** | falls |
| `mlp` | -57.38 [-57.70, -57.09] 0/10 | **FAILS** | falls |
The prediction holds for all four variants, and in every implementation (section 9; mean d -56.41 to -72.29).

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
- These near-tied picks are not hypothetical. An unstacked implementation of the same protocol picks `add` Adam
  0.003 / 20,000 and `mlp` Adam 0.003 / 5,000, and with these picks `mlp` - `add` is UNCLEAR (-0.41 [-2.24, +1.39]
  5/10 with the stacked runs of this table; section 9).
- Added in the repair: per-seed P (%) of the two `add` recipes with a sd near 25 points. SGD 0.03 / 20,000: 90.1, 90.9,
  81.5, 27.4, 94.0, 91.8, 84.2, 57.6, 62.5, 25.8. SGD 0.03 / 5,000: 84.7, 80.7, 79.7, 31.4, 89.1, 90.6, 69.4, 35.6,
  36.2, 27.4. Seeds 3 and 9 are at 26-31% in both; seeds 7 and 8 are at 58-63% (20,000 steps) and 36% (5,000 steps).
  Why these seeds fail was not investigated.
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
- So, for the `lin` and `mlp` loops, the "overthinking" drop is what a one-hop-per-pass machine must show:
  pi^(K+1)(s) never equals pi^K(s) (no self-loops), and pi^(K+2)(s) equals it only on a 2-cycle. The `add` loop is
  further off (38.19 vs 43.66), and `rep` much further (26.47). This was tested here, but post hoc.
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

Added in the repair (post hoc, `t4cd_r1.py kswap`, inference on the 80 saved final and shared nets; each reloaded
net reproduces its recorded acc(K, K) exactly for all 8 K: 80 of 80). On the K = 1-3 test sets, setting the K bit to
another trained value K' changes 0.01% (`lin`), 0.22% (`mlp`), 0.67% (`add`) and 12.00% (`rep`) of the predictions
(picked recipes, mean over K, K' != K and seeds). So the injected loops ignore the K input for trained values. On
K = 4-6 the never-trained bit costs more than zeroing it shows (a zero K block is also an input never seen in
training): with the bit set to K' = 3, P = 82.31 (`add`), 99.20 (`lin`), 96.59 (`mlp`), against 69.06 / 96.78 /
85.94 with the normal input and 75.33 / 98.02 / 92.66 with it zeroed. `rep`: 20.18 vs 19.59 and 19.95.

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
Best loop on val: `mlp` (order `mlp`, `lin`, `add`, `rep`), by 102 answers over `lin`. That margin is inside the
float-rounding movement of a recipe total (T3's round-2 review: median 49, max 232; unstacked vs stacked here: median
46, max 319 per loop recipe), and an unstacked run picks `lin` (section 9). Note that `plain_d5` has more val answers
than every loop.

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
**Not determined by the protocol** (section 9): with an unstacked run's picks the best loop is `lin`, and
`lin_23_T6` - `plain_d6` FAILS (-0.35 [-0.97, +0.33] 3/10 unstacked; -0.44 [-0.99, +0.00] 3/10 stacked).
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
  the three stacked runs, against 1.08-1.49 over `plain-param`. Reading: part of the T4d WORKS comes from the deeper
  control's handicap, not from the loop.
- Repair (unstacked finals, seeds 0-9, same recipes; section 9): `mlp_23_T6` - `plain_d7` +2.03 [+1.33, +2.63] 9/10
  WORKS; `mlp_23_T6` - `plain_d5` +1.22 [+0.70, +1.73] 9/10 WORKS; `plain_d5` - `plain_d7` +0.81 [+0.04, +1.64] 7/10
  WORKS. So the loop's lead over `plain-same` is 0.28-1.22 points: UNCLEAR on seeds 0-9 (+0.83) and at 80,000 steps
  (+0.28), WORKS on fresh seeds (+0.70) and unstacked (+1.22).
- Repair (stacked, `S15`): `plain_d6` (6 layers, 25,992 parameters, Adam 0.003 / 20,000, 8,847 val) tests 58.71 +-
  0.56%. `mlp_23_T6` - `plain_d6` +1.45 [+0.48, +2.27] 8/10 WORKS; `plain_d6` - `plain_d7` -0.04 [-0.73, +0.63]
  UNCLEAR; `plain_d5` - `plain_d6` +0.62 [+0.01, +1.26] WORKS.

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
| T4d repair | `plain_d6` (`plain-param` of `lin`) | 25,992 | 25,600 | 1.966e11 |
| repair, T4c | `U` stage 2 (60 runs), `U` finals (70), `S1` stage 2 (60) | as above | as above | 1.439e13, 1.067e13, 1.439e13 in all |
| repair, T4d | `U` stage 2 (75 runs), `U` finals (50), `S1` stage 2 (75), `S15` `plain_d6` stage 2 (15) and finals (10) | as above | as above | 3.881e13, 2.021e13, 3.928e13, 2.949e12, 1.966e12 in all |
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
- Repair runs: T4c `U` stage 2 8 of 60 runs diverged, `S1` stage 2 6 of 60; T4d `U` stage 2 8 of 75, `S1` stage 2
  9 of 75; all SGD 0.1. Finals (`U` 70 + 50, `S15` 10) and `S15` stage 2 (15): 0 diverged. Rows with an `error` field:
  0. A diverged net is scored at the majority-class rate, as in the recorded runs (`t3_stack.score`).

## 7. Deviations from the SPEC, with reasons
1. **Stacked training**, as in T3 (`t3_stack`; same procedure up to float rounding, scored with the frozen forward).
   The T3 reproduction check is bit-exact, so the pipeline matches T3's. Single seeds are rounding-sensitive: at the
   same recipe and seed, unstacked and stacked P differ by up to 6.77 points at `add`'s pick and up to 13.27 points at
   `mlp` Adam 0.003 / 5,000; seed means agree within 0.02-1.25 points (section 9). Only seed means should be read.
   Selection on saturated val inherits this sensitivity (section 9).
2. **T = K - 1 for K = 1 is not defined** (zero passes is not a loop). The "T = K - 1" summaries average K = 2 and 3.
3. **Per K for the extra pass counts**: SPEC asks for T = K - 1, K + 1, K + 4 "per K". I recorded them for every K in
   1..8 and summarised K = 1-3 (the HT16 range) plus a few K in the tables; all are in the log.
4. **Per-pass change** is the mean over test examples of the per-example ratio (as `t1_lib.fixed_point_ratio`);
   examples with |z_t| = 0 would be excluded and counted; there were none.
5. **Test set size for K = 7 and 8** (not given): 5,000, with T3's seed rule 80,000 + 100 s + K.
6. **T4d tie rules.** SPEC_T4 gives T4c's recipe tie rule; for T4d it says only "T3's grid". I used T4c's rule for every
   T4d arm, and for the best loop: more val answers, then fewer MACs, fewer parameters, variant order. No exact ties
   occurred in T4d (smallest gap 62 answers), so the tie rule itself had no effect. But the best-loop pick is a
   near-tie (`mlp` 8,851 vs `lin` 8,749, margin 102 of 15,000), inside the movement that float rounding causes. An
   unstacked implementation picks `lin`, and then the T4d mark is FAILS instead of WORKS (section 9). Corrected in
   the repair; the earlier text said "so the choice had no effect".
7. **Exact counts** instead of float means for selection (equal to the mean-val rule without float ties).
8. **Post-hoc additions** (labelled where they appear): the near-tied recipe runs (4.3), the hop test (4.5), the T4d
   fresh seeds and 80,000-step runs (4.9). The K-bit diagnostic (4.6) and the HT16 "falls" criterion were written into
   the code before any T4 run, but are not in SPEC_T4.
9. **Process count.** At most 2 training processes at a time. Once, an analysis command (a shell pipeline that ran
   the analysis script twice) briefly made 3 Python processes of mine (seconds; inference on JSONL only). In the
   repair, a few helper commands of a few seconds (no training) did the same; see section 1.
10. **Tie-rule reading (stated in the repair).** "Fewer steps, then the smaller lr, then SGD before Adam" is applied in
   that order. Since no lr is shared between SGD and Adam, the last clause never applies and an Adam recipe wins every
   exact tie with an SGD recipe of the same step count. This reading was coded before any T4 run. Under the other
   reading (SGD before Adam, then lr) the recorded picks are the same; the unstacked picks of `add` and `mlp` then
   equal the recorded ones too, and every T4c mark equals the recorded mark (section 9).
11. **Repair code choices.** The strict built-in check (b) (10 of 10 seeds) is in `t4cd_analyze.py`, not in
   `t4cd_extrap.py`: editing that script would change the code identity that its 210 recorded rows carry. The
   repair runs are new records (`results/t4cd_r1_*.jsonl`); no recorded row was wrong, so no file was moved to
   `results/superseded/`.

## 8. What I could not do, cut, or did not test
- Nothing was cut. T4d (secondary) and the K = 7, 8 columns were run in full; total wall clock about 32 minutes for
  the original runs and about 41 minutes for the repair runs (section 9.6 lists what the repair did not do).
- Not tested: why some recipes extrapolate far better than others with identical val (4.3); why two `add` recipes are
  bimodal across seeds; why the `add` loop's alpha goes to 0.011 in T4d but stays at 0.71 in T4c.
- Almost all pointer inputs (pi, s) for n = 6 were seen in training (T3 section 4.6: at 5,000 steps, the `lin` and
  `mlp` picks, about 0.1% of the (pi, s) pairs are unseen in expectation; at 20,000 steps about 1e-12). On unseen K
  only the K bit and the label are new. So "extrapolation" here means running more passes than trained with an input bit
  never seen in training, not generalising to new graphs.
- The near-tie threshold (50 answers) is a choice made after seeing results; a different threshold changes the counts
  of pairs in 4.3, not the per-recipe numbers.
- HT15's "better" is about extrapolation accuracy per seed; the `lin` and `mlp` loops also use more MACs per pass than
  `add` (section 5). No compute-matched comparison between the variants was run.
- T4d: the protocol's step grid is too short for this task (all arms still improving at 80,000 steps). Whether the loop
  would beat the 5-layer net with full training is unknown.

## 9. Repair after review round 1
Review: `verify/T4cd_r1/REVIEW.md` (873 RESULT numbers checked, 0 mismatches; 410 of 410 rerun rows bit-equal). It
found two blocking issues, both about whether a recorded mark is determined by the protocol. I confirmed both with my
own runs. The recorded numbers are right, so no record was superseded and `results/superseded/` is unchanged. Apart
from the review's own counts in the first sentence, every number in this section is printed by
`code/t4cd_analyze.py` (section "REPAIR ROUND 1" of `logs/t4cd_analyze.log`); `S5` and `Ur` numbers come from the
reviewer's records in `verify/T4cd_r1/`, which the analysis reads without changing them.

### 9.1 What I ran
`code/t4cd_r1.py` (docstring written before its runs; it fixes the implementations and the reading rule of section 0)
and `code/t4cd_r1_pipeline.sh`; logs and exit statuses in section 1. Records: `results/t4cd_r1_c.jsonl` (T4c),
`results/t4cd_r1_d.jsonl` (T4d), `results/t4cd_r1_kswap.jsonl`.
- `U` (unstacked): T4c stage 2 (60 runs); T4c finals at the recorded picks and at `U`'s own picks (7 recipes x 10
  seeds); T4d stage 2 of the 4 loops and of `plain_d6`, the `plain-param` control of `U`'s best loop (75 runs); T4d
  finals of `U`'s best loop and its control at `U`'s picks, and of `mlp_23_T6`, `plain_d7`, `plain_d5` at the
  recorded picks (50 runs).
- `S1` (the builder's code, one net per stack): T4c stage 2 (60 runs); T4d stage 2 of the 4 loops and of `plain_d7`
  (75 runs).
- `S15` (the builder's code and stack layout): T4d `plain_d6` stage 2 (one 15-net stack) and finals (one 10-net stack).
- The K-input check on the 80 saved T4c nets (section 4.6).
- Agreement with the reviewer's records. My `U` runs equal the reviewer's unstacked runs (`Ur`) bit for bit in every
  row with finite outputs: T4c stage 2 106 of 106, T4c finals 70 of 70, T4d stage 2 138 of 138, T4d finals 50 of 50.
  The other 26 stage-2 rows are diverged nets (SGD 0.1) with non-finite outputs in both; I score them at the
  majority-class rate, as the recorded runs do, the reviewer as 0 correct. My `S15` `plain_d6` rows equal the
  reviewer's 40 of 40. So `Ur` gives the same picks and marks as `U` below.

### 9.2 B1: HT15 `mlp` - `add` is not determined by the protocol (confirmed)
T4c picks per implementation (val K 1-3, tuning seeds, of 18,000; the recorded literal tie rule):
| implementation | `rep` | `add` | `lin` | `mlp` |
|---|---|---|---|---|
| `B15` (recorded) | Adam 0.001 / 20,000 (17,695) | SGD 0.01 / 20,000 (18,000; 2 at 18,000) | SGD 0.03 / 5,000 (18,000; 5 at 18,000) | SGD 0.01 / 5,000 (18,000; 5 at 18,000) |
| `S5` (reviewer) | Adam 0.003 / 20,000 (17,766) | as `B15` | as `B15` | as `B15` (6 at 18,000) |
| `S1` (mine) | Adam 0.003 / 20,000 (17,766) | as `B15` | as `B15` | as `B15` (6 at 18,000) |
| `U` (mine) = `Ur` | SGD 0.01 / 20,000 (17,728) | **Adam 0.003 / 20,000** (18,000; tied with SGD 0.01 / 20,000; `B15` had 17,975) | as `B15` | **Adam 0.003 / 5,000** (18,000; 6 at 18,000; `B15` had 17,993) |
- Per-recipe |total - `B15` total|: `S5` median 0 (max 22-101 by variant); `S1` median 0 (max 50-124); `U` median 4-48
  (max 105-1,618; `lin`'s 1,618 is a diverged SGD 0.1 recipe, `add`'s 805 the bimodal SGD 0.03 / 5,000 recipe).
- P at `U`'s picks (%): stacked finals `rep` 18.64, `add` 93.44, `lin` 96.78, `mlp` 93.04; `U` finals 19.89, 94.14,
  96.16, 91.89.

Marks at each implementation's picks (seeds 0-9; mean d [95% CI] wins/n where the mark changes):
| difference | `B15` (recorded) | `S5`, `S1` | `U` picks, stacked finals | `U` picks, `U` finals | determined by the protocol? |
|---|---|---|---|---|---|
| HT14 `add` - `rep` | +49.47 WORKS | +47.36 WORKS | +74.80 WORKS | +74.25 WORKS | yes |
| HT15 `mlp` - `add` | +16.88 WORKS | +16.88 WORKS | -0.41 [-2.24, +1.39] 5/10 UNCLEAR | -2.25 [-5.52, +0.78] 4/10 UNCLEAR | **no** |
| HT15 `lin` - `add` | +27.72 WORKS | +27.72 WORKS | +3.34 [+2.66, +3.96] 10/10 WORKS | +2.02 [+0.19, +3.61] 8/10 WORKS | yes (size +2.02 to +27.72) |
| HT16 `rep` | -71.65 FAILS | -70.54 FAILS | -72.29 FAILS | -71.22 FAILS | yes |
| HT16 `add` | -61.81 FAILS | -61.81 FAILS | -57.51 FAILS | -57.32 FAILS | yes |
| HT16 `lin` | -56.59 FAILS | -56.59 FAILS | -56.59 FAILS | -56.73 FAILS | yes |
| HT16 `mlp` | -57.38 FAILS | -57.38 FAILS | -56.43 FAILS | -56.41 FAILS | yes |
| `mlp` - `lin` (descriptive) | -10.84 FAILS | -10.84 FAILS | -3.74 FAILS | -4.27 FAILS | same mark |
- Mechanism (measured): `add` has 2 and `mlp` 5 or 6 recipes at exactly 18,000 of 18,000 val answers. Float
  rounding decides which recipes reach 18,000. The literal tie rule then lets an Adam recipe win, because every Adam
  lr is smaller than every SGD lr. In `U` the Adam 0.003 recipes of `add` and `mlp` reach 18,000; in `B15` they stop
  at 17,975 and 17,993.
- Under the other tie reading (steps, then SGD before Adam, then lr) `U` picks the recorded `add` and `mlp` recipes,
  and every mark equals the recorded one (HT14 +50.41 stacked / +49.19 `U`; `mlp` - `add` +16.88 / +16.36 WORKS;
  `lin` - `add` +27.72 / +27.09 WORKS; HT16 FAILS). So the HT15 `mlp` mark depends on rounding together with the
  literal tie rule.
- What changed in the text: the summary HT15 bullet, the section 3 table (new column), the 4.3 reading. The earlier
  finding "new layers on the backward path extrapolate better than plain `add`" now reads: `lin` beats `add` in every
  implementation (+2.02 to +27.72 points); whether `mlp` beats `add` depends on a recipe pick that val at K <= 3 cannot
  make.

### 9.3 B2: the T4d mark is not determined by the protocol (confirmed)
| implementation | loop picks (val of 15,000) | best loop (margin) | `plain-param` (pick, val) | best loop - `plain-param`, stacked finals | same, `U` finals |
|---|---|---|---|---|---|
| `B15` (recorded) | `rep` 7,960, `add` 8,427, `lin` 8,749, `mlp` 8,851 (all Adam 0.003 / 20,000) | `mlp` (102) | `plain_d7` Adam 0.003 / 20,000 (8,746) | +1.41 [+0.68, +2.09] 9/10 WORKS | - |
| `S5` (reviewer; `lin` and `mlp` only) | `lin` 8,749, `mlp` 8,851 | `mlp` (102) | `plain_d7` (`B15` stage 2) | +1.41 WORKS | - |
| `S1` (mine) | equal to `B15` in every loop recipe | `mlp` (102) | `plain_d7` Adam 0.003 / 20,000 (8,746, `S1` stage 2) | +1.41 WORKS | - |
| `U` (mine) = `Ur` | `rep` 7,687 (Adam 0.001), `add` 8,482, `lin` 8,793, `mlp` 8,660 (Adam 0.001) | **`lin`** (133) | `plain_d6` Adam 0.003 / 20,000 (8,736) | -0.44 [-0.99, +0.00] 3/10 FAILS | -0.35 [-0.97, +0.33] 3/10 FAILS |
- Per-loop-recipe |`U` - `B15`| total: median 46, max 319. The `B15` margin of 102 lies inside that movement.
- `plain_d6` with the builder's code and stack layout (`S15`) picks Adam 0.003 / 20,000 (8,847) and tests 58.71 +-
  0.56%; with `U` it tests 58.69 +- 0.55%.
- Robust parts: `mlp_23_T6` - `plain_d7` WORKS with stacked (+1.41) and `U` finals (+2.03 [+1.33, +2.63]);
  `mlp_23_T6` - `plain_d6` +1.45 WORKS. `lin_23_T6` does not beat its own control in either implementation.
- What changed in the text: the summary T4d bullet, the note under the T4d table (4.9), deviation 6.

### 9.4 Non-blocking items (all applied)
1. K input: the K-swap check is added to 4.6 (my own run; same numbers as the reviewer's).
2. "Every arm sits near 58-60%": now names the loop, `plain-same` and `plain-param`, and gives `rep` 53.66% and
   `plain_d25` 47.34%.
3. Loop vs `plain-same`: now "0.28-1.22 points ahead; UNCLEAR on seeds 0-9 and at 80,000 steps, WORKS on fresh seeds
   and unstacked" (summary, 4.9), with my unstacked +1.22 [+0.70, +1.73].
4. Per-seed P of the two bimodal `add` recipes: added to 4.3.
5. Tie-rule reading: stated under the section 3 picks table and in deviation 10.
6. 4.5: "for the `lin` and `mlp` loops"; `add` is further off (38.19 vs 43.66).
7. Section 8: "almost all (pi, s) inputs seen" with the 0.1% figure at 5,000 steps.
8. Built-in check (b): the strict version (10 of 10) passes (section 2, deviation 11).
9. Per-seed rounding sensitivity: added to deviation 1 (up to 13.27 points per seed; seed means within 1.25).
10. The reviewer's process note concerns the reviewer's own runs; my own process note is in section 1.

### 9.5 Verdicts before and after the repair
| item | before | after |
|---|---|---|
| HT14 `add` - `rep` (primary T4c) | WORKS | WORKS, unchanged; determined by the protocol |
| HT15 `mlp` - `add` | WORKS | WORKS as recorded, unchanged; **not determined by the protocol** (UNCLEAR at an unstacked run's picks) |
| HT15 `lin` - `add` | WORKS | WORKS, unchanged; determined by the protocol; size +2.02 to +27.72 depending on the pick |
| HT16 `rep`, `add`, `lin`, `mlp` | FAILS x 4 (prediction holds) | FAILS x 4, unchanged; determined by the protocol |
| T4d best loop - `plain-param` | WORKS | WORKS as recorded, unchanged; **not determined by the protocol** (FAILS when `lin` is picked) |
| T4d loop - `plain-same` (secondary) | UNCLEAR, described as "level" | UNCLEAR on seeds 0-9, unchanged; now described as 0.28-1.22 points ahead, WORKS on fresh seeds and unstacked |

### 9.6 What the repair did not do
- I did not define a new, rounding-proof selection rule. It would be chosen after seeing results. The pre-registered
  marks stay as recorded, with the determinacy label.
- Why one-net and five-net stacks reproduce the 15-net totals exactly in T4d but differ in a few T4c recipes (up to
  124 answers) was not investigated.
- `U` finals were run only at `U`'s picks and at the recorded picks. `S1` changes only `rep`'s T4c pick, and that
  recipe has stacked finals (4.3).
- Only the implementations listed were tried. Other faithful implementations could land on still other near-tied
  recipes (4.3 shows the range of outcomes over all near-tied pairs).

## Review round 2 notes added by the orchestrator (`verify/T4cd_r2/REVIEW.md`; no blocking issues)
The round-2 reviewer confirmed both repairs (1,607 numbers checked, 0 mismatches; 290 of 290 rerun rows bit-equal)
and every recorded mark. Notes that change how the results should be read (no recorded number or mark changed):
- **`lin` - `add` is also less settled than "determined" suggests.** `lin` WORKS in all 8 implementations checked,
  but only because `lin` always picks SGD 0.03 / 5,000, which sits at exactly 18,000 of 18,000 val answers. The
  recipe the tie rule would prefer next, SGD 0.01 / 5,000, sits 1-19 answers below it (17,981 stacked, 17,997 to
  17,999 unstacked). At that recipe, against the unstacked `add` pick, `lin` - `add` is **-16.05 [-18.55, -13.82]
  0/10 FAILS** (stacked finals of section 4.3; recomputed by the orchestrator from `results/t4cd_extrap*.jsonl`). In
  the unstacked implementation, if the `lin` pick lost one val answer it would move to Adam 0.001 / 20,000, where
  `lin` - `add` is -4.93 FAILS. So across near-tied recipes the one-layer backward path ranges from clearly better
  to clearly worse than plain re-feeding, and val at K <= 3 cannot tell which.
- The descriptive `mlp` - `lin` row does not have the same mark in every implementation (Um: +1.68 / +2.33 WORKS).
- HT16 is FAILS in every implementation, but its range widens to -46.64 to -72.29 (Uo's `add` pick).
- The implementations checked form about two rounding families, not eight independent ones.
- The determinacy rule was fixed after review round 1 had shown which marks flip, before the repair runs.
- "`mlp` beats `plain_d7` in both implementations" holds at the recorded recipes; the unstacked `mlp` pick (Adam
  0.001 / 20,000) was not run.
