# RESULT E8b: precision chosen per layer by the K-FAC model (SPEC_E8.md, section E8b)

All CPU, 1 thread, `nice -n 15`, Python `~/.venvs/orin` (torch 2.14.1), no downloads, no internet. Every number
below is printed by `code/e8b_analyze.py` from the JSONL records. Its output is saved in `logs/e8b_analyze.log`.
No literature was searched. No novelty claim is made.

**Symbols.**
- A layer's weight is an m x n matrix (out x in). W_0 = its seeded random start, W = the trained weight,
  Delta W = W - W_0. The base nets are 5 hidden layers of width 64 (6 weight matrices; layer 0 first, layer 5 =
  output layer).
- S_h, S_g = the K-FAC moments of the layer's inputs and output gradients, recorded over the last 30% of
  training. A = S_h^1/2 and B = S_g^1/2, damped by 0.01 x mean diagonal (`e6c_kfac.sqrt_pair`). G = B^T B.
- sigma_k = singular values of the whitened update B Delta W A. A component k is a pair (u_k, v_k) of lengths m
  and n, built from the k-th singular pair and balanced to equal norms (E7b). r_l = rank kept in layer l.
- b = bits per stored value, b in {2, 3, 4, 8}. Symmetric per-vector quantisation: each u_k and each v_k gets one
  fp32 scale = max |entry| / qmax, qmax = 2^(b-1) - 1 (1, 3, 7, 127). b_l = the bits of layer l.
- Bytes of one component at b bits: ceil(m b / 8) + ceil(n b / 8) + 8. For a 64 x 64 layer: 40 / 56 / 72 / 136
  bytes at b = 2 / 3 / 4 / 8.
- E_l(r, b) = |B_l (Delta W_l - What_l(r, b)) A_l|_F^2, the K-FAC predicted loss increase of layer l, measured
  after quantisation. E0 = sum_l E_l(0, b) = the value with no update stored. "predicted E" = sum_l E_l(r_l, b_l).
- beta = byte-budget fraction. Budget = floor(beta x 4 x sum_l m_l n_l) bytes: digits10 2640 / 4224 / 8448 and
  planted, global 2216 / 3545 / 7091 bytes for beta = 1/32 / 0.05 / 0.1.
- Two byte modes. **weights** (primary, E7b's accounting): seed 8 bytes + factor bytes <= budget; biases stored in
  full and not counted. **all** (secondary, for HE8): the 5 x 64 net's fp32 biases (1320 bytes on digits10, 1284
  on planted and global) are counted too.
- Arms (all are W_0 + quantised low-rank update):
  - `qb` = one precision b for all layers, ranks from E7b's greedy rule (sigma^2 per byte, rank-1 floor).
  - `qb-refit` = the ranks of `qb`; quantise U, refit V = (U_q^T G U_q + eps I)^-1 U_q^T G Delta W in the K-FAC
    metric (eps = 1e-8 tr(U_q^T G U_q) / r), then quantise V.
  - `best-fixed`, `best-fixed-refit` = the `qb` (or `qb-refit`) arm picked on val per (task, beta).
  - `qmix` = (r_l, b_l) per layer chosen by an exact dynamic programme (DP) that minimises predicted E within the
    budget (1-byte steps; r_l may be 0). `qmix-refit` = the same with E_l measured after the refit.
- Differences are test accuracy in points (100 x accuracy), paired over final seeds 0-9: mean [95% percentile
  bootstrap CI] wins/n (`common.paired_ci`). Marks: WORKS if mean >= +0.5 and CI lower > 0; FAILS if CI upper
  < +0.5; UNCLEAR otherwise; HURTS if mean <= -0.5 and CI upper < 0. HURTS implies FAILS; I write "FAILS, HURTS".
  A prediction counts as met if the WORKS / FAILS / UNCLEAR word matches.

## 1. Commands, code identities, exit statuses

Commands, run from `code/`: `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> [part]`.

| script and part | what it does | records | code identity | exit status |
|---|---|---|---|---|
| `e8b_test_bytes.py` | 91 unit tests: bytes, b-bit quantisation, refit, DP vs brute force | `logs/e8b_test_bytes.log` | - | 0, ALL PASS |
| `e8b_run.py smoke` | one net (digits10, seed 100), nothing recorded | `logs/e8b_smoke.log` | - | 0 |
| `e8b_run.py tune` | tuning seeds 100-102: 9 base nets, tables, every arm in both modes (val only), checks | `results/e8b_tune.jsonl` 837 rows, `results/e8b_tables_tune.jsonl` 9 rows | 5b7e8aaa383e5e27 | 0 (`EXIT 0`, `exit=0`) |
| `e8b_run.py final` | writes the 18 val picks first, then seeds 0-9: 30 base nets, tables, every arm (val + test), checks | `results/e8b_final.jsonl` 2808 rows, `results/e8b_tables_final.jsonl` 30 rows | 5b7e8aaa383e5e27 | 0 (`EXIT 0`, `exit=0`) |
| `e8b_diag_refit.py` (exploratory, after the runs) | locates the refit cells flagged by an extra check (section 4.7); tuning nets only, no val or test read | `results/e8b_diag_refit.jsonl` 33 rows | 82c82d3d5bc774fa | 0 (`EXIT 0`, `exit=0`) |
| `e8b_analyze.py --figure` | every number here; `figures/e8b_acc_vs_beta.png` with its data in `.csv` | `logs/e8b_analyze.log` | - | 0 |

- New code: `code/e8b_lib.py` (library), `e8b_test_bytes.py`, `e8b_run.py`, `e8b_diag_refit.py`, `e8b_analyze.py`.
  The code identity is `common.code_identity` of the script, `common.py`, `e7b_lib.py`, `e8b_lib.py`,
  `e7b_posthoc.py` and `e6c_kfac.py`. I recomputed both identities from the files after the runs; they match.
- Base nets come from `e7b_posthoc.Net` (which calls `e6c_kfac.train_record` with E6a's recipes: digits10
  lr 0.03 / 4000 steps, planted 0.03 / 4000, global 0.1 / 2000). Nothing else is trained in E8b.
- Wall clock: tune 20 s, final 69 s (sum of per-net times), at most 2 of my processes at a time.
- No row has an `error` field. No JSONL was moved to `results/superseded/`.

## 2. Built-in checks (all passed)

- **Check 1.** The dense test accuracy of all 30 final-seed base nets equals E7b's `full` rows (30/30) and E6c's
  (30/30). Extra: the dense val accuracy of the 9 tuning nets equals E7b's tuning rows (9/9).
- **Check 2.** At beta 0.05, `q8` and `q4` equal E7b's `seed+kfac-dW-q8` / `-q4` rows in ranks, bytes and test
  accuracy in 30/30 nets each. My quantised factors are also bit-identical to `e7b_lib.quantise_factors` there.
  Extra: the same holds at beta 1/32 and 0.1 (30/30 each) and for the tuning nets on val at all three betas (9/9).
- **Check 3.** 91/91 unit tests pass (hand-computed bytes, e.g. a 10 x 64 component costs 27 / 36 / 45 / 82 bytes
  at b = 2 / 3 / 4 / 8; my b-bit quantiser equals `e7b_lib.quantise_vec` bit for bit at b = 4 and 8 on 600 random
  vectors). All 2340 arm rows fit their budget; the largest (bytes - budget) is 0.
- **Check 4.** With quantisation turned off (E_l = sigma^2 tail), the DP's total tail is <= greedy's in 1170/1170
  cells (39 nets x 2 modes x 3 betas x 5 cost models: fp32 and each b). It is strictly lower in 241 cells, by up to
  40.8% (section 4.7). The measured unquantised error equals the sigma^2 tail to 8e-15 relative.
- **DP vs brute force** (unit tests): equal on a tiny 2-layer case with quantised tables from random tiny 3 x 4 and 2 x 3 layers, plain and refit, at
  every budget 0..73 bytes, and on 300 random integer cases with ties.
- **Refit vs `torch.linalg.lstsq`** (layer 1, b = 3, r = 8, in every one of the 39 nets): V differs by at most
  4.5e-8 relative (the ridge), the objective by at most 1.1e-14 relative.
- Extra: the DP's predicted E is <= every fixed arm's in 234/234 (net, mode, beta) cells (plain and refit tables
  separately), as it must be. Arm weights rebuilt from scratch reproduce the table errors exactly (gap 0).

**Pick audit (added after the results were seen).** The picks compare float means of val accuracy over the 3 tuning
seeds. Val accuracy is k / 359 on digits10, so arms with equal total correct counts can differ in the last float
digits. This happened in one primary cell: digits10, beta 0.05, weights mode. `q3-refit`, `q4-refit` and
`qmix-refit` all have 1028 correct val answers. Float rounding picked `q4-refit` as best-fixed-refit and as HE8's
best. My stated tie rule ("the earlier arm wins") applied to counts would pick `q3-refit`. The picks were frozen
before any test value was read, so the tables use the recorded picks. The other reading is given next to each
affected verdict. No other pick is count-tied with an earlier arm.

## 3. Pre-registered hypotheses (final seeds 0-9, weights mode, test accuracy)

Uncompressed 5 x 64 nets: digits10 0.963, planted 0.882, global 0.887.

### HE6 (primary): `qmix-refit` - `best-fixed-refit` at beta 0.05. Prediction: UNCLEAR on all three tasks.

| task | best-fixed-refit (val pick) | qmix-refit | best-fixed-refit | difference | mark | prediction met |
|---|---|---|---|---|---|---|
| digits10 | q4-refit | 0.957 | 0.957 | +0.0 [-0.2, +0.2] 3/10 | **FAILS** | no |
| planted | q8-refit | 0.884 | 0.885 | -0.1 [-0.3, +0.1] 3/10 | **FAILS** | no |
| global | q8-refit | 0.891 | 0.894 | -0.3 [-0.4, -0.1] 1/10 | **FAILS** | no |

- **HE6: FAILS on all three tasks.** Choosing the precision per layer with the K-FAC model adds less than half a
  point over the best single precision picked on val. The prediction said UNCLEAR; the effect is smaller than that.
- The DP did lower the predicted error: at beta 0.05, qmix-refit's predicted E is below best-fixed-refit's by 4.0%
  (digits10), 41.2% (planted) and 41.0% (global) (mean over seeds, section 4.7). Accuracy did not follow.
- **Fragile on digits10.** With the count-tied pick `q3-refit` (pick audit above), the digits10 difference is
  +0.3 [+0.0, +0.7] 5/10, **UNCLEAR**. So the digits10 mark is FAILS with the recorded pick and UNCLEAR with the
  stated tie rule; it is not WORKS under either. Planted and global are unaffected.

### HE7: the refit at 2 and 3 bits, beta 0.05. Prediction: WORKS on all three tasks.

| difference | task | A | B | A - B | mark | prediction met |
|---|---|---|---|---|---|---|
| q3-refit - q3 | digits10 | 0.953 | 0.950 | +0.3 [+0.0, +0.6] 6/10 | **UNCLEAR** | no |
| | planted | 0.805 | 0.790 | +1.5 [-1.1, +5.2] 6/10 | **UNCLEAR** | no |
| | global | 0.851 | 0.846 | +0.5 [+0.1, +1.0] 8/10 | **WORKS** | yes |
| q2-refit - q2 | digits10 | 0.738 | 0.664 | +7.3 [+2.1, +12.3] 8/10 | **WORKS** | yes |
| | planted | 0.591 | 0.562 | +2.9 [-0.7, +6.6] 6/10 | **UNCLEAR** | no |
| | global | 0.670 | 0.598 | +7.1 [+4.1, +10.0] 9/10 | **WORKS** | yes |

- **HE7: met in 3 of 6 cells.** At 2 bits the refit WORKS on digits10 and global and is UNCLEAR on planted. At
  3 bits it WORKS only on global (+0.5) and is UNCLEAR on digits10 and planted.
- The refit does not rescue 2 bits: q2-refit stays at 0.59-0.74, far below every 3-, 4- or 8-bit arm.
- The refit lowers the total predicted error at low bits (digits10 beta 0.05: predicted E / E0 0.497 -> 0.346 at
  2 bits, a 30% cut; 0.0645 -> 0.0338 at 3 bits, a 48% cut; log section 11).

### HE8: the best E8b arm (picked on val among all E8b arms) - E7b's `small-dense`. Prediction: WORKS on digits10, UNCLEAR on planted, FAILS on global.

Rival rows: `results/e7b_small.jsonl`, kind `final`, arm `small-dense`, the beta given, seeds 0-9 (E7b's picked
recipe, its recorded test values; no new training).

| beta | task | picked arm | E8b test | small-dense (width, lr, steps) | small-dense test | difference | mark | prediction met |
|---|---|---|---|---|---|---|---|---|
| 0.05 | digits10 | q4-refit | 0.957 | 9, 0.03, 8000 | 0.932 | +2.5 [+1.8, +3.1] 10/10 | **WORKS** | yes |
| 0.05 | planted | q8-refit | 0.885 | 12, 0.03, 8000 | 0.902 | -1.7 [-3.0, -0.5] 2/10 | **FAILS, HURTS** | no |
| 0.05 | global | q8-refit | 0.894 | 12, 0.03, 8000 | 0.921 | -2.7 [-3.1, -2.4] 0/10 | **FAILS, HURTS** | yes |
| 1/32 | digits10 | q3-refit | 0.941 | 6, 0.01, 8000 | 0.857 | +8.4 [+6.8, +10.5] 10/10 | **WORKS** | yes |
| 1/32 | planted | qmix | 0.881 | 9, 0.01, 4000 | 0.896 | -1.5 [-3.2, -0.3] 2/10 | **FAILS, HURTS** | no |
| 1/32 | global | q8-refit | 0.895 | 9, 0.03, 4000 | 0.919 | -2.5 [-3.1, -1.9] 0/10 | **FAILS, HURTS** | yes |

- **HE8: WORKS on digits10 at both budgets, FAILS (and HURTS) on planted and global at both budgets.** The
  prediction was right on digits10 and global and wrong on planted, where the arm loses instead of tying.
- With the count-tied pick on digits10 at 0.05 (`q3-refit`): +2.1 [+1.4, +2.9] 10/10, still WORKS.
- No compressed version of these 5 x 64 nets can do much better on planted and global, because the dense 5 x 64 net
  itself is 1.4-3.4 points below small-dense there (headroom, section 4.6). The best E8b arm is within 0.3 points of
  the dense net on planted at 0.05 and 0.7 points above it on global.

## 4. Secondary and exploratory results

### 4.1 HE8 against the other rivals (secondary; weights mode, same picked arm)

| beta | task | rival | rival test | E8b - rival | mark |
|---|---|---|---|---|---|
| 0.05 | digits10 | small-dense-q8 (width 22, lr 0.03, 2000 steps) | 0.955 | +0.2 [-0.6, +0.9] 5/10 | UNCLEAR |
| 0.05 | planted | small-dense-q8 (25, 0.01, 4000) | 0.896 | -1.2 [-1.9, -0.5] 1/10 | FAILS, HURTS |
| 0.05 | global | small-dense-q8 (25, 0.1, 4000) | 0.867 | +2.7 [-1.5, +10.4] 2/10 | UNCLEAR |
| 1/32 | digits10 | small-dense-q8 (16, 0.03, 2000) | 0.947 | -0.6 [-1.4, +0.4] 3/10 | FAILS |
| 1/32 | planted | small-dense-q8 (18, 0.01, 4000) | 0.901 | -2.0 [-3.2, -1.0] 0/10 | FAILS, HURTS |
| 1/32 | global | small-dense-q8 (18, 0.01, 8000) | 0.912 | -1.7 [-2.1, -1.3] 0/10 | FAILS, HURTS |
| 0.05 | planted | longer small-dense, `verify/E7b_r2/extra_rival.jsonl` (12, 0.01, 32000; secondary) | 0.922 | -3.7 [-5.0, -2.4] 0/10 | FAILS, HURTS |
| 0.05 | global | longer small-dense, same file (12, 0.03, 16000; exploratory) | 0.922 | -2.8 [-3.2, -2.4] 0/10 | FAILS, HURTS |

- Rows used: `results/e7b_small.jsonl` kind `final` arm `small-dense-q8`; `verify/E7b_r2/extra_rival.jsonl` kind
  `extended_rival` (field `test`, at the extended pick's steps), read-only.
- Against int8 weights trained small, the E8b arm only ties on digits10 at 0.05 and loses at 1/32. The global
  0.05 "UNCLEAR" comes from one collapsed small-dense-q8 seed (seed 8, 0.534; recorded in E7b); the E8b arm wins
  only 2 of 10 seeds there.

### 4.2 All-bytes accounting for HE8 (secondary): fp32 biases counted in every arm and in small-dense

The E8b arms were re-allocated with (budget - 8 - bias bytes) for the factors and picked on val in that mode.
Small-dense rows are E7b's, unchanged; their total (weights + biases) is over the budget by 11 bytes (planted,
global at 0.05) and 20 bytes (planted, global at 1/32). That favours small-dense slightly. No new small net was
trained.

| beta | task | picked arm | E8b total bytes / budget | E8b test | small-dense total bytes | small-dense test | difference | mark |
|---|---|---|---|---|---|---|---|---|
| 0.05 | digits10 | q3 | 4195 / 4224 | 0.942 | 4180 | 0.932 | +1.0 [+0.2, +1.9] 7/10 | WORKS |
| 0.05 | planted | qmix-refit | 3538 / 3545 | 0.883 | 3556 | 0.902 | -1.9 [-3.1, -0.7] 2/10 | FAILS, HURTS |
| 0.05 | global | q8-refit | 3457 / 3545 | 0.895 | 3556 | 0.921 | -2.6 [-3.1, -2.2] 0/10 | FAILS, HURTS |
| 1/32 | digits10 | qmix-refit | 2630 / 2640 | 0.769 | 2512 | 0.857 | -8.8 [-13.4, -3.7] 1/10 | FAILS, HURTS |
| 1/32 | planted | q3 | 2186 / 2216 | 0.760 | 2236 | 0.896 | -13.6 [-16.8, -10.6] 0/10 | FAILS, HURTS |
| 1/32 | global | qmix-refit | 2211 / 2216 | 0.875 | 2236 | 0.919 | -4.5 [-5.4, -3.6] 0/10 | FAILS, HURTS |

- With biases counted, the digits10 win survives at 0.05 (+1.0) and turns into a loss at 1/32 (-8.8): the 5 x 64
  net's biases alone take 1320 of the 2640 bytes there.
- Small-dense-q8 is far over budget in this mode (digits10 0.05: 4524 bytes against 4224); the comparisons are in
  the log (section 6.2) and are not used for any conclusion.

### 4.3 Every arm at every beta (secondary; weights mode, mean test accuracy, seeds 0-9)

| arm | digits10 1/32 | 0.05 | 0.1 | planted 1/32 | 0.05 | 0.1 | global 1/32 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| q2 | 0.666 | 0.664 | 0.664 | 0.574 | 0.562 | 0.562 | 0.610 | 0.598 | 0.598 |
| q3 | 0.938 | 0.950 | 0.955 | 0.793 | 0.790 | 0.788 | 0.849 | 0.846 | 0.845 |
| q4 | 0.922 | 0.958 | 0.961 | 0.857 | 0.856 | 0.854 | 0.884 | 0.880 | 0.879 |
| q8 | 0.717 | 0.895 | 0.961 | 0.848 | 0.885 | 0.884 | 0.895 | 0.894 | 0.888 |
| q2-refit | 0.702 | 0.738 | 0.737 | 0.578 | 0.591 | 0.598 | 0.670 | 0.670 | 0.630 |
| q3-refit | 0.941 | 0.953 | 0.956 | 0.801 | 0.805 | 0.807 | 0.854 | 0.851 | 0.850 |
| q4-refit | 0.920 | 0.957 | 0.963 | 0.862 | 0.860 | 0.860 | 0.886 | 0.883 | 0.882 |
| q8-refit | 0.717 | 0.895 | 0.960 | 0.848 | 0.885 | 0.884 | 0.895 | 0.894 | 0.888 |
| qmix | 0.922 | 0.956 | 0.961 | 0.881 | 0.885 | 0.883 | 0.890 | 0.890 | 0.888 |
| qmix-refit | 0.928 | 0.957 | 0.963 | 0.883 | 0.884 | 0.883 | 0.888 | 0.891 | 0.889 |
| best-fixed (pick) | 0.938 | 0.958 | 0.961 | 0.857 | 0.885 | 0.884 | 0.895 | 0.894 | 0.888 |
| best-fixed-refit (pick) | 0.941 | 0.957 | 0.956 | 0.862 | 0.885 | 0.884 | 0.895 | 0.894 | 0.888 |
| small-dense (E7b) | 0.857 | 0.932 | 0.949 | 0.896 | 0.902 | 0.900 | 0.919 | 0.921 | 0.912 |
| small-dense-q8 (E7b) | 0.947 | 0.955 | 0.958 | 0.901 | 0.896 | 0.887 | 0.912 | 0.867 | 0.900 |

What the table shows (descriptive):
- 2 bits is too coarse everywhere. 3 bits is the best single precision on digits10 at 1/32 (0.938; with refit
  0.941) and the worst usable one on planted (0.79) and global (0.85).
- On planted and global, every fixed precision has a floor that more bytes do not lift (q3 about 0.79 / 0.85, q4
  about 0.86 / 0.88). Only 8 bits reaches the dense net's level, and at 1/32 on planted 8 bits is short of rank
  (0.848). There, qmix (0.881) beats every fixed precision: per-layer precision helps where the best single
  precision is stuck between a floor and too little rank (section 4.4).
- The full figure: `figures/e8b_acc_vs_beta.png` (data `figures/e8b_acc_vs_beta.csv`; q2 not drawn).
- The all-bytes mode table is in the log (section 7).

### 4.4 HE6 and HE7 at the other betas (secondary; weights mode)

| comparison | beta | digits10 | planted | global |
|---|---|---|---|---|
| qmix-refit - best-fixed-refit | 1/32 | -1.3 [-2.4, -0.3] FAILS, HURTS | +2.2 [+1.0, +3.5] WORKS | -0.7 [-1.0, -0.2] FAILS, HURTS |
| | 0.1 | +0.7 [+0.3, +1.2] WORKS | -0.1 [-0.2, -0.0] FAILS | +0.0 [-0.0, +0.1] FAILS |
| q3-refit - q3 | 1/32 | +0.4 [-0.3, +1.2] UNCLEAR | +0.7 [-2.3, +4.1] UNCLEAR | +0.5 [+0.1, +0.9] WORKS |
| | 0.1 | +0.1 [-0.3, +0.4] FAILS | +2.0 [-0.9, +5.7] UNCLEAR | +0.5 [+0.1, +1.0] UNCLEAR |
| q2-refit - q2 | 1/32 | +3.6 [-4.8, +10.9] UNCLEAR | +0.5 [-3.3, +4.2] UNCLEAR | +6.1 [+2.9, +9.5] WORKS |
| | 0.1 | +7.3 [+2.4, +12.4] WORKS | +3.6 [-0.6, +7.6] UNCLEAR | +3.2 [-0.7, +7.2] UNCLEAR |

- Per-layer precision is not reliably better than the best single precision: across the 9 (task, beta) cells in
  weights mode, qmix-refit - best-fixed-refit is WORKS in 2 (planted 1/32, digits10 0.1), FAILS in 7, HURTS in 2
  of those 7.
- The refit at 4 and 8 bits changes almost nothing (q8-refit - q8 is within 0.1 points everywhere; FAILS in every
  cell; full list in log section 8).
- The all-bytes mode version of this table is in the log (section 8).

### 4.5 Chosen (r_l, b_l) per layer (secondary; qmix-refit, weights mode, final seeds)

Mean rank per layer (layer 0 first) and how many of the 10 nets used each precision:

| task | beta | layer 0 | layer 1 | layer 2 | layer 3 | layer 4 | layer 5 (output) |
|---|---|---|---|---|---|---|---|
| digits10 | 0.05 | 15.1 (4b x10) | 10.1 (4b x10) | 8.8 (4b x10) | 8.3 (4b x10) | 8.6 (4b x10) | 8.9 (4b x6, 8b x4) |
| planted | 0.05 | 12.2 (8b x10) | 12.5 (4b x7, 8b x3) | 9.4 (4b x10) | 5.5 (4b x10) | 2.7 (4b x10) | 1.0 (4b x5, 8b x5) |
| global | 0.05 | 17.8 (8b x10) | 11.3 (4b x10) | 8.0 (4b x10) | 4.5 (4b x10) | 2.0 (3b x4, 4b x6) | 1.0 (4b x8, 8b x2) |

- On planted and global the DP stores the first layer (64 x 20) at 8 bits and the deeper layers mostly at 4 bits.
  On digits10 at 0.05 it is nearly `q4` with an 8-bit output layer in 4 nets. More than one precision is used in
  4/10 (digits10), 10/10 (planted) and 10/10 (global) nets at 0.05. Every beta and `qmix` are in the log
  (section 9).

### 4.6 Headroom: dense 5 x 64 - small-dense (secondary; E7b's rows, test, paired by seed)

| task | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| digits10 | +10.6 [+9.0, +12.7] 10/10 | +3.1 [+2.5, +3.7] 10/10 | +1.3 [+0.3, +2.3] 8/10 | +0.9 [+0.2, +1.7] 7/10 |
| planted | -1.4 [-2.3, -0.5] 1/10 | -2.0 [-3.3, -0.8] 3/10 | -1.8 [-2.6, -1.1] 1/10 | -1.3 [-1.8, -0.8] 1/10 |
| global | -3.2 [-3.7, -2.7] 0/10 | -3.4 [-3.7, -3.0] 0/10 | -2.4 [-2.8, -2.0] 0/10 | -1.5 [-1.7, -1.2] 0/10 |

- On planted and global the uncompressed 5 x 64 net is below small-dense at every beta. A compressed copy that
  only matches the dense net therefore loses to small-dense. Exploratory: the best E8b arm minus the dense net is
  +0.3 [-0.2, +0.7] (planted 0.05) and +0.7 [+0.5, +0.8] (global 0.05, WORKS). On digits10 it is -0.6 [-1.0, -0.2]
  at 0.05 and -2.1 [-2.6, -1.6] at 1/32.

### 4.7 Exploratory items (added after the results were seen; no verdict depends on them)

- **DP vs greedy without quantisation.** The DP's sigma^2 tail is strictly below greedy's in 241 of 1170 cells:
  77/234 at fp32 costs, 71/234 at 8-bit costs, 26-35/234 at 2-4-bit costs. The largest gain is 40.8% (tuning net,
  planted seed 101, fp32, beta 0.05: greedy ranks [3, 1, 1, 1, 1, 1], DP ranks [5, 2, 1, 0, 0, 1]). Greedy's rank-1
  floor forces one component into every layer; the DP leaves some layers at rank 0 and spends the bytes on the
  first layers. Whether this raises accuracy for the fp32 arms of E7 was not tested.
- **Predicted error against val accuracy.** Over the 10 arms of one net, Spearman(predicted E, val) has a median
  over final seeds of -0.63 to -0.96 depending on the (task, beta) cell (log section 12). So the K-FAC error ranks
  arms roughly in the right order, but it misorders precisions on digits10. Example, beta 0.05: `q8` has the lower
  predicted E (0.0438 x E0 against 0.0645 x E0 for `q3`) but much lower test accuracy (0.895 against 0.950).
  Hypothesis, not tested: the quadratic model weights the error in a few large directions and misses that more
  rank at lower precision spreads the error better. This would explain why minimising predicted E (qmix) does not
  beat a precision picked on val (HE6).
- **Refit check (extra, not in the SPEC).** I counted the (layer, r, b) cells where the refit V, before it is
  quantised, has a larger K-FAC error than the original V with the same quantised U. This should not happen for a
  least-squares fit. It happened in 104 of 45968 cells: exactly 4 per planted and global net (26 nets), none on
  digits10. `e8b_diag_refit.py` located all 24 such cells of the tuning nets. All are the 1 x 64 output layer at
  r = 1, at each of the 4 precisions. There u is one number, so quantising it is exact up to rounding and the original factors
  reproduce Delta W to rounding (error 1.6e-30 to 6.5e-30 x E0). The SPEC's ridge eps shrinks V by 1e-8, which leaves
  1e-16 x E0. Without the ridge (`lstsq`) the error is 5.5e-34 to 2.4e-32 x E0. After V is quantised, the plain and
  refit errors agree to 4 digits in all 24 cells. So the flag is the prescribed ridge, not a bug, and it does not
  move any arm.

## 5. Costs

- Base nets: 5 x 64 MLP, 84480 weight bytes (digits10) and 70912 (planted, global); bias bytes 1320 and 1284.
  Training: digits10 4000 steps, planted 4000, global 2000 (no new training in E8b).
- The arms are post-hoc: median 0.003 s per arm row; the error tables take a median 0.68 s per net.
- Bytes used at beta 0.05 (weights mode, mean over final seeds): every arm leaves 7-48 bytes of the budget unused
  (digits10 4180-4211 of 4224; planted, global 3497-3538 of 3545). Full table in log section 11.
- Stored values (sum_l r_l (m + n)) at beta 0.05: e.g. digits10 q2 13338, q3 9498, q4 7396, q8 3906, qmix-refit
  7174; planted q8 3274, qmix-refit 4943.
- Predicted E / E0 at beta 0.05 (mean): digits10 q4 0.0144, q4-refit 0.0086, qmix-refit 0.0083; planted q8 0.0071,
  qmix-refit 0.0040; global q8 0.0099, qmix-refit 0.0058.
- Rival small-dense at the HE8 betas: digits10 width 6 (1/32) and 9 (0.05), planted and global width 9 and 12;
  4000-8000 training steps (E7b's picks; the 2000 belongs to small-dense-q8). Its weight bytes: 2352 / 3960 (digits10), 2052 / 3312 (planted, global).

## 6. Divergences and failures

- None in E8b: no training beyond the base nets, which reproduce E7b and E6c exactly. 0 error rows in the 3645 rows
  of `e8b_tune` and `e8b_final` (and in the 39 table rows and 33 diagnostic rows).
- In the rival rows (E7b, not rerun): small-dense-q8 collapsed on global at beta 0.05, seed 8 (0.534). It is counted
  in the secondary comparison of section 4.1.

## 7. Deviations from the SPEC, with reasons

- **D1. Marks.** HURTS overlaps FAILS (CI upper < 0 implies CI upper < 0.5), so I print "FAILS, HURTS" and judge
  predictions on the WORKS / FAILS / UNCLEAR word.
- **D2. Tie rule and the float tie.** The SPEC does not give a tie rule for picks. I fixed one in the code before
  any run: the highest mean val wins, ties to the earlier arm in the order q2, q3, q4, q8 (then the refit arms, then
  qmix, qmix-refit). It compared float means, so it missed one tie in correct counts (pick audit, section 2). The
  recorded picks are used; the other reading is reported next to HE6 and HE8. It changes the digits10 HE6 mark from
  FAILS to UNCLEAR.
- **D3. HE8's "all E8b arms"** are the 10 distinct arms; best-fixed and best-fixed-refit are copies of one of them.
- **D4. All-bytes accounting.** E7b's small-dense rows are used as recorded, although with biases counted they are
  11-20 bytes over budget on planted and global. Training new small nets for this secondary item was not in my
  scope; the overshoot favours the rival.
- **D5. Check 4** was run more widely than required: 5 cost models, both modes, all betas, all 39 nets.
- **D6. The refit verification** against `lstsq` was run on one layer of every net (the SPEC asks for one layer).
- Extras not in the SPEC, all labelled: the all-mode results at beta 0.1, the refit check and its diagnostic, the
  Spearman of predicted E, the best-arm-minus-dense line and the figure.

## 8. What I could not do, and what was cut

- Nothing pre-registered was cut.
- No new small-dense nets were trained for the all-bytes accounting (D4).
- The hypothesis that the quadratic model misses the benefit of more rank at low precision (section 4.7) was not
  tested. Neither was the accuracy effect of the DP allocation for fp32 factors.
- No recovery tuning of E8b arms (not in the SPEC).

## Review notes added by the orchestrator (round 1, `verify/E8b_r1/REVIEW.md`; no blocking issues)
The reviewer reran 2,379 of 2,379 sampled rows bit for bit, checked 768 numbers (one wrong, fixed above in
section 5), brute-forced the DP on the nets' own tables (816/816 cases agree), and confirmed every verdict.
Notes that qualify the conclusions:
- **HE6 on digits10 rests on an exact val tie.** q3-refit, q4-refit and qmix-refit each have 1,028 of 1,077
  correct val answers on the tuning seeds; float means differ by 2e-8. The float rule picked q4-refit (FAILS,
  +0.0); the stated tie rule would pick q3-refit (UNCLEAR, +0.3 [+0.0, +0.7]), which meets the prediction there.
  So "HE6 FAILS on all three tasks" is "FAILS on planted and global; FAILS or UNCLEAR on digits10 depending on
  an exact tie". Either way, per-layer precision adds under half a point at beta 0.05.
- **Little headroom at beta 0.05.** best-fixed-refit is already -0.6 (digits10), +0.3 (planted) and +0.7 (global)
  points from the uncompressed 5 x 64 net. Where there is headroom (beta 1/32), qmix-refit WORKS on planted
  (+2.2) and HURTS on digits10 (-1.3).
- **The K-FAC model predicts training loss, not test accuracy.** On planted and global the predicted E tracks the
  real training-loss increase (median Spearman +0.93, +0.94; reviewer, training data only), and qmix-refit has the
  lower training loss in 9-10 of 10 nets, yet test accuracy does not follow (-0.1 and -0.3 at 0.05). On digits10
  the model also misorders precisions (section 4.7). So better compression by the model's own measure need not
  mean better accuracy.
- digits10 at beta 0.1: "qmix-refit - best-fixed-refit WORKS (+0.7)" is a win over a weak val pick; against
  q4-refit it is -0.03 [-0.31, +0.25].
- **Metadata bytes are not counted** (ranks r_l and, for qmix, bit widths b_l), following E7b's accounting. With
  one byte per layer for r_l, 374 of 2,340 rows would exceed the budget (50 primary rows); the effect is at most
  one component per row.
- The DP beats greedy "mainly by dropping greedy's rank-1 floor" holds for large gains (56 of 60 cells with more
  than 5% gain) but only in 88 of the 241 strictly better cells overall.
- No verdict changed.
