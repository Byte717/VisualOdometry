# RESULT E7b: equal stored bytes (SPEC_E7.md, section E7b)

All CPU, 1 thread, `nice -n 15`, Python `~/.venvs/orin` (torch 2.14), no downloads. Every number below is
printed by `code/e7b_analyze.py` from the JSONL records (its output is saved in `logs/e7b_analyze.log`).
Revised after review round 1 (`verify/E7b_r1/REVIEW.md`, section 9) and round 2 (`verify/E7b_r2/REVIEW.md`, section 10). No verdict changed.

**Symbols.**
- A layer's weight is an m x n matrix (out x in). W_0 = its seeded random start, W = the trained weight,
  Delta W = W - W_0.
- S_h = mean h h^T over the layer's inputs; S_g = mean delta delta^T over per-example output gradients;
  both recorded over the last 30% of training (`e6c_kfac.train_record`). A = S_h^1/2, B = S_g^1/2, damped by
  0.01 x mean diagonal (`e6c_kfac.sqrt_pair`).
- sigma_k = singular values of the whitened matrix (B X A for `kfac`, X A for `act`, B X for `grad`, X for `svd`).
  r_l = rank kept in layer l.
- beta = byte-budget fraction. Budget = floor(beta x 4 x sum_l m_l n_l) bytes: digits10 2640 / 4224 / 8448 /
  16896 and planted, global 2216 / 3545 / 7091 / 14182 bytes for beta = 1/32 / 0.05 / 0.1 / 0.2.
- Bytes count weights only: 4 per fp32 value, 8 for the seed, quantisation scales, sparse indices. Biases are
  stored in full in every arm and **not counted**; their bytes are reported (section 5).
- R = recovery-tuning steps. "+ft" = the post-hoc arm picked on val (tuning seeds) among arms 1, 2, 6, 7, 8, 9,
  then recovery-tuned for R steps. `small-dense+R` = small-dense trained (its picked steps + R) steps.
- Differences are test accuracy in points (100 x accuracy), paired over final seeds 0-9: mean [95% percentile
  bootstrap CI] wins/n (`common.paired_ci`). Marks (SPEC section 0): WORKS if mean >= +0.5 and CI lower > 0;
  FAILS if CI upper < +0.5; UNCLEAR otherwise.

## 1. Commands, code identities, exit statuses

Commands, run from `code/`: `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> [part]`.

| script and part | what it does | records | code identity | exit status |
|---|---|---|---|---|
| `e7b_test_bytes.py` | 53 unit tests on tiny hand-computed cases | `logs/e7b_test_bytes.log` | - | 0, ALL PASS |
| `e7b_posthoc.py tune` | tuning seeds 100-102: 9 base nets, post-hoc arms 1-13 at 4 betas (val only), +ft grid (648 runs) | `results/e7b_posthoc_tune.jsonl`, 1116 rows | 8e9c112297135642 | 0 |
| `e7b_posthoc.py final` | seeds 0-9: 30 base nets, checks, arms 1-13 (val and test), +ft with the picked (arm, lr) | `results/e7b_posthoc_final.jsonl`, 1884 rows | 8e9c112297135642 | 0 |
| `e7b_small.py small` | small-dense, small-dense-q8, HB6's rival | `results/e7b_small.jsonl`, 1369 rows | d706696faa3d1964 | script printed `EXIT 0`, no traceback; shell exit line missing (below) |
| `e7b_small.py lora` | lora-scratch | `results/e7b_lora.jsonl`, 390 rows | d706696faa3d1964 | 0 |
| `e7b_r1_checks.py` (repair, exploratory) | tuning seeds 100-102, val only: int4 codes, the re-quantisation check, lrs beyond the +ft grid edge | `results/e7b_r1_checks.jsonl`, 39 rows | 36f0e4edb2975f0c | 0 (`EXIT 0`, `exit=0`) |
| `e7b_analyze.py` (version 2) | every table here; section 8 of the log added in the repair | `logs/e7b_analyze.log` | - | 0 |

The code identity is `common.code_identity` of the script, `common.py` and `e7b_lib.py` (plus `e6c_kfac.py` for
`e7b_posthoc.py`; plus `e7b_posthoc.py` and `e6c_kfac.py` for `e7b_r1_checks.py`). I recomputed both original
identities from the files after the runs; they match.
`small` was started in a shell chain that would run `lora` after it. To use the second allowed process, I
killed only that parent shell and started `lora` on its own. The `small` process ran to the end and printed
`EXIT 0` (printed only after all work), but the chain's `exit=` line was never written. The reviewer found this
harmless: the JSONL is complete (1369 rows) and 120 final / rival rows plus 27 tuning rows reproduce bit for bit
in the reviewer's separate reimplementation.
Wall clock: 28 minutes for all four runs (09:50-10:18), at most 2 of my processes at a time.
No JSONL was moved to `results/superseded/`. A smoke run (`e7b_posthoc.py smoke`) recorded nothing. It showed
that recovery tuning went non-finite with the SPEC's literal factor split; I fixed that before any recorded
run (deviation D1).

## 2. Built-in checks (all passed)

- Base nets: the test accuracy of all 30 final-seed base nets equals the `full` rows of
  `results/e6c_kfac.jsonl` exactly (30/30).
- Allocator: my greedy rule, given E6d's value costs (m + n) and E6d's budget, returns E6d's `kfac-greedy`
  ranks in 60/60 (task, seed, rho) cells; the test accuracy is identical in 60/60.
- Recovery tuning: the val accuracy at step 0 equals the post-hoc val accuracy in 648/648 tuning runs and
  240/240 final runs.
- One run evaluated at several step counts equals a separate shorter run (checked once: small-dense,
  planted, seed 100, 2000 steps): equal.
- Budgets: 1989/1989 post-hoc rows are within budget or the declared sign overshoot. 1950/1989 fit the
  budget. The other 39 are the sign arm at beta = 1/32 (13 nets x 3 tasks): 32 bytes over on every task (6 layer
  scales of 4 bytes + the 8-byte seed): digits10 2672 vs 2640, planted and global 2248 vs 2216. The SPEC calls
  this its natural size. All 330 trained-arm final rows fit.
- Repair checks (section 9): the first analysis script, rerun unchanged, prints the first log line for line.
  Sections 1-7 of the new log equal the old log line for line. `e7b_r1_checks.py` reproduces the recorded
  tuning rows it retrains: 6/6 re-quantisation rows and 9/9 lr-edge rows, exactly.
- Unit tests 53/53, e.g. one 64 x 64 component costs 512 / 136 / 72 bytes in fp32 / int8 / int4; a sparse
  64 x 64 delta with k = 400 costs 1600 + 512 (bitmap cheaper than 600 coordinate bytes); a sign 64 x 64 layer
  costs 516; small-dense width 9 for digits10 at beta = 0.05; rescaling a factor pair leaves the quantised
  product unchanged.

## 3. Primary hypotheses (beta = 0.05, test accuracy, final seeds 0-9)

Uncompressed 5 x 64 nets: digits10 0.963, planted 0.882, global 0.887.

| hyp | difference A - B | task | A | B | A - B (points) | mark |
|---|---|---|---|---|---|---|
| HB1 | seed+kfac-dW - kfac-W | digits10 | 0.420 | 0.181 | +23.9 [+17.8, +30.3] 10/10 | **WORKS** |
| | | planted | 0.612 | 0.556 | +5.7 [+2.1, +9.6] 8/10 | **WORKS** |
| | | global | 0.678 | 0.630 | +4.8 [-0.9, +10.5] 8/10 | **UNCLEAR** |
| HB2 | seed+kfac-dW - seed+act-dW | digits10 | 0.420 | 0.348 | +7.3 [+2.4, +11.9] 8/10 | **WORKS** |
| | | planted | 0.612 | 0.524 | +8.8 [+5.0, +12.8] 10/10 | **WORKS** |
| | | global | 0.678 | 0.580 | +9.8 [+5.5, +13.9] 9/10 | **WORKS** |
| HB3 | seed+kfac-dW - seed+svd-dW | digits10 | 0.420 | 0.353 | +6.7 [+0.7, +12.8] 8/10 | **WORKS** |
| | | planted | 0.612 | 0.543 | +7.0 [+2.4, +11.7] 8/10 | **WORKS** |
| | | global | 0.678 | 0.595 | +8.3 [+4.0, +12.1] 9/10 | **WORKS** |
| HB4 | seed+kfac-dW-lg - seed+kfac-dW | digits10 | 0.433 | 0.420 | +1.3 [-0.9, +4.4] 4/10 | **UNCLEAR** |
| | | planted | 0.616 | 0.612 | +0.3 [-2.4, +2.6] 6/10 | **UNCLEAR** |
| | | global | 0.677 | 0.678 | -0.1 [-2.8, +3.1] 4/10 | **UNCLEAR** |
| HB5 | seed+kfac-dW-q8 - seed+kfac-dW | digits10 | 0.895 | 0.420 | +47.5 [+42.0, +52.7] 10/10 | **WORKS** |
| | | planted | 0.885 | 0.612 | +27.3 [+23.5, +31.0] 10/10 | **WORKS** |
| | | global | 0.894 | 0.678 | +21.6 [+16.4, +26.7] 10/10 | **WORKS** |

- **HB1** (seed + update vs compressing W in the same metric, same allocator): WORKS on digits10 and planted,
  UNCLEAR on global.
- **HB2** (the output-gradient side on deltas): WORKS on all three tasks.
- **HB3** (any metric vs the delta's own spectrum): WORKS on all three tasks.
- **HB4** (loss-greedy vs sigma^2-greedy): UNCLEAR on all three tasks.
- **HB5** (int8 factors, about 3.7 x the rank, vs fp32 factors): WORKS on all three tasks.
- At beta = 0.05 the fp32 low-rank arms are very short of rank: 5 x 64 layers mostly at rank 1-2 (section 5),
  so every fp32 low-rank arm (arms 1-7) is far below the full net: from 0.181 (`kfac-W`, digits10) to 0.775
  (`seed+grad-dW`, global); `seed+kfac-dW` itself is at 0.420 / 0.612 / 0.678.

**HB6** (+ft with R = 1000 minus small-dense trained (picked steps + 1000) steps; prediction: FAILS on planted
and global, UNCLEAR on digits10):

| task | picked arm (val) | ft lr | +ft test | small-dense steps | small-dense+1000 test | difference | mark |
|---|---|---|---|---|---|---|---|
| digits10 | seed+kfac-dW-q4 | 0.01 | 0.958 | 8000 + 1000 | 0.918 | +4.0 [+1.8, +7.2] 9/10 | **WORKS** |
| planted | seed+kfac-dW-q8 | 0.001 | 0.907 | 8000 + 1000 | 0.903 | +0.3 [-0.6, +1.5] 6/10 | **UNCLEAR** |
| global | seed+kfac-dW-q8 | 0.001 | 0.913 | 8000 + 1000 | 0.923 | -1.0 [-1.3, -0.8] 0/10 | **FAILS** |

- **HB6: WORKS on digits10, UNCLEAR on planted, FAILS on global.** The prediction was wrong on digits10 and
  on planted, right on global.
- **On digits10 the win comes before recovery tuning, not from it** (corrected in review round 1). The picked
  int4 post-hoc arm, untuned, already beats the rival by +4.0 [+1.8, +7.2] 9/10, and small-dense at its picked
  steps by +2.6 [+1.7, +3.4] 9/10. Tuning adds +0.0 [+0.0, +0.1] 1/10 (the +ft test equals the untuned test
  exactly in 9 of 10 seeds). On planted, tuning moves the picked int8 arm from -1.9 [-2.8, -0.9] 1/10 against the
  rival to +0.3 (UNCLEAR). On global it moves it from -2.9 [-3.2, -2.6] 0/10 to -1.0 (FAILS). So the SPEC's
  question "does a short recovery fine-tune let a post-hoc method catch a net trained small?" has this answer
  at beta 0.05: not needed on digits10, no on global, and on planted a tie only against the SPEC's rival
  (steps grid up to 8000). Against a planted rival whose steps are picked on val from a longer grid (16000 and
  32000 steps added; exploratory, review round 2) the planted answer is no: +ft minus that rival is
  -1.6 [-2.5, -0.8] 2/10, and longer recovery tuning does not help +ft (section 10). (When biases are counted,
  in the exploratory check of section 4.6, the digits10 win does need tuning. Against small-dense-q8, which has
  the same weight bytes stored as int8, the digits10 +ft arm only ties: +0.3 [-0.6, +1.2] 6/10, UNCLEAR.)
  The decomposition (exploratory; the HB6 verdicts are unchanged):

  | task | picked arm | untuned test | +ft test | +ft - untuned | untuned - small-dense+1000 | untuned - small-dense (picked steps) |
  |---|---|---|---|---|---|---|
  | digits10 | seed+kfac-dW-q4 | 0.958 | 0.958 | +0.0 [+0.0, +0.1] 1/10 | +4.0 [+1.8, +7.2] 9/10 WORKS | +2.6 [+1.7, +3.4] 9/10 WORKS |
  | planted | seed+kfac-dW-q8 | 0.885 | 0.907 | +2.2 [+1.4, +3.0] 10/10 | -1.9 [-2.8, -0.9] 1/10 FAILS | -1.7 [-2.9, -0.6] 2/10 FAILS |
  | global | seed+kfac-dW-q8 | 0.894 | 0.913 | +1.9 [+1.6, +2.2] 10/10 | -2.9 [-3.2, -2.6] 0/10 FAILS | -2.7 [-3.1, -2.4] 0/10 FAILS |

- Read with two caveats. (1) On digits10 the rival lost one seed at the extra steps: seed 1 fell from 0.925
  (8000 steps) to 0.797 (9000 steps). Against small-dense at its own picked steps the +ft arm still wins
  (+2.6 [+1.8, +3.4] 9/10, exploratory). (2) Biases are not counted. The +ft arm keeps the 5 x 64 net's
  biases (1320 bytes on digits10, 1284 on planted and global); small-dense at beta 0.05 has 220 / 244. The
  uncounted difference is 1100 bytes = 26.0% of the 4224-byte budget (digits10) and 1040 bytes = 29.3% of the
  3545-byte budget (planted, global). On digits10 the +ft arm stores 4202 + 1320 = 5522 bytes in total against
  3960 + 220 = 4180 for small-dense. The bias-inclusive check in section 4.6 (exploratory) keeps a digits10 win
  when the +ft arm has slightly fewer total bytes than small-dense.
- Compute is not matched. The +ft arm used the full net's training (4000 steps of a 5 x 64 net on digits10
  and planted, 2000 on global) plus R steps on the factors. Small-dense used 9000 steps of a width-9 or
  width-12 net.

## 4. Secondary and exploratory results

### 4.1 Every arm at every beta (secondary; mean test accuracy, seeds 0-9)

`-` = not run (sign+kfac needs beta >= 0.05; lora-scratch at beta = 1/32 cannot give every layer rank 1).

| digits10 (full 0.963) | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 1 kfac-W | 0.095 | 0.181 | 0.336 | 0.681 |
| 2 kfac-W-lg | 0.095 | 0.191 | 0.246 | 0.320 |
| 3 seed+svd-dW | 0.244 | 0.353 | 0.580 | 0.908 |
| 4 seed+act-dW | 0.209 | 0.348 | 0.480 | 0.863 |
| 5 seed+grad-dW | 0.156 | 0.298 | 0.447 | 0.832 |
| 6 seed+kfac-dW | 0.290 | 0.420 | 0.663 | 0.907 |
| 7 seed+kfac-dW-lg | 0.329 | 0.433 | 0.706 | 0.904 |
| 8 seed+kfac-dW-q8 | 0.717 | 0.895 | 0.961 | 0.962 |
| 9 seed+kfac-dW-q4 | 0.922 | 0.958 | 0.961 | 0.962 |
| 10 seed+sign-dW | 0.861 | 0.861 | 0.861 | 0.861 |
| 11 seed+sign+kfac-dW | - | 0.877 | 0.905 | 0.943 |
| 12 seed+sparse-dW | 0.593 | 0.752 | 0.891 | 0.950 |
| 13 seed+obs-dW | 0.474 | 0.618 | 0.833 | 0.946 |
| 16 +ft, R = 250 | 0.939 | 0.959 | 0.961 | 0.962 |
| 16 +ft, R = 1000 | 0.944 | 0.958 | 0.961 | 0.962 |
| 14 small-dense | 0.857 | 0.932 | 0.949 | 0.954 |
| small-dense+250 | 0.856 | 0.933 | 0.949 | 0.954 |
| small-dense+1000 | 0.854 | 0.918 | 0.949 | 0.954 |
| 14 small-dense-q8 | 0.947 | 0.955 | 0.958 | 0.961 |
| 15 lora-scratch | - | 0.909 | 0.935 | 0.948 |

| planted (full 0.882) | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 1 kfac-W | 0.501 | 0.556 | 0.800 | 0.879 |
| 2 kfac-W-lg | 0.501 | 0.545 | 0.655 | 0.739 |
| 3 seed+svd-dW | 0.515 | 0.543 | 0.664 | 0.851 |
| 4 seed+act-dW | 0.515 | 0.524 | 0.748 | 0.877 |
| 5 seed+grad-dW | 0.531 | 0.603 | 0.751 | 0.868 |
| 6 seed+kfac-dW | 0.544 | 0.612 | 0.834 | 0.884 |
| 7 seed+kfac-dW-lg | 0.552 | 0.616 | 0.717 | 0.734 |
| 8 seed+kfac-dW-q8 | 0.848 | 0.885 | 0.884 | 0.882 |
| 9 seed+kfac-dW-q4 | 0.857 | 0.856 | 0.854 | 0.854 |
| 10 seed+sign-dW | 0.639 | 0.639 | 0.639 | 0.639 |
| 11 seed+sign+kfac-dW | - | 0.743 | 0.837 | 0.884 |
| 12 seed+sparse-dW | 0.546 | 0.606 | 0.755 | 0.861 |
| 13 seed+obs-dW | 0.575 | 0.628 | 0.742 | 0.848 |
| 16 +ft, R = 250 | 0.904 | 0.906 | 0.903 | 0.910 |
| 16 +ft, R = 1000 | 0.907 | 0.907 | 0.910 | 0.913 |
| 14 small-dense | 0.896 | 0.902 | 0.900 | 0.895 |
| small-dense+250 | 0.895 | 0.917 | 0.900 | 0.898 |
| small-dense+1000 | 0.899 | 0.903 | 0.904 | 0.891 |
| 14 small-dense-q8 | 0.901 | 0.896 | 0.887 | 0.884 |
| 15 lora-scratch | - | 0.866 | 0.877 | 0.882 |

| global (full 0.887) | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 1 kfac-W | 0.499 | 0.630 | 0.898 | 0.895 |
| 2 kfac-W-lg | 0.499 | 0.618 | 0.857 | 0.877 |
| 3 seed+svd-dW | 0.611 | 0.595 | 0.758 | 0.858 |
| 4 seed+act-dW | 0.509 | 0.580 | 0.783 | 0.890 |
| 5 seed+grad-dW | 0.676 | 0.775 | 0.886 | 0.887 |
| 6 seed+kfac-dW | 0.678 | 0.678 | 0.887 | 0.893 |
| 7 seed+kfac-dW-lg | 0.684 | 0.677 | 0.828 | 0.829 |
| 8 seed+kfac-dW-q8 | 0.895 | 0.894 | 0.888 | 0.888 |
| 9 seed+kfac-dW-q4 | 0.884 | 0.880 | 0.879 | 0.878 |
| 10 seed+sign-dW | 0.754 | 0.754 | 0.754 | 0.754 |
| 11 seed+sign+kfac-dW | - | 0.819 | 0.869 | 0.889 |
| 12 seed+sparse-dW | 0.601 | 0.639 | 0.786 | 0.878 |
| 13 seed+obs-dW | 0.682 | 0.721 | 0.819 | 0.870 |
| 16 +ft, R = 250 | 0.915 | 0.912 | 0.934 | 0.916 |
| 16 +ft, R = 1000 | 0.921 | 0.913 | 0.941 | 0.918 |
| 14 small-dense | 0.919 | 0.921 | 0.912 | 0.902 |
| small-dense+250 | 0.920 | 0.923 | 0.913 | 0.905 |
| small-dense+1000 | 0.923 | 0.923 | 0.912 | 0.903 |
| 14 small-dense-q8 | 0.912 | 0.867 | 0.900 | 0.892 |
| 15 lora-scratch | - | 0.791 | 0.858 | 0.893 |

What the table shows (descriptive):
- At beta 1/32 with fp32 factors, `kfac-W` cannot give every layer rank 1, so at least one layer is zero and
  the net outputs a constant (0.095, 0.501, 0.499). Seed arms still have W_0 in such layers.
- At beta <= 0.05 the best post-hoc arm without tuning is int4 or int8 factors on every task. On digits10 at
  beta 1/32 the 1-bit sign delta (0.861) comes second, above int8 factors (0.717).
- int4 factors stop improving early: planted stays at 0.854-0.857 and global at 0.878-0.884 at every beta.
  That is below int8 from beta 0.05 on (planted) and at every beta (global). Hypothesis: the 15-level
  quantisation error (symmetric int4, codes -7..7; all 15 occur, section 9) is a floor; not tested.
- In mean test accuracy, small-dense is above every post-hoc arm without tuning on planted and global at
  every beta.

### 4.2 HB1-HB5 at beta = 0.1 (secondary)

| hyp | digits10 | planted | global |
|---|---|---|---|
| HB1 seed+kfac-dW - kfac-W | +32.7 [+29.5, +35.8] 10/10 WORKS | +3.4 [+1.5, +5.6] 9/10 WORKS | -1.0 [-2.4, +0.4] 3/10 FAILS |
| HB2 seed+kfac-dW - seed+act-dW | +18.3 [+12.0, +23.0] 9/10 WORKS | +8.6 [+5.7, +12.1] 10/10 WORKS | +10.5 [+9.0, +12.0] 10/10 WORKS |
| HB3 seed+kfac-dW - seed+svd-dW | +8.3 [+1.9, +14.9] 8/10 WORKS | +17.0 [+12.6, +21.6] 10/10 WORKS | +12.9 [+7.3, +19.0] 10/10 WORKS |
| HB4 seed+kfac-dW-lg - seed+kfac-dW | +4.3 [+0.8, +8.0] 7/10 WORKS | -11.7 [-18.7, -4.9] 1/10 FAILS | -6.0 [-11.7, -1.7] 0/10 FAILS |
| HB5 seed+kfac-dW-q8 - seed+kfac-dW | +29.8 [+26.4, +33.4] 10/10 WORKS | +5.0 [+3.6, +7.0] 10/10 WORKS | +0.1 [-0.6, +0.9] 4/10 UNCLEAR |

On global, compressing W itself catches up at beta 0.1 (as E6a found at rho >= 0.2): `kfac-W` 0.898 vs
`seed+kfac-dW` 0.887. The loss-greedy allocator turns harmful as the budget grows on planted and global
(also at beta 0.2: -15.0 and -6.4 points, exploratory). It moves rank from the first layers to later ones
(planted beta 0.2 mean ranks [5.1, 3.7, 4.5, 8.9, 6.4, 1.0] vs greedy's [10.4, 8.3, 5.8, 3.7, 2.1, 1.0]).
Why the one-step loss measurement misleads here is a hypothesis (errors not additive across layers, as LEMS
reports); I did not test it.

### 4.3 Sparse deltas with indices counted, vs arm 6 (secondary)

| comparison | task | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| seed+sparse-dW - seed+kfac-dW | digits10 | +30.3 [+26.0, +34.4] WORKS | +33.2 [+27.2, +39.2] WORKS | +22.8 [+18.9, +26.9] WORKS | +4.3 [+3.1, +5.6] WORKS |
| | planted | +0.2 [-2.9, +2.9] UNCLEAR | -0.7 [-5.0, +4.1] UNCLEAR | -7.8 [-12.3, -3.9] FAILS | -2.3 [-3.4, -1.4] FAILS |
| | global | -7.6 [-12.5, -3.3] FAILS | -3.8 [-11.4, +4.2] UNCLEAR | -10.2 [-15.8, -5.3] FAILS | -1.5 [-2.0, -1.2] FAILS |
| seed+obs-dW - seed+kfac-dW | digits10 | +18.4 [+13.4, +22.7] WORKS | +19.7 [+13.0, +26.3] WORKS | +17.1 [+13.2, +21.1] WORKS | +3.9 [+2.7, +5.0] WORKS |
| | planted | +3.2 [-1.4, +7.4] UNCLEAR | +1.5 [-3.3, +6.3] UNCLEAR | -9.2 [-14.2, -4.9] FAILS | -3.7 [-5.6, -2.0] FAILS |
| | global | +0.4 [-4.4, +5.4] UNCLEAR | +4.3 [-2.7, +10.6] UNCLEAR | -6.8 [-10.2, -3.9] FAILS | -2.4 [-3.7, -1.3] FAILS |

With indices counted, a sparse delta beats the K-FAC low-rank delta at every beta on digits10 and loses or
ties on planted and global. The diagonal K-FAC saliency (`obs`) is worse than plain magnitude on digits10 at
beta <= 0.1 (e.g. -13.4 [-16.7, -10.1] at 0.05) and better on global at beta <= 0.05 (+8.1 [+4.0, +13.0] at
0.05) (exploratory, full table in the log).

### 4.4 1-bit deltas (secondary)

| comparison | digits10 | planted | global |
|---|---|---|---|
| seed+sign-dW - seed+kfac-dW, beta 1/32 | +57.1 [+52.1, +62.1] 10/10 WORKS | +9.6 [+6.1, +13.0] 10/10 WORKS | +7.6 [+1.3, +14.8] 8/10 WORKS |
| seed+sign+kfac-dW - seed+kfac-dW, beta 0.05 (exploratory) | +45.7 [+39.0, +51.7] WORKS | +13.1 [+11.1, +15.1] WORKS | +14.1 [+9.1, +19.2] WORKS |

At its natural size (32 bytes over the 1/32 budget), the sign delta keeps 0.861 / 0.639 / 0.754, far above
fp32 low-rank factors at the same budget. It is below int4 factors on every task (0.922 / 0.857 / 0.884), below
int8 factors on planted and global (0.848, 0.895) and above them on digits10 (0.717).

### 4.5 Nets trained at the budget (secondary)

| comparison | task | 1/32 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| small-dense-q8 - small-dense | digits10 | +9.0 [+7.1, +11.4] WORKS | +2.3 [+1.9, +2.7] WORKS | +0.9 [+0.2, +1.6] WORKS | +0.7 [-0.2, +1.5] UNCLEAR |
| | planted | +0.5 [-0.2, +1.1] UNCLEAR | -0.6 [-2.1, +0.9] UNCLEAR | -1.3 [-2.0, -0.6] FAILS | -1.1 [-2.0, -0.3] FAILS |
| | global | -0.8 [-1.1, -0.5] FAILS | -5.4 [-12.9, -1.5] FAILS | -1.2 [-1.6, -0.7] FAILS | -1.0 [-1.5, -0.5] FAILS |
| lora-scratch - small-dense | digits10 | not run | -2.3 [-3.3, -1.4] FAILS | -1.4 [-2.5, -0.5] FAILS | -0.6 [-1.3, +0.2] FAILS |
| | planted | not run | -3.6 [-5.1, -1.9] FAILS | -2.3 [-3.1, -1.3] FAILS | -1.3 [-2.0, -0.6] FAILS |
| | global | not run | -13.1 [-14.2, -11.8] FAILS | -5.3 [-6.0, -4.7] FAILS | -0.9 [-1.5, -0.4] FAILS |

- int8 weights (2 to 2.7 x the width) help only on digits10. On global at beta 0.05 one seed of small-dense-q8
  failed in training (seed 8: 0.534, fp32 val 0.536 before quantisation, lr 0.1 picked on val).
- lora-scratch is below small-dense in every cell that ran (as in E6f). Its uniform rank leaves budget unused
  (e.g. digits10 beta 0.1: rank 2, 5720 of 8448 bytes). Its picked steps sit at the grid maximum (8000) in
  5 of 9 cells, and once (planted beta 0.1) at the corner, lr 0.003 / 8000 steps. Small-dense's picked steps
  also sit at the grid maximum (8000) in 5 of 12 cells, the same rate. These include all three beta 0.05 cells
  that set the HB6 rival (digits10, planted, global; lr 0.03 in each). Small-dense's picks sit at the corner
  (lowest lr, most steps) in 2 of 12 cells. Both arms may be slightly under-tuned. For HB6 this matters
  little on digits10 and global: more steps did not help small-dense much on digits10 (0.932 / 0.933 / 0.918
  at the picked steps, +250, +1000) or global (0.921 / 0.923 / 0.923). On planted it matters: +250 steps gave
  0.917 and +1000 gave 0.903, and the review-round-2 check (section 10) found that planted small-dense keeps
  improving past the grid. Picked on val from a longer grid, it trains 32000 steps, reaches 0.922 test, and
  beats the +ft arm by 1.6 points.

### 4.6 Recovery tuning at every beta, and checks on HB6 (secondary and exploratory)

The +ft pick (joint over arm and lr, on val, tuning seeds): int4 factors on digits10 at beta <= 0.1, int8 at
0.2; int8 on planted and global at beta <= 0.05; `kfac-W` (no seed) on planted and global at beta >= 0.1.
A pick on post-hoc val alone would have chosen the same arm in 18 of 24 (task, beta, R) cells, including the
three primary cells.

| task | beta | R | +ft arm | +ft | small-dense+R | +ft - small-dense+R | mark | +ft - same arm before tuning |
|---|---|---|---|---|---|---|---|---|
| digits10 | 1/32 | 1000 | seed+kfac-dW-q4 | 0.944 | 0.854 | +9.1 [+7.4, +11.1] 10/10 | WORKS | +2.3 [+1.5, +3.1] |
| digits10 | 0.1 | 1000 | seed+kfac-dW-q4 | 0.961 | 0.949 | +1.2 [+0.1, +2.4] 7/10 | WORKS | +0.0 [+0.0, +0.1] |
| digits10 | 0.2 | 1000 | seed+kfac-dW-q8 | 0.962 | 0.954 | +0.8 [+0.1, +1.6] 7/10 | WORKS | +0.0 [+0.0, +0.0] |
| planted | 1/32 | 1000 | seed+kfac-dW-q8 | 0.907 | 0.899 | +0.8 [+0.2, +1.5] 8/10 | WORKS | +5.9 [+4.5, +7.7] |
| planted | 0.1 | 1000 | kfac-W | 0.910 | 0.904 | +0.6 [-0.2, +1.4] 9/10 | UNCLEAR | +11.0 [+8.8, +13.5] |
| planted | 0.2 | 1000 | kfac-W | 0.913 | 0.891 | +2.2 [+1.6, +2.9] 10/10 | WORKS | +3.4 [+2.5, +4.3] |
| global | 1/32 | 1000 | seed+kfac-dW-q8 | 0.921 | 0.923 | -0.2 [-0.6, +0.2] 4/10 | FAILS | +2.6 [+2.2, +3.1] |
| global | 0.1 | 1000 | kfac-W | 0.941 | 0.912 | +2.9 [+2.7, +3.2] 10/10 | WORKS | +4.3 [+3.1, +5.8] |
| global | 0.2 | 1000 | kfac-W | 0.918 | 0.903 | +1.5 [+1.1, +1.9] 10/10 | WORKS | +2.3 [+1.9, +2.7] |

R = 250 gives the same marks as R = 1000 in every cell except planted beta 0.05 (FAILS, -1.1 [-1.6, -0.7],
against a rival that is better at 8250 steps, 0.917, than at 8000 or 9000 steps); all cells are in the log. On digits10 at beta
0.05 and 0.1, tuning the int4 factors changed almost nothing (+0.0 points).

Why tuning does nothing for int4 on digits10 (exploratory check added in the repair, `e7b_r1_checks.py`;
tuning seeds 100-102, val only; digits10, beta 0.05, lr 0.01, R = 1000):
- Little signal is left. The training loss is already 0.0008-0.0027 before tuning. Tuning changes each factor
  matrix by at most 2.6% (relative Frobenius norm; the largest change per net is 1.9-2.6%).
- Re-quantisation removes most of what is left. After tuning, 0 of 22188 int4 codes change (3 nets); only
  the per-vector scales move (the largest scale change per net is 2.4-4.6%). Mean val: post-hoc 0.9526,
  tuned with unquantised factors 0.9573 (+0.46 points), tuned and re-quantised 0.9536 (+0.09 points).
  Post-hoc factors with the tuned biases give 0.9526, the same as post-hoc.
- For comparison, int8 at the same setting: 9624 of 11700 codes change, and re-quantised val gains +5.20
  points (unquantised +5.48).
So both parts of the old hypothesis hold on tuning seeds: little signal is left, and tuning moves no int4 code
(re-quantisation keeps only the scale changes). The reviewer's own check (`verify/E7b_r1/check_q4ft_out.txt`)
gives the same val numbers.

The +ft lr picks at beta 0.05 sit at a grid edge: 0.01 on digits10, 0.001 on planted and global. Exploratory
check (same script; tuning seeds, val only, R = 1000; the recorded edge lr reproduces the recorded val in 9/9
runs):

| task | picked arm | lr | mean val | note |
|---|---|---|---|---|
| digits10 | seed+kfac-dW-q4 | 0.01 | 0.9536 | recorded pick |
| digits10 | seed+kfac-dW-q4 | 0.03 | 0.9554 | beyond the grid (+0.2 points; one seed moves) |
| planted | seed+kfac-dW-q8 | 0.001 | 0.9077 | recorded pick |
| planted | seed+kfac-dW-q8 | 0.0003 / 0.0001 | 0.9070 / 0.9051 | beyond the grid |
| global | seed+kfac-dW-q8 | 0.001 | 0.9087 | recorded pick |
| global | seed+kfac-dW-q8 | 0.0003 / 0.0001 | 0.9046 / 0.9006 | beyond the grid |

On planted and global, val falls below the lower edge, so lr 0.001 is the best of the five lrs on val. A
smaller lr is unlikely to move the planted HB6 mark (val evidence only; test was not read for these lrs). On
digits10 lr 0.03 raises mean val by 0.2 points (2 of 359 val examples, on one seed).

Which part wins in the other +ft cells (exploratory; decomposition table in log section 8.1). On digits10 the
untuned arm already beats small-dense+1000 at every beta. Tuning adds +2.3 at 1/32 and +0.0 at 0.05, 0.1 and 0.2.
In the four other cells where +ft WORKS against small-dense+1000, the untuned arm loses to the rival, so the
win comes from tuning: planted 1/32 (untuned -5.1, +ft +0.8), planted 0.2 (-1.2, +2.2), global 0.1 (-1.4,
+2.9) and global 0.2 (-0.8, +1.5).

Exploratory rivals for HB6 at beta 0.05 (not the pre-registered rival):

| task | rival | rival test | +ft (R = 1000) - rival | mark |
|---|---|---|---|---|
| digits10 | small-dense (8000 steps) | 0.932 | +2.6 [+1.8, +3.4] 9/10 | WORKS |
| digits10 | small-dense-q8 | 0.955 | +0.3 [-0.6, +1.2] 6/10 | UNCLEAR |
| planted | small-dense (8000 steps) | 0.902 | +0.5 [-0.3, +1.3] 4/10 | UNCLEAR |
| planted | small-dense+250 | 0.917 | -1.0 [-1.5, -0.6] 1/10 | FAILS |
| global | small-dense (8000 steps) | 0.921 | -0.9 [-1.1, -0.6] 0/10 | FAILS |

**Bias-inclusive check** (exploratory, added after seeing the results): +ft (R = 1000) at beta 1/32 against
small-dense at beta 0.05, two arms with about equal total bytes (weights + biases).

| task | +ft arm at 1/32 | +ft total bytes | small-dense total bytes | +ft | small-dense | difference | mark |
|---|---|---|---|---|---|---|---|
| digits10 | seed+kfac-dW-q4 | 3942 | 4180 | 0.944 | 0.932 | +1.2 [+0.5, +2.1] 8/10 | WORKS |
| planted | seed+kfac-dW-q8 | 3423 | 3556 | 0.907 | 0.902 | +0.5 [-0.3, +1.5] 4/10 | UNCLEAR |
| global | seed+kfac-dW-q8 | 3457 | 3556 | 0.921 | 0.921 | -0.0 [-0.3, +0.3] 5/10 | FAILS |

So on digits10 the +ft arm is ahead of small-dense even when biases are counted; on planted and global it is
level at best. Here, unlike in HB6, the digits10 win needs recovery tuning (added in the repair, log 8.1). The
same int4 arm at 1/32 untuned (0.922) is below small-dense at 0.05: -1.0 [-2.2, -0.1] 2/10 (FAILS). Tuning
raises it to +1.2. Untuned, planted is at -5.4 [-6.8, -4.0] and global at -2.6 [-3.1, -2.2].

### 4.7 Other exploratory paired differences (full list in `logs/e7b_analyze.log`)

- The output-gradient side alone (`seed+grad-dW` - `seed+svd-dW`) WORKS on global at every beta (+18.0
  [+13.3, +22.3] at 0.05) and FAILS on digits10 at every beta (-5.5 [-10.4, -0.6] at 0.05). At beta 0.05 on
  global, `seed+grad-dW` (0.775) is above `seed+kfac-dW` (0.678).
- int4 vs int8 factors: int4 WORKS on digits10 at beta 1/32 and 0.05 (+20.4, +6.3). It FAILS on planted
  from beta 0.05 up and on global at every beta.
- HB1-HB5 at beta 1/32 and 0.2 are in the log. HB1 at 0.2 FAILS on global (-0.1 [-0.4, +0.2]); HB5 at 0.2
  FAILS on planted and global (int8 then has no rank to gain).

## 5. Costs

- Full 5 x 64 nets: 84480 weight bytes (digits10) and 70912 (planted, global); bias bytes 1320 and 1284.
  Base recipes: digits10 lr 0.03 / 4000 steps, planted 0.03 / 4000, global 0.1 / 2000.
- Mean ranks at beta 0.05 (layer 0 first, output layer last), from the costs table in the log:
  - digits10: `seed+kfac-dW` [2.0, 1.3, 1.0, 1.0, 1.1, 2.6], 4054 of 4224 bytes; `-q8` [6.5, 5.5, 5.0, 4.8, 4.9,
    6.6], 4180 bytes; `-q4` [15.5, 10.5, 8.9, 8.5, 8.6, 10.0], 4202 bytes.
  - planted: `seed+kfac-dW` [3, 1, 1, 1, 1, 1], 3324 of 3545 bytes; `-q8` [9.4, 7.8, 5.7, 3.3, 2.1, 1.0].
  - global: `seed+kfac-dW` [3, 1, 1, 1, 1, 1], 3324 bytes; `-q8` [13.8, 6.3, 5.0, 2.7, 2.0, 1.0].
- Leftover budget (mean over seeds): at most 3 bytes for the sparse arms; up to 246 bytes for fp32 low-rank
  arms (one fp32 component costs 512 bytes in a 64 x 64 layer); the sign arm leaves most of any budget above
  1/32 unused.
- Trained arms at beta 0.05: small-dense width 9 (digits10, 3960 bytes, bias 220) and 12 (planted, global,
  3312 bytes, bias 244); small-dense-q8 width 22 (4044 bytes, bias 480) and 25 (3529, bias 504); lora-scratch
  rank 1 (2864 / 2648 bytes, bias 1320 / 1284). Picked recipes for every beta are in the log (section 5).
- Recovery tuning: R = 250 or 1000 steps on the factors and biases, after the base net's 4000 (2000 on global)
  steps. Small-dense: 2000-8000 steps (picked), + R for the rival.

## 6. Divergences and failures

- Recovery tuning: 0/648 tuning runs and 0/240 final runs ended with non-finite parameters.
- small-dense / small-dense-q8: 5 of 216 tuning runs ended non-finite, all at lr 0.1 on digits10 (15 rows,
  one per evaluated step count). 0/240 final runs.
- lora-scratch: 14 of 108 tuning runs ended non-finite, all at lr 0.1 (28 rows). 0/90 final runs.
- The finite flag is measured at the end of the longest run in a grid, so all step counts of such a run carry
  it. None of these (task, arm, lr) settings was picked.
- Training collapses without non-finite values, in final runs: small-dense+1000 digits10 seed 1 (0.797);
  small-dense-q8 global beta 0.05 seed 8 (0.534). Both are counted in the tables.
- No row has an error field except the 3 lora-scratch rows at beta 1/32, recorded as infeasible.
- Numerical fragility (found by the reviewer): `kfac-W` recovery tuning on digits10 is chaotic. Starting factors
  that differ by about 3e-15 move val at R = 1000 by up to 6 points at lr 0.01 (`verify/E7b_r1/check_kfacw_out.txt`).
  This explains the only 6 of 2652 rows that differ in the reviewer's rerun. No picked cell or verdict is
  affected: every picked `kfac-W` cell reproduces exactly.

## 7. Deviations from the SPEC, with reasons

- **D1. Balanced factor pairs.** The SPEC's stored vectors u_k = B^-1 p_k sqrt(sigma_k) and
  v_k = sqrt(sigma_k) q_k^T A^-1 are rescaled to equal norms (u_k c_k, v_k / c_k). The product u_k v_k^T is
  unchanged. Symmetric per-vector quantisation gives the same product up to float rounding (unit tests:
  max difference below 1e-15). Reason: with the literal split the two vectors have very different norms, because S_g
  is about 1e-9 at the end of training (on digits10 seed 100 at beta 0.05 the largest |u| is 931 and |v| about
  0.011, as measured by the reviewer). Recovery tuning by SGD then went non-finite at the two lrs tried in the
  smoke run (0.003 and 0.01; not recorded). The reviewer confirmed this with the literal split: post-hoc val is
  identical (weight differences 2e-16 or less), and +ft goes non-finite at all three lrs (0.001, 0.003, 0.01). On the smoke net (digits10, seed 100) the 13 post-hoc val
  accuracies at beta 0.05 were identical before and after the change.
- **D2. Rank floor.** "Every layer keeps at least rank 1 if the budget allows": when rank 1 in every layer does
  not fit, every layer starts at rank 0 and all components compete (greedy and loss-greedy). This happens for
  the fp32 arms at beta 1/32 and for the residual of `seed+sign+kfac-dW`. For `kfac-W` it means a zero layer
  and a constant output. Loss-greedy from rank 0 breaks ties (equal losses) by layer order.
- **D3. Loss-greedy** takes the largest loss decrease per byte even when it is negative (the SPEC stops only
  when nothing fits).
- **D4. int4 bytes** are ceil(m / 2) + ceil(n / 2) + 8 per component (each vector packed on its own). This is
  0.5 byte above the SPEC's (m + n) / 2 + 8 for the 1 x 64 output layer only.
- **D5. Budget** floored to whole bytes (planted and global beta 0.05: 3545, not 3545.6).
- **D6. +ft pick.** The arm and the lr are picked jointly on val after tuning (tuning seeds), separately for
  R = 250 and R = 1000. The SPEC's wording could also mean picking the arm by post-hoc val first; that rule
  agrees in 18 of 24 cells (section 4.6), including all three primary cells.
- **D7. Recovery tuning** runs in float64 (so that the step-0 weights equal the post-hoc weights exactly), with
  SGD momentum 0.9, batch 64, stream `Batches(n, 64, 2000 + s)`. int8 / int4 arms are tuned in full precision
  and re-quantised before each evaluation. Layers at rank 0 keep their base (W_0, or 0 for `kfac-W`).
- **D8. Grids** are run once per (lr, seed) and evaluated at each step count of the grid (constant lr, same
  batch stream; checked equal to a separate run). The HB6 rival is the same small-dense run continued to
  (picked steps + R).
- **D9. small-dense-q8** recipes are picked on the val accuracy of the quantised net.
- **D10. lora-scratch** uses one rank r in every layer (capped at min(m, n)); a layer where r (m + n) >= m n is
  stored and trained in full (only the 1 x 64 output layer of planted and global). At beta 1/32 rank 1 in every
  layer does not fit (2864 / 2648 bytes > 2640 / 2216), so it was not run.
- **D11. Sparse arms**: the global threshold is found by bisection on the number of kept entries in the global
  score order (the same thing as a threshold). `obs` uses the undamped diagonals of S_g and S_h.

## 8. What I could not do, and what was cut

- Nothing pre-registered was cut. No figure was made.
- Compute was not matched between post-hoc and trained arms (section 5); the SPEC defines the rivals by steps.
- The bias-inclusive check and the extra HB6 rivals were added after seeing the results; they are exploratory.
- lora-scratch's and small-dense's picked steps sat at the grid maximum in 5 of 9 and 5 of 12 cells, so both
  may be under-tuned (as in E6f). For small-dense on planted this is confirmed: it keeps improving up to 32000
  steps (section 10). The +ft lr was at a grid edge (0.001 or 0.01) in 15 of 24 picks, so the +ft
  arms may be under-tuned too. For the three primary +ft cells, the exploratory check in section 4.6 found that
  lrs beyond the edge do not raise val on planted and global, and raise it by 0.2 points on digits10. The
  other 12 edge picks were not checked.
- The explanations marked "hypothesis" (int4 floor, loss-greedy non-additivity) were not tested. The
  re-quantisation explanation was tested on tuning seeds after the review (section 4.6).

## 9. Repair after review round 1

Review: `verify/E7b_r1/REVIEW.md`. It found 1 blocking issue and 10 non-blocking ones. The reviewer reproduced all
18 primary verdicts and every table number (1345 checks, 0 mismatches). In a separate reimplementation, 2646 of
2652 rerun rows matched.

**What was done.**
- No code bug was found. So no recorded run had to be rerun, and no JSONL was moved to `results/superseded/`.
  The four original JSONL files are unchanged (`e7b_posthoc_tune` 1116 rows, `e7b_posthoc_final` 1884,
  `e7b_small` 1369, `e7b_lora` 390).
- `code/e7b_analyze.py` version 2 adds section 8 to the log: the HB6 decomposition, the numbers behind the
  wording fixes, and the new checks. Sections 1-7 of its output equal version 1's output line for line.
  Version 1 is kept at `code/superseded_e7b_r0/e7b_analyze.py`, and its log at
  `logs/superseded/e7b_analyze_r0.log`. Rerun unchanged, version 1 prints that log again line for line.
- New exploratory script `code/e7b_r1_checks.py` (code 36f0e4edb2975f0c, exit 0, 20 s) writes
  `results/e7b_r1_checks.jsonl` (39 rows, 0 errors). It uses tuning seeds 100-102 only and reads no test accuracy.
  Every retrained row that has a recorded counterpart reproduces it exactly (6/6 and 9/9).

**Issues and what changed.**

| # | issue (reviewer) | confirmed? | change |
|---|---|---|---|
| B1 | On digits10, HB6 is won by the untuned int4 arm; tuning adds +0.0. The builder's summary (key finding 6) said tuning made the win | yes: log 8.1 gives the reviewer's numbers exactly | Section 3: one paragraph and a decomposition table. Section 4.6: which part wins in every other +ft cell and in the bias-inclusive check (there the digits10 win needs tuning). Corrected summary below |
| 1 | "7-level" int4 | yes: codes -7..7; all 15 occur in 9/9 tuning nets (`e7b_r1_checks`) | "15-level" in 4.1; the 4.6 sentence was rewritten |
| 2 | "1989/1989 rows fit" | yes: 1950/1989 fit; 39 are the declared sign overshoot | Section 2 reworded |
| 3 | fp32 range "0.42 to 0.68" is `seed+kfac-dW` only | yes: arms 1-7 span 0.181-0.775 | Section 3, last bullet |
| 4 | small-dense steps at the grid maximum 5/12, including the three HB6 rival cells | yes (log 8.2) | Sections 4.5 and 8 |
| 5 | bias share "about 26-31%" (summary) | yes: 26.0% (digits10), 29.3% (planted, global) | Section 3 caveat (2); corrected summary below |
| 6 | re-quantisation hypothesis, tested by the reviewer | yes: reproduced with my own script (same val numbers), plus code counts | Section 4.6: now a tested exploratory finding, not a hypothesis |
| 7 | D1 wording "about 1e2 / 1e-3" | yes (reviewer's measurement: 931 and 0.011) | Section 7, D1 |
| 8 | `kfac-W` tuning numerically fragile on digits10 | taken from the reviewer's check; not rerun by me | Section 6 |
| 9 | missing shell exit line harmless | taken from the reviewer's check | Section 1 |
| 10 | summary omits loss-greedy WORKS at digits10 beta 0.1; the planted/global lr picks sit at the lower edge | yes; the lr edge was checked (section 4.6): val falls below 0.001 | Corrected summary below; sections 4.6 and 8 |

**Corrected summary statements** (the builder's summary was returned to the orchestrator and is not in this file):
- Old key finding 6: "Recovery tuning lets the best post-hoc arm beat small-dense+1000 on digits10 (+4.0 ...)".
  Corrected: on digits10 the untuned int4 post-hoc arm already beats small-dense+1000 (+4.0 [+1.8, +7.2] 9/10)
  and small-dense at its picked steps (+2.6 [+1.7, +3.4] 9/10). Recovery tuning adds +0.0 [+0.0, +0.1]. On planted,
  tuning moves the picked int8 arm from -1.9 [-2.8, -0.9] to +0.3 [-0.6, +1.5] (UNCLEAR). On global it moves it
  from -2.9 [-3.2, -2.6] to -1.0 [-1.3, -0.8] (FAILS). Caveat: in the exploratory bias-inclusive check
  (int4 arm at beta 1/32 against small-dense at 0.05, about equal total bytes) the digits10 win does need
  tuning. Untuned it is -1.0 [-2.2, -0.1] (FAILS); after tuning it is +1.2 [+0.5, +2.1] (WORKS).
- Old key finding 5 omitted that loss-greedy WORKS on digits10 at beta 0.1 (+4.3 [+0.8, +8.0] 7/10). It FAILS
  on planted and global at 0.1 (-11.7, -6.0).
- The uncounted bias difference is 26-29% of the budget (not 26-31%).

**Verdicts before and after the repair** (primary, beta 0.05, test, final seeds 0-9). None changed:

| hyp | digits10 before -> after | planted before -> after | global before -> after |
|---|---|---|---|
| HB1 | WORKS -> WORKS | WORKS -> WORKS | UNCLEAR -> UNCLEAR |
| HB2 | WORKS -> WORKS | WORKS -> WORKS | WORKS -> WORKS |
| HB3 | WORKS -> WORKS | WORKS -> WORKS | WORKS -> WORKS |
| HB4 | UNCLEAR -> UNCLEAR | UNCLEAR -> UNCLEAR | UNCLEAR -> UNCLEAR |
| HB5 | WORKS -> WORKS | WORKS -> WORKS | WORKS -> WORKS |
| HB6 | WORKS -> WORKS | UNCLEAR -> UNCLEAR | FAILS -> FAILS |

The secondary and exploratory marks in sections 4.1-4.7 are unchanged too. What changed is the explanation of
HB6 on digits10: the win comes from the post-hoc int4 arm itself, not from recovery tuning.

## 10. Review round 2 (`verify/E7b_r2/REVIEW.md`), applied by the orchestrator

The second reviewer again reproduced every number (7043 checks, 0 mismatches) and the builder's records bit for
bit (684/684 rows). It found one blocking issue, about wording only. The reviewer's scripts and records are in
`verify/E7b_r2/`. These checks are exploratory: they were added after the results were seen, and no
pre-registered verdict changes.

- **B2 (fixed).** On planted, the HB6 "tie" holds only against the SPEC's rival, whose steps grid stops at
  8000. Planted small-dense keeps improving past the grid: val (tuning seeds) at lr 0.01 is 0.898 / 0.908 / 0.914
  at 8000 / 16000 / 32000 steps. With its steps picked on val from the longer grid (lr 0.01, 32000 steps), the
  rival's mean test is 0.922 (0.923 at +1000 steps). The +ft arm minus this rival is -1.6 [-2.5, -0.8] 2/10
  (FAILS). The orchestrator recomputed this from `verify/E7b_r2/extra_rival.jsonl` and the builder's `ft_final`
  rows: -1.64 [-2.50, -0.76] 2/10. Longer recovery tuning does not help +ft on planted: val is 0.908 / 0.906 /
  0.895 at R 1000 / 4000 / 16000. On global the longer grid picks 16000 steps and HB6 stays FAILS (-0.9). On
  digits10 the pick does not move (+4.0 WORKS). The longer rival is still cheaper to train than the base net:
  about 27M multiply-adds per example, against 71M.
- Sections 3, 4.5, 4.6 and 8 were reworded to match. Section 3 also gained the digits10 tie against small-dense-q8
  (+0.3 [-0.6, +1.2] 6/10, UNCLEAR; this number was already in the section 4.6 table), and HB5's rank ratio was
  changed to "about 3.7 x" (observed 3.70 / 3.66 / 3.85).
- The docstring of `code/e7b_lib.py` still gives the old factor norms. It was left unchanged so that the code
  identity of the recorded runs stays valid.

Pre-registered verdicts after round 2 (unchanged): HB1 WORKS / WORKS / UNCLEAR; HB2, HB3 and HB5 WORKS on all three
tasks; HB4 UNCLEAR on all three tasks; HB6 WORKS (digits10) / UNCLEAR (planted) / FAILS (global).
**What HB6 means after both reviews:** at 5% of the bytes, the int4 seed-plus-update net beats a small net
trained from scratch only on digits10, and it needs no tuning to do so. On planted and global, a small net that
is trained long enough is at least as good.
