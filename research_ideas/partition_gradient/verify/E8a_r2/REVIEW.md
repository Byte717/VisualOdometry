# Review of RESULT_E8a.md, round 2 (after the repair of round 1)

2026-12-24. Independent reviewer. CPU only, 1 thread, `nice -n 15`, `~/.venvs/orin/bin/python` (torch 2.14.1).
I wrote only inside `verify/E8a_r2/`. I edited nothing of the builder's.

## Bottom line
- Every pre-registered verdict is confirmed again. HE1 is supported on all three tasks. HE2 and HE3 are not
  supported. HE4: digits10 WORKS, planted FAILS, global FAILS. HE5: digits10 UNCLEAR, planted UNCLEAR, global WORKS.
- Every table number matches my recomputation (20 tables). Two numbers in the text are double-rounded (nits).
- My own reimplementation reruns 157 nets bit for bit, including all repair runs I sampled.
- Round 1's B2 is fixed correctly. Round 1's B1 is fixed for the sentences it named.
- **Two blocking issues remain, both in text that the repair added or kept unscoped.** No verdict changes.
  - B1: the claim that the global AdamW cells become FAILS at lr 1e-2 is false at rho 0.05.
  - B2: the closing paragraph still states some rho-0.1 results without saying so, and the records contradict
    them at other budgets.

  Both are wording fixes. A suggested text is given for each.

## What I reproduced (counts)
- **Records.** All 9 E8a files have the stated row counts: 7, 102, 63, 3978, 1989, 2652, 459, 1819 and 270.
  - Nets: 534 in the original runs, 107 in the edge-lr run, 270 in the projection run. Compression rows: 8544 and
    1712. Errors: 0.
  - All 2907 tuning-seed rows have no test field.
  - Code identities: b4b6731d1ee23902 for the original runs and e4d3e4a5bd824b92 for the repair runs. Both equal the
    current files. The analysis identities b6fa401744fab1ee and 9b1a75958caed10e also match.
  - The original records, `e8a_run.py`, `e8a_analyze.py` and the figure are older than the repair. No E8a file is in
    `results/superseded/`.
- **Tables** (`recompute.py`; my own loader, marks and tables; only `common.paired_ci` is imported).
  - The script parses each table in RESULT and compares every printed number with my value, within its printed
    rounding. Mark words must match exactly.
  - Coverage: 20 tables (sections 2-4 and the repair tables R1, R6, R7), the HE4 rows, and 66 number-bearing phrases
    of the text.
  - Result: **1812 numbers and marks; 3 mismatches** (below).
  - Budgets, stored values, bytes, seed bytes and leftovers, recomputed from the layer shapes: 0 discrepancies in
    10256 rows.
- **Rerun from scratch** (`rerun.py`, my own code). It writes the SGD update out by hand (no torch.optim.SGD) and
  records the K-FAC moments without hooks. The damped roots, both greedy rules, the int8 factors, the four arms,
  c_l, erank90, the plain and placebo projections, a_T and the bisection are also my own code. AdamW is
  torch.optim.AdamW, as the SPEC says.

  | part | nets (final / tuning) | compression rows | fields equal |
  |---|---|---|---|
  | SGD: 3 tasks x 9 decays x 2 final seeds + 1 tuning seed per cell; projection columns for the 54 final nets | 81 (54 / 27) | 1296 | 10665/10665 |
  | AdamW grid: 3 tasks x 4 a_T x 2 final seeds; lr tuning: 3 tasks x 3 lr x 1 tuning seed | 33 (24 / 9) | 528 | 4149/4149 |
  | Edge lr (repair R6): every cell, 2 final seeds; all 10 final seeds of global aT0.7, aT0.3 and digits10 aT0.03; 3 tuning nets | 43 (40 / 3) | 688 | 5415/5415 |

  - Every compared field is equal bit for bit: dense val and test, c_l, the per-layer statistics, ranks, val, test,
    budgets and bytes.
  - It covers every arm at every rho and in int8, plus 54 projection rows of `e8a_r1_proj.jsonl`.
  - My AdamW lr picks from the tuning records equal the builder's.
  - The sample includes 4 collapsed nets: planted wd0.03 seed 6, global wd0.01 seed 8, and global wd0.03 seeds 4
    and 9. All runs ended with exit 0 and 0 errors.
- **a_T and the grids** (`at_check.py`).
  - a_T comes from the 2 x 2 linear map in 50-digit arithmetic. Every recorded a_T agrees: SGD to 1.7e-14; AdamW
    to 6.7e-17 (fl32 factor) and 1.9e-13 (SPEC formula). This covers the edge-lr grid too.
  - My bisection gives the same 15 SGD lambdas. The closed form gives the same 105 AdamW lambdas, edge lr included.
  - The SPEC's worked examples are reproduced: 0.301, 4.4e-6, 6.0e-18 and 0.134.
- **Pure decay, redone** on a seed-3 MLP (the builder used seed 0), with torch.optim.SGD and torch.optim.AdamW as the
  SPEC words them.
  - SGD at 4 decays: float64 error at most 9.6e-15; float32 at most 6.1e-6.
  - AdamW at 4 (lr, lambda) pairs:
    - float64 with the SPEC formula: at most 1.9e-13;
    - float32 with the fl32 factor: at most 1.6e-6;
    - float32 with the SPEC formula: 3.6e-5 to 3.8e-5, so check 1 as worded fails, as the RESULT now says.
  - Biases stay exactly 0.
  - A hand-written SGD in the SPEC's form (m_{-1} = 0) equals torch's SGD to 1.4e-16. So torch's momentum buffer
    starts as d_0, as the recurrence assumes.
- **Repair cross-checks.**
  - All 270 projection nets equal the E8a records in test, val and c_l. I checked this with my own join.
  - The projection medians equal round 1's probe values in 27/27 cells. The placebo medians differ by at most 4.9e-8.
  - The edge-lr run has 0 diverged nets, 0 collapsed nets and 0 rows over budget. The projection run holds the same
    16 collapsed nets.
  - `logs/e8a_analyze_r1rerun.log` equals `logs/e8a_analyze.log` except for the figure line.

## Mismatches
1. The closing paragraph says the global AdamW cells at lr 1e-2 are FAILS, not HURTS. Two of them are HURTS (B1).
2. Section 3, HE2 text: "0.99 at aT0.5". The median c_l is 0.98488, which is 0.98. The 0.99 comes from rounding the
   table's 0.985 a second time. Nit.
3. Section 3, HE3 text: "0.11 to 1.77". The maximum is 1.76482, which is 1.76 (double rounding of 1.765). Nit.

No table cell, mark or verdict differs.

## Round-1 blocking issues: were they fixed?
- **Round-1 B2 (range in 4.4): fixed correctly.** The range over the 24 kept cells is 0.0473 (planted wd0.01, R) to
  0.0931 (digits10 aT0.9, W). The excluded collapsed-net cells span 0.044 to 0.183, as the new text says.
- **Round-1 B1 (closing paragraph): fixed for the three sentences it named.**
  - "Never HURTS" is now limited to SGD at rho 0.1. The worst cell is -0.44.
  - The R1 table of HURTS cells in 8 settings is right in every number. That includes the 3 AdamW cells that were
    not reported before.
  - "Recover the share exactly" now reads "know a_T exactly".
  - The gains are listed by a_T.

  But the rewritten paragraph adds a new unscoped claim (B1 below) and keeps others (B2 below).

## BLOCKING issues

**B1. "At AdamW lr 1e-2 the global AdamW cells are FAILS, not HURTS" is false at rho 0.05.** (Wording fix; no
verdict changes.)
- R6 prints the edge-lr results only at rho 0.1 and in int8. At rho 0.05 the records show the following
  (final seeds; all 10 nets of each cell rerun bit for bit by me):

  | edge lr 1e-2, rho 0.05, `seedA` - `kfac-W` | mean [CI] wins/n | mark |
  |---|---|---|
  | global, a_T 0.7 | -2.32 [-2.99, -1.65] | HURTS |
  | global, a_T 0.3 | -1.15 [-1.57, -0.82] | HURTS |
  | global, a_T 1 | -1.85 [-4.43, +2.26] | UNCLEAR |
  | digits10, a_T 0.03 | -1.33 [-3.69, -0.03] | HURTS |

- The global cells at a_T 0.7 and 0.3 are HURTS at rho 0.05 at the SPEC's lr too (-2.16, -2.74). They do not go
  away at lr 1e-2.
- Four places in the RESULT are affected:
  - closing paragraph: "At AdamW lr 1e-2 (exploratory, R6) the global AdamW cells are FAILS, not HURTS. But there
    the digits10 int8 cell at a_T 0.03 is HURTS (-1.1)." This sentence comes right after a list that includes the
    two rho-0.05 global cells. It also misses the digits10 rho-0.05 HURTS cell.
  - closing paragraph, last sentence: "global is HURTS at the SPEC's lr grid and FAILS at lr 1e-2".
  - repair N2: "Reading: at the better lr the global AdamW HURTS cells disappear".
  - section 8: "At lr 1e-2 ... the global AdamW HURTS cells change". This one is ambiguous.
- Root cause: the same as round-1 B1. The new analysis prints only two of the four settings, and the text
  generalises from them.
- **Suggested text** for the closing paragraph: "At AdamW lr 1e-2 (exploratory, R6), the global cells at rho 0.1
  and in int8 are FAILS, not HURTS. At rho 0.05 two global cells stay HURTS (a_T 0.7: -2.3; a_T 0.3: -1.2). At
  a_T 0.03 two digits10 cells become HURTS (int8 -1.1, rho 0.05 -1.3)."
  - Last sentence: "... at rho 0.1 and in int8, global is HURTS at the SPEC's lr grid and FAILS at lr 1e-2. At
    rho 0.05 it is HURTS at both lrs."
  - Repair N2 and section 8: add "at rho 0.1 and in int8". Also let R6 print rho 0.05 and 0.2, as R1 does.

**B2. The closing paragraph still states rho-0.1 results without saying so, and other budgets contradict them.**
(Wording fix; no verdict changes.) The repair scoped the HURTS sentence, but these two passages carry no setting.
- "`seedA` beats subtracting the full W_0 (WORKS) in every cell with a_T <= 0.1 on every task, except the degenerate
  global wd0.03. On planted it also beats it in every cell from a_T 0.7 down."
  - True at SGD rho 0.1, and in int8.
  - At rho 0.05 on digits10, `seed` beats `seedA` at a_T 0.1: -7.2 [-10.8, -3.6] 1/10, HURTS. At a_T 0.03 the
    difference is -3.4 (FAILS); wd0.01 and wd0.03 are UNCLEAR.
  - At rho 0.2 every a_T <= 0.1 cell on planted and global is FAILS (|mean| < 0.5). On planted the cells from a_T
    0.7 down are not WORKS at rho 0.2 either.
  - These numbers are in the RESULT's own section 4.2 table (for example "aT0.1 ... -7.2 H").
- "On the evidence here, the gain over compressing W is largest where a_T is near 1 and falls to about +1 point at
  a_T 0.03 (digits10). On planted it is at most about 1 point, and on global there is none."
  - True at rho 0.1. At rho 0.05, planted Adv_A is +4.3 [+1.7, +7.0] at a_T 1, +6.7 [+3.7, +9.4] at a_T 0.9 and
    +5.1 [+1.9, +9.3] at a_T 0.7, all WORKS. On digits10 it is +32.1 at a_T 1.
  - The previous paragraph does start with "At rho 0.1"; this one repeats the claim as general.
- **Suggested text:** start the first passage with "At SGD rho 0.1 (HE2)," and add: "At rho 0.05 this fails on
  digits10 (`seed` beats `seedA` by 7.2 points at a_T 0.1, HURTS); at rho 0.2 the two are within 0.5 points on
  planted and global." In the last paragraph write "at rho 0.1, the gain over compressing W ...". Add: "At rho 0.05
  the gains are larger (digits10 +32.1 at a_T 1, planted up to +6.7), while global is HURTS at a_T >= 0.5."

## Implementation against the SPEC (read in the code and confirmed by the bit-exact rerun)
- **a_T.** The SGD recurrence matches torch.optim.SGD (coupled decay, momentum buffer starts at d_0, no dampening,
  no Nesterov). AdamW applies fl32(1 - eta lambda) per step; the arms use that factor (deviation 1, effect 1e-4
  relative). a_T uses each net's own lr and steps: the recipe for SGD, the picked lr (or 1e-2 at the edge) for AdamW.
- **Arms.** `seedA` truncates W - a_T W_0 in the K-FAC metric and adds a_T W_0 back. `seedC` uses c_l rounded to
  fp32. c_l uses the same damped A and B as the truncation. `kfac-W` and `seed` are E7a's own code path. Check 2
  reproduces E7a's rows exactly: 120/120 in every item. Check 3: 312/312.
- **Budgets.** Values protocol: E7a's rank-fraction budget and the E6d greedy rule. Int8: E7b's accounting and greedy
  rule. Seed bytes are 8; `seedC` pays 32.
- **Grids.** The bisected and rounded decays and their exact a_T are recorded. HE1(b) uses the cells with a_T >= 0.3:
  wd0, aT0.9, aT0.7, aT0.5 and wd0.001 (a_T 0.30098). The literal and the nominal rule give the same cells.
- **Marks.** HURTS = mean <= -0.5 and CI upper < 0. No HE1 or HE2 mark changes over 20 bootstrap seeds. The HE4 marks
  are fixed. HE5 planted is UNCLEAR 18 times and FAILS twice, as reported.
- **Selection.** HE4 picks on tuning-seed val only. Those rows carry no test field, so test could not be used. The
  AdamW lr is the argmax of mean dense val at lambda 0 over the tuning seeds. The edge lr was accepted on tuning-seed
  val only.
- **erank90.** The smallest k reaching 90% of |M|_F^2, divided by min(m, n), in the plain and the whitened metric.
- **Confounds checked.**
  - Decay also acts on the biases. They start at 0 and stay 0 under pure decay, so a_T is unaffected.
  - No net diverged. The 16 collapsed nets are kept, as the SPEC and E7a do; N1 reports the effect.
  - a_T is not computed with a wrong lr or step count.

  None of these changes a verdict.

## Non-blocking issues and suggested wording
- **NB1.** Fix the two double-rounded numbers: "0.99 at aT0.5" should read 0.98, and "0.11 to 1.77" should read
  0.11 to 1.76.
- **NB2.** Short answer, HE1: "Where a_T < 1e-3 it is identical to `kfac-W`." The test accuracy is identical in
  60/60 nets at rho 0.1, but the ranks differ in 4/60. In int8 `seedA` is HURTS against `kfac-W` there. Suggest:
  "it gives the same test accuracy as `kfac-W` at rho 0.1 (60/60 nets)".
- **NB3.** Repair N3: the per-task plain-metric excess for global (+0.020) leaves out the degenerate wd0.03 cell, and
  the pooled +0.025 includes it. With the cell included, global is +0.015. Say which. No conclusion changes.
- **NB4.** `e8a_r1_analyze.py` R6 should print all four settings at the edge lr, as R1 does at the SPEC lr. Then
  B1 could not recur.

## Files (all in `verify/E8a_r2/`)
- `recompute.py`: every table and the checked text numbers, compared with RESULT. Output `logs/recompute.log`,
  `recompute_out.json`.
- `rerun.py`: my own reimplementation; parts `sgd`, `adam`, `edge` (and `smoke`). Output `rerun_*.jsonl` and
  `logs/rerun_*.log`, all with exit 0.
- `at_check.py`: a_T in 50 digits, the grids, and my pure-decay runs. Output `at_check.jsonl`, `logs/at_check.log`.
