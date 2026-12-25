# Review of RESULT_E8b.md, round 1

Reviewer: independent agent. Date 2026-12-24. CPU, 1 thread, `nice -n 15`, `~/.venvs/orin`. No internet.
I wrote only inside `verify/E8b_r1/`. I edited no builder file.

## 1. Bottom line

- Every number in the RESULT tables is right. I regenerated all 53 table rows from the JSONL with my own script.
  All 53 match cell by cell (578 numbers).
- My from-scratch rerun reproduces the builder's records bit for bit: 39 base nets and all 2340 arm rows.
- The implementation follows the SPEC. The DP is exact. The refit is the least-squares fit. Bytes never exceed the
  budget. Picks use tuning-seed val only.
- Every verdict word follows the pre-registered marks.
- **No blocking issue found.**
- Non-blocking: one wrong prose number (section 5), one fragile primary mark that is already disclosed (HE6
  digits10), and one untested hypothesis (section 4.7) that my extra check contradicts on planted and global.
  Wording fixes are in section 5.

## 2. What I reproduced

### 2.1 Recompute from the records (`recompute.py`, output `recompute_out.txt`)

- Row counts: e8b_tune 837, e8b_final 2808, tables 9 + 30, diag 33. 0 error rows. One code identity per file.
- I recomputed both code identities from the files on disk: 5b7e8aaa383e5e27 (runs) and 82c82d3d5bc774fa (diag).
  Both match the records.
- Unit-test log: 91 PASS, 0 FAIL.
- Tables regenerated in the RESULT's own format: HE6 (3 rows), HE7 (6), HE8 (6), 4.1 (6 small-dense-q8 rows),
  4.2 (6), 4.3 (14), 4.4 (6), 4.5 (3), 4.6 (3). All 53 equal cell by cell. The 2 longer-rival rows of 4.1 match by
  hand (0.922, -3.7 [-5.0, -2.4] 0/10; 0.922, -2.8 [-3.2, -2.4] 0/10).
- Prose numbers checked by hand: about 180 (sections 1, 2, 3, 4.x, 5, 6). One mismatch (section 3 below).
- Picks: I re-made all 18 x 3 picks from the tune rows with my own code. They equal the recorded picks (0 of 54
  differ). The count-tie audit also matches: only the digits10, weights, beta 0.05 cell is count-tied.
- Part B: for all 2340 arm rows I re-derived the allocation from the recorded error tables, with my own byte
  function, my own greedy and my own exact DP (written as an exact-cost knapsack, a different layout from the
  builder's). Ranks, bits, bytes and predicted E are identical in 2340/2340 rows (gap 0).

### 2.2 Rerun from scratch (`rerun.py`, `compare.py`, output `compare_out.txt`)

- I reimplemented the arms from the SPEC text. I import only the frozen test bed (`common.py`) and
  `e6c_kfac.train_record` / `picked_recipes` for the base nets. My K-FAC square roots, whitened SVD, balanced
  factors, b-bit quantiser, refit, error tables, byte function, greedy, DP and evaluation are my own code.
- Scope: all 9 tuning nets (val only) and all 30 final nets (val and test). That is every primary arm on every task
  and seed, far more than the 2-seed minimum.
- Dense nets: val 39/39 equal, test 30/30 equal. My square roots equal `sqrt_pair` in 39/39 nets.
- Error tables: spectra identical 39/39. Table entries bit-identical 93808/93808.
- Arm rows: 2340/2340 equal in every field (ranks, bits, bytes, budget, predicted E, val, test).
- Primary differences from my own rows: identical to the RESULT (HE6, HE7, HE8 at both betas).
- My picks from my own tuning rows: equal to the recorded picks (0 of 54 differ).

## 3. Mismatches

- Section 5, "Rival small-dense ... 2000-8000 training steps (E7b's picks)". The small-dense picks at the HE8
  betas use 8000, 8000 (digits10), 4000, 8000 (planted) and 4000, 8000 (global) steps. The range is 4000-8000.
  The 2000 belongs to small-dense-q8. No conclusion depends on it.
- No other mismatch beyond rounding.

## 4. Implementation against the SPEC

- **Bytes at 2 and 3 bits.** ceil(m b / 8) + ceil(n b / 8) + 8, as the SPEC says. My function gives 40/56/72/136
  bytes for a 64 x 64 component, 27/36/45/82 for 10 x 64, 25/33/41/73 for 1 x 64. At 4 and 8 bits this equals
  E7b's int4 and int8 costs.
- **Budget.** floor(beta x 4 x sum m n): 2640/4224/8448 (digits10), 2216/3545/7091 (planted, global). Seed 8 bytes
  counted. Biases counted in 'all' mode (1320, 1284). My byte recount: 0 rows differ from the record, 0 of 2340
  rows over budget.
- **Quantiser.** qmax = 2^(b-1) - 1 (1, 3, 7, 127). My own quantiser reproduces every table entry bit for bit. At
  4 and 8 bits the factors equal `e7b_lib.quantise_factors` in 234/234 rows.
- **E7b reproduction (check 2).** q4 and q8 equal E7b's `seed+kfac-dW-q4/-q8` rows in ranks, bytes, val and test:
  30/30 at each of the 3 betas (final), 9/9 (tune). The SPEC asks only for beta 0.05.
- **Dense nets (check 1).** 30/30 equal to E7b and to E6c; 9/9 tuning val equal to E7b.
- **DP exactness.** Brute force on real error tables (not random toy tables): 9 nets (tuning seed 100, final seeds
  0 and 1, all tasks), options restricted to r <= 2 per layer (all 4 precisions, 531441 combinations), plain and
  refit, about 46 budgets each: `e8b_lib.dp_alloc` equals the brute-force optimum in 816/816 cases, and so does my
  DP. The DP uses the post-quantisation tables (Part B and the rerun both confirm this bit for bit).
- **Check 4.** 1170/1170 cells DP <= greedy without quantisation; 241 strictly lower; largest 40.8%. Confirmed.
- **Refit.** Checked against a direct least-squares solve that keeps A (vec form with a Kronecker product), my own
  code, every net:
  - layer 1, r 8, b 3: V within 4.5e-8 relative, objective within 1.1e-14, refit <= lstsq in 39/39;
  - layer 0, r 4, b 2: V within 8.7e-8, objective within 5.0e-15, 39/39.
  - Output layer, r 1: equal on digits10 (13/13). On planted and global (1 x 64) the refit error is 1.0e-16 x E0,
    the ridge's footprint, against about 1e-32 for lstsq. This is the builder's flagged case.
- **Refit monotonicity flags.** My own count: 104 of 45968 cells, the same per net as the builder (39/39). All 104
  are the 1 x 64 output layer at r = 1; the original error there is at most 2.1e-29 x E0. The builder's
  explanation (the SPEC's ridge) is right. No arm is affected.
- **Picks on tuning-seed val only.** Tune arm rows carry no test value (0/540). The 18 pick rows are the first rows
  of e8b_final (15:46:21), before the first final arm row (15:46:25). One run of each part (one code line per log).
  The smoke run used tuning seed 100 and read no test. No superseded E8b files exist.
- **HE7 ranks.** q(b)-refit uses exactly the ranks of q(b) in every row (0 differ).
- **Rival rows.** Each (task, beta, arm) group in `e7b_small.jsonl` kind 'final' has 10 rows of one config, equal to
  E7b's pick row (24 groups). The analysis uses exactly these rows. The extended rivals are one config per task.
- **Marks.** I recomputed every primary mark with float accuracies and with integer correct counts
  (k = acc x n_test). Same marks everywhere. Closest primary margins: HE7 global q3 mean +0.546 (WORKS needs
  >= 0.5); HE7 digits10 q3 CI lower +0.028. HURTS is printed as "FAILS, HURTS"; the prediction is judged on the
  base word (D1). That is consistent with the SPEC.

## 5. Non-blocking issues and suggested wording

1. **HE6 digits10 depends on an exact val tie (disclosed).** On the tuning seeds q3-refit, q4-refit and qmix-refit
   all have 1028 of 1077 val answers right (per seed 339/345/344, 338/342/348, 339/342/347). Their float means
   differ by 2e-8 (0.95450324 vs 0.95450326). The float rule picked q4-refit, so HE6 digits10 is FAILS
   (+0.0 [-0.2, +0.2]). The stated tie rule ("earlier arm wins") picks q3-refit, so HE6 digits10 is UNCLEAR
   (+0.3 [+0.0, +0.7]) and **the prediction is met on digits10**. The RESULT reports both, but the bold line
   still reads "HE6: FAILS on all three tasks". Suggested: "HE6: FAILS on planted and global. On digits10 it is
   FAILS with the recorded pick and UNCLEAR (prediction met) with the stated tie rule; val cannot separate the two
   arms. The prediction 'UNCLEAR on all three' is not met under either reading, and no task is WORKS." Keeping the
   recorded pick is the right primary choice, since the audit came after test was read.
2. **HE6 had little headroom at beta 0.05.** The best-fixed-refit arm is already near or above the uncompressed
   5 x 64 net: -0.6 (digits10), +0.3 (planted), +0.7 (global) points. So "per-layer precision adds less than half a
   point" is measured where little gain is possible. Worth one sentence in section 3. Where there is headroom
   (beta 1/32), qmix-refit WORKS on planted (+2.2) and HURTS on digits10 (-1.3).
3. **The untested hypothesis in section 4.7 does not fit planted and global.** My extra check (`extra.py` H,
   `extra2.py`; training data only, no val or test read) measured the actual training-loss increase of the arms:
   - planted and global: the K-FAC predicted E tracks the training loss (Spearman over the 10 arms, median +0.93
     and +0.94). qmix-refit has a lower training loss than the best-fixed-refit pick in 9/10 or 10/10 nets at both
     betas. Yet at beta 0.05 its test accuracy is not higher (-0.1 planted, -0.3 global), and on global at 1/32 it
     is lower (-0.7). Only on planted at 1/32 does the lower training loss come with a test gain (+2.2). So where
     HE6 fails on these tasks, the gap is between training loss and test accuracy, not in the quadratic model.
   - digits10: the K-FAC model itself fails. The base nets fit the training set (mean training loss 1.9e-5).
     E0 is 1.3e-6, while W_0 alone raises the training loss by +3.0. q8 has a lower predicted E than q3 in 10/10
     nets, but a higher training loss in 10/10 (+0.195 against +0.009). At 1/32, qmix-refit has a lower predicted
     E than q3-refit in 10/10 nets but a higher training loss in 10/10, which matches its -1.3 there.
   Suggested: "On digits10 the K-FAC model misorders the arms even in training loss (the nets fit the training
   set, so the recorded gradient moments are nearly zero). On planted and global it orders them well, and
   qmix-refit does lower the training loss; there the lack of a test gain is not explained by the quadratic
   model." This is exploratory and changes no verdict.
4. **digits10 beta 0.1 "WORKS" for per-layer precision.** It is a win over a weak val pick: best-fixed-refit is
   q3-refit, 0.7 points below q4-refit on test. qmix-refit - q4-refit is -0.03 [-0.31, +0.25] there. The builder's
   summary line "per-layer precision WORKS ... at digits10 0.1" should say this.
5. **Section 5 step range** (see section 3): "2000-8000" should be "4000-8000".
6. **Section 2, "DP vs brute force ... with real quantised tables".** The unit-test tables come from random tiny
   layers (3 x 4, 2 x 3), not from the trained nets. Suggest "quantised tables of random tiny layers". My check on
   the nets' own tables is in section 4.
7. **Section 4.7, "quantising it is exact".** u is bit-exact after quantisation in 23 of the 24 diagnostic cells. In
   one (planted seed 102, b = 3) it moves by rounding; the error is still 6.4e-30 x E0. "Exact up to rounding" is
   the accurate wording.
8. **Check 4 in the builder's summary**: "mainly by dropping greedy's rank-1 floor". That holds for the large
   gains (56 of the 60 cells with more than 5% gain leave a layer at rank 0). It does not hold for the count: only
   88 of the 241 strictly better cells do. Suggest "the large gains come from leaving layers at rank 0".
9. **HE8 digits10 wording in the summary**: "beats a small dense net trained at the same bytes" holds for weight
   bytes only. At 1/32 the uncounted 5 x 64 biases (1320 bytes) are half the budget; with biases counted the
   result is -8.8 (the RESULT reports this in 4.2). Suggest "at the same weight bytes (biases not counted)".
10. **Metadata bytes are not counted** (ranks r_l; and b_l for qmix). This follows E7b's accounting, which the SPEC
    adopts, so it is not a deviation. For scale: with 1 byte per layer for r_l, 374 of 2340 rows would exceed
    their budget (50 in the primary beta 0.05 weights cells, including q4 and q8 that equal E7b's rows); 2 more
    bytes for b_l would push 16 primary qmix rows over. The effect is at most one component. One sentence would
    do.
11. **Section 4.4 near-threshold display.** Global q3-refit - q3 prints "+0.5 [+0.1, +1.0]" at 1/32 (WORKS, mean
    +0.5115), 0.05 (WORKS, +0.546) and 0.1 (UNCLEAR, +0.490). Two decimals there would avoid confusion.
12. **Code note.** `e8b_run.py` prints "EXIT 0" and returns 0 even when error rows exist. The real check is the
    error-row count, which is 0 in every file, so nothing is affected.

## 6. What I could not check

- The builder's wall-clock claim of at most 2 processes at a time (no record of it).
- Nothing else was cut.

## 7. My files (all in `verify/E8b_r1/`)

- `recompute.py` -> `recompute_out.txt`: every RESULT number from the records; Part B re-derivation.
- `rerun.py` -> `rerun_tune.jsonl`, `rerun_final.jsonl` (my from-scratch rerun), `rerun_smoke.jsonl` (one smoke net,
  tuning seed 100, not used).
- `compare.py` -> `compare_out.txt`: my rerun against the builder's records.
- `extra.py` -> `extra_out.txt`, `extra_kfac_loss.jsonl`: exact marks, DP brute force on real tables, the tie,
  check-4 breakdown, diagnostic ranges, metadata bytes, K-FAC E against training loss at beta 0.05.
- `extra2.py` -> `extra2_out.txt`, `extra2_loss.jsonl`: qmix-refit against the best-fixed-refit pick in predicted E
  and in training loss, beta 1/32 and 0.05.
- `logs/`: run logs with exit lines. `logs/extra_attempt1_indexerror.log` is my first `extra.py` run, which
  crashed on a bug in my own script (the 1 x 64 output layer has rank cap 1). I fixed it and reran. Its partial
  output (section A) matches the final run.
