# REVIEW T5, round 1 (independent reviewer)

Reviewed: `RESULT_T5.md`, `code/t5_*.py`, `results/t5_*.jsonl`, against `SPEC_T5.md` (and SPEC_T4 T4c, RESULT_T4cd,
RESULT_T3 4.4 and 10). Everything I ran is in this folder. Python: `~/.venvs/orin/bin/python`, CPU,
`OMP_NUM_THREADS=1 nice -n 15`. I wrote nothing outside `verify/T5_r1/` and changed no builder file.

## Verdict in one paragraph
Every number in the RESULT matches the records (885 checks, 0 mismatches beyond rounding). Every rerun with the
builder's code is bit-equal (6,720 of 6,720 rows). An independent unstacked reimplementation gives the same pass mark
(FAIL in all 6 arms) and seed means within 0.4 points of the builder's P. The built-in claim "the T5 code differs from
T4c only in the loss" holds: the e = 0 and (1, 0, 0, 0, 0) runs reproduce T4c bit for bit, and my own unstacked losses
and gradients equal the builder's to float precision. **HT17 = NO (0 of 6 PASS, all fail on (ii)) is confirmed.** It
does not depend on the recipe: at the T4c recipes with the best extrapolation (Adam 0.003; this includes the picks an
unstacked T4c run makes, `verify/T4cd_r1` B1) the T5 schemes still give P = 27.7-31.4%, against thresholds of 84-89.
I found no blocking issue. The non-blocking items are wording and scope notes.

## 1. What I reproduced (counts)
- **Recompute** (`recompute.py` -> `logs/recompute.log`). My own aggregation of the JSONL; only `common.paired_ci` and
  the frozen modules are shared. Parameter and MAC counts come from freshly built modules. **885 checks, 0 mismatches.**
  Covered: section 1 row counts and code identities; every section 2 check; the whole section 3 table, the T4c
  references and the exact thresholds; every cell of the 4.1 table and its text claims; 4.2 (all three summary columns,
  decay factors, |z_t|, exclusions); 4.3; 4.4; 4.5; 4.6; 4.7; 4.8; 4.9; section 5 costs; section 6 counts; the summary
  ranges; and both figure CSVs (587 + 130 rows equal the JSONL).
- **Code identities.** The current files hash to the stored identities (`fa561e47dd6d46ee` for `t5_run.py` and its
  imports, `bee9a78812c7827f` with `t5_hops.py`, `65be580020e4f698` with `t5_posthoc.py`). So no script changed after
  its runs. `git diff` shows no change to tracked files under `backward_threading/` or `partition_gradient/code/`.
- **Bit-for-bit reruns with the builder's code**, same 10-net stacks (`rerun_repro.py`, `compare_repro.py` ->
  `logs/compare_repro.log`): **6,720 of 6,720 rows equal in every field** (only `t`, `code`, `elapsed_s`, `net_file`
  ignored).
  - All 6 primary arms (multiT and randT x `add`, `lin`, `mlp`), seeds 0-9: 3,360 rows.
  - `check-randT-e0` `lin`, `check-multiT-w0` `mlp`, `scalarK-randT` `lin`, `scalarK-multiT` `mlp`: 2,240 rows.
  - Post-hoc `long20k-multiT` `mlp`, both checkpoints: 1,120 rows.
  - T5 has no tuning stage (SPEC: "no choice is made"). The check and scalarK runs stand in for "tuning-stage rows".
- **Independent unstacked reimplementation** (`indep.py`; my own stream, loss and scoring code; each net alone through
  the frozen `Looped` forward; batch split by K or by K + e; `torch.optim`). All 6 arms, seeds 0-9, 60 runs, all exit 0.
  - Faithfulness (`indep_check.py` -> `logs/indep_check.log`): my init equals `make_loop`'s exactly; my data and e
    streams equal the builder's exactly; on T4c's trained nets my multiT loss and gradient equal the builder's within
    9.5e-07 and 3.6e-07, my randT loss within 1.9e-06.
  - Results (mine vs builder, seed means): P `add` 30.04 / 30.01 (multiT), 29.48 / 29.59 (randT); `lin` 30.32 / 30.66,
    31.23 / 30.84; `mlp` 33.01 / 33.26, 33.17 / 33.35. H +0.00 to +1.06 (builder +0.00 to +0.91). Paired mine - builder
    on P: CIs all include 0. Single seeds move by up to 3.1 points, as expected from rounding.
  - Pass mark on my runs: (i) met and (ii) not met in all 6 arms: **FAIL x 6, HT17 NO**. P - P_T4c is -39.0 to -66.5
    against the stacked T4c finals and -39.0 to -65.8 against the unstacked T4c finals of `verify/T4cd_r1`.
- **Read-only checks on the saved nets** (`extra_checks.py` -> `logs/extra_checks.log`): 96 of 96 (net, K) reload to
  the recorded acc(K, K); 300 of 300 "K bit set to 3" shares equal the `t5_hops` rows; in all 130 nets (100 T5, 30 T4c)
  the layer-1 columns of the K = 4-8 bits are still at init.

## 2. Mismatches
None beyond rounding. Three ranges cover more arms than the text around them suggests (non-blocking, item N1).

## 3. Checks against the SPEC (all passed unless said)
- **Only the loss differs from T4c.** Data, init, stream, recipe and stacking are T4c's. Evidence: the full-length
  e = 0 and (1, 0, 0, 0, 0) runs equal T4c in val K 1-3, every recorded test (K, T), every per-pass trace and |z_t|
  (10 of 10 seeds per variant per check; I also found the K-bit-zeroed test and the path sizes bit-equal). Every run row
  stores pair (2, 3), width 64, depth 5, batch 128, stream 70,000 + s, alpha0 = 1 for `add` only. Recipes equal the
  T4c finals' (`add` SGD 0.01 / 20,000; `lin` SGD 0.03 / 5,000; `mlp` SGD 0.01 / 5,000).
- **multiT.** Five read-outs after passes K, K + 1, ..., K + 4, all with label pi^K(s), loss = mean over the 5
  read-outs. `MultiStack.forward_multi` keeps z after pass K + o through the same `torch.where` chain; read-out o = 0
  equals T4c's forward bit for bit; o = 1..4 equal the frozen forward at T = K + o. My grouped reimplementation gives
  the same loss and gradient.
- **randT.** e uniform on {0..4} per example from a second generator, seed 71,000 + s; the data stream is untouched.
  Every run's e counts sum to 128 x steps and each share is 0.19-0.21. Masked per-example pass counts equal grouped
  runs (my grouped loss agrees within 1.9e-06).
- **acc(K, T), P, H, D** are computed as defined (K = 1..8, T = K - 1 .. K + 4, T >= 1; P over K 4-6 at T = K;
  H over K 1-3 at T = K + 2). The per-pass change runs to t = K + 4.
- **Pass mark** uses the T4c `final` rows of the same variant and seed, the SPEC thresholds 62.15 / 87.10 / 77.35 and
  H >= -5. Every arm also fails with the exact 0.9 x P_T4c. The smallest gap below a threshold is 32.14 points.
- **Does PASS / FAIL depend on anything but the scheme?** No run diverged (0 of 100, checks 0 of 60). No non-finite cell.
  The recipe does not matter (section 4, robustness). The K bits for K >= 4 are untrained in every net, T4c and T5
  alike; that is the SPEC's stated mechanism, not a confound of the comparison.
- **scalarK** is labelled exploratory everywhere, compared with the one-hot run of the same scheme, and not given a
  pass mark. Its d_in = 51 (init differs) is stated.
- **Selection.** T5 makes no choice, so neither val nor test selects anything. Post-hoc items (4.5, 4.6, 4.9) are
  labelled and decided after the results. The verdict words follow the pre-registered rule (PASS if both; HT17 needs one
  PASS).

## 4. BLOCKING issues
None.

Robustness tests I ran to try to break the main claims (all support the RESULT):
- **Recipe (relevant to `verify/T4cd_r1` B1).** Builder's code, 10-net stacks, T5 schemes at T4c's best-extrapolating
  near-tied recipes (`rerun_repro.py alt`, `alt2`; `alt_recipe.jsonl`; not in the SPEC). P, mean over seeds 0-9:

  | variant, recipe | T4c P at that recipe | multiT P | randT P | D (K 1-3) multiT / randT |
  |---|---|---|---|---|
  | `add` Adam 0.003 / 20,000 (unstacked T4c pick) | 93.44 | 29.30 | 29.04 | 99.10 / 99.05 |
  | `lin` Adam 0.003 / 20,000 | 97.63 | 27.81 | 27.68 | 99.25 / 98.44 |
  | `mlp` Adam 0.003 / 20,000 | 98.46 | 28.83 | 28.58 | 99.26 / 98.62 |
  | `mlp` Adam 0.003 / 5,000 (unstacked T4c pick) | 93.04 | 30.41 | 31.44 | 94.97 / 92.43 |

  H is +0.00 to +0.23 in every row (both schemes). P - P_T4c at the same recipe is -61.6 to -70.0, 0 of 10 seeds better in each row.
  No run diverged. So "the hold is learned, extrapolation is lost" holds at every recipe I tried, including recipes at
  which the in-distribution task is 98-99% solved. HT17's NO is determined by the protocol in the sense of the T4cd
  repair: an implementation that picks T4c's recipes differently gets the same answer.
- **Implementation.** The unstacked reimplementation gives the same verdicts (section 1).
- **The K-bit mechanism, tested on trained bits only** (`extra_checks.py`, item 4; post hoc, mine). On the K = 1-3 test
  sets at T = K passes, I swapped the K bit to another trained value K'. T5 nets then output pi^K'(s) for 75.5-97.8% of
  inputs (their own accuracy is 83.3-97.9%). T4c nets do so for 11.9-12.0% (they ignore the bit). This supports 4.6
  without feeding an unseen input.

## 5. Non-blocking issues and wording fixes
- **N1. Three ranges include the scalarK arms without saying so.**
  - 4.5, "95.2-96.3% of predictions at T = K equal those at T = 12" (`lin`, `mlp`): the 4 primary arms give 95.3-96.3;
    95.2 is `mlp` scalarK-multiT.
  - 4.5, "only 0.8-8.1% of T5 predictions equal pi^(K+1)(s)": the 6 primary arms give 0.8-7.7; 8.1 is `mlp`
    scalarK-randT.
  - Summary (and JSON key finding), "the best single hop count matches only 39.1-48.5%": table 4.6 (primary arms) gives
    41.8-45.8; 39.1 and 48.5 are scalarK arms.
  - Fix: add "(all T5 arms, scalarK included)" or quote the primary range.
- **N2. "On unseen K the T5 loops score like a plain net."** Against T3's 7-layer `plain-param` the `lin` and `mlp` arms
  are reliably above (CIs above 0: +2.01 to +4.70). Suggest "close to a plain net: +0.9 to +4.7 points above the
  7-layer net (`lin` and `mlp` CIs above 0)". A closer reference is T3's 5-layer `plain-same` (P 30.12; same body as
  the loop with one pass; SGD 0.03 / 20,000): `add` -0.11 [-1.77, +1.48] and -0.53 [-2.20, +1.13], `lin` +0.54
  [-0.26, +1.38] and +0.71 [-0.29, +1.63], `mlp` +3.14 [+1.76, +4.53] and +3.23 [+1.70, +4.63] (multiT, randT;
  computed here from `results/t3_extrap.jsonl`, descriptive).
- **N3. "The hold is learned."** For `add` the hold is trivial: alpha went to about 0 and one pass gives the answer, so
  the net is T-invariant like any plain net (the RESULT says this in 4.5). Suggest the summary bullet say "learned (by
  `add` through switching its loop off; by `lin` and `mlp` after 2-3 passes)".
- **N4. Section 2, "max |difference| = 0 in every run".** True for the 100 main and scalarK runs and the 60 check runs.
  In the post-hoc 20,000-step file it cannot be computed for the `lin` randT stack (10 of 80 run rows are NaN, the
  stack holds diverged nets). Say "in every main, scalarK and check run".
- **N5. Provenance of `t5_posthoc_long.jsonl`.** Its rows carry `t5_run.py`'s identity (`fa561e47...`), which does not
  include `t5_posthoc.py`, the script that set 20,000 steps and added the 5,000-step checkpoint. Nothing is lost
  (`t5_posthoc.py` is unchanged; its identity in the curves rows equals the current file), but section 1 should say so.
- **N6. Deviation 10 and the stop rule.** SPEC_T5 says "no new recipe search" and "if nothing passes, T5 stops there".
  A 20,000-step budget is a new recipe. It is labelled post hoc and cannot change HT17, so this is fine; deviation 10
  could say plainly that these runs go beyond the stop rule as a diagnostic.
- **N7. Suggested additions** (they strengthen the RESULT): the recipe robustness table of section 4 above (it closes
  the open point in deviation 9 and in section 8, first bullet), and the trained-bit swap test.
- **N8. Small items.**
  - Section 5: "realised mean of K + e (3.9996-3.9998)" are arm means; per seed it is 3.998-4.003, and the training
    MACs per example in the table are seed 0's values.
  - Section 5: "22-143 s (main runs)" includes the scalarK runs (22 s is `lin` scalarK-randT).
  - 4.9: val 16.52-22.25% is compared with the test majority rate 17.30-17.54% (seed means per K); per seed the test
    majority rate is 16.8-18.2%.
  - The builder's JSON says the thresholds differ from 0.9 x P_T4c "by at most 0.007"; the RESULT's 0.006 is right
    (0.0064).

## 6. Process notes (mine)
- At most 2 of my Python processes at a time, with lanes in the background and logs in `logs/` (each with an exit
  marker; all 0).
- My first `indep_check.py` run crashed on a bug in my own check script (a dict built for all variants at once). I
  deleted its partial `indep_check.jsonl` before the rerun. I also deleted my 2-row smoke file `indep_smoke.jsonl`.
  Neither is used in any number.
- A stray `cat` I started by mistake waited on stdin and created an empty file `/tmp/claude-501/dummy`; I killed it and
  removed the empty file. No other file outside this folder was touched.
- I added the `alt2` mode to `rerun_repro.py` while its `alt` run was going. So the `alt` rows carry an older code
  identity of my script than the `alt2` rows; the builder's code was the same in both.

## 7. Files (this folder)
- Recompute: `recompute.py` -> `logs/recompute.log`.
- Bit-for-bit: `rerun_repro.py` (`main`, `extra`, `long`), `rerun_main.jsonl`, `rerun_extra.jsonl`, `rerun_long.jsonl`;
  `compare_repro.py` -> `logs/compare_repro.log`.
- Unstacked: `indep.py`, `laneB.sh`, `indep.jsonl` (60 runs), `logs/laneB.log`; faithfulness `indep_check.py`,
  `indep_check.jsonl`, `logs/indep_check.log`.
- Recipe robustness (not in the SPEC): `rerun_repro.py alt`, `alt2` -> `alt_recipe.jsonl`, `logs/alt_recipe.log`,
  `logs/alt2_recipe.log`; summary in `logs/compare_repro.log`.
- Saved-net checks: `extra_checks.py`, `extra_checks.jsonl`, `logs/extra_checks.log`.
- Helper: `vrec.py`.
