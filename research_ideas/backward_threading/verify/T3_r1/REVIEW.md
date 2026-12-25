# Review of RESULT_T3.md, round 1

Reviewer for group T3, 2026-12-24. I checked `RESULT_T3.md` against `SPEC.md` (section 0 and T3), the builder's
scripts (`code/t3_*.py`) and every T3 JSONL file. Everything I ran and wrote is in this folder. I changed nothing
outside it. No git command was run.

## Short verdict
- The records support the RESULT's numbers. 561 of 563 recomputed checks agree. 488 of 488 rerun rows match bit
  for bit. An independent reimplementation, with no stacking and with `torch.optim`, gives the same HT8 marks.
- The HT8 marks on seeds 0-9 follow the pre-registered rule: K = 3 WORKS, K = 4 UNCLEAR, K = 2 FAILS.
- 3 blocking issues. None changes an HT8 mark on seeds 0-9.
  1. **The 5,000-step stage 1 changed the picked loop at K = 3 and K = 4.** I ran the SPEC's 20,000-step stage 1
     on all 128 configurations. It picks `mlp_12_T4` (K = 3) and `mlp_12_T5` (K = 4), not `mlp_12_T2`. With these
     picks, K = 3 still WORKS. The K = 4 story changes: the fresh-seed FAILS becomes UNCLEAR, "plain-same beats the
     loop" becomes UNCLEAR, and the loop solves K = 4 exactly (100.00% test) on 9 of 20 seeds.
  2. The FLOP control for the i = 1 pick is not the closest depth, as the RESULT says it is. Depth 8 is closer.
     With depth 8, the secondary loop - plain-flop numbers shrink (K = 4: +1.64 becomes +0.77). The marks stay.
  3. Two divergence counts are rows, but the text calls them runs (alt arm: 26 rows = 16 of 45 runs).

## 1. What I reproduced
Scripts, logs and records are in this folder. Every log ends with `EXIT=0`.

**Recomputation** (`recompute.py`, `recompute.log`): own code, no `t3_*` imports. 563 checks against RESULT
numbers and SPEC conditions; 561 agree.
- Every number in the tables of sections 3, 4.1-4.5, 5 and 6, plus the counts and checks of sections 1-2.
- Picks recomputed with exact counts (accuracy x 5,000): all stage-1 picks (pointer, extrapolation, CNN) and
  every stage-2 pick. Every final row uses the val pick of its arm.
- Paired CIs with `common.paired_ci` and an independent copy of the same bootstrap (identical to 1e-12).
- Pointer labels decoded independently from the one-hot inputs, for 118 val/test sets and the 60 extrapolation
  test sets: all equal. No self-loops. d_in = 42. All 59 stored majority rates equal the regenerated test sets.
- Parameter and MAC counts with my own formulas.

**Bit-for-bit reruns with the builder's code and the same stacks** (`rerun_repro.py`, `rerun_repro_*.jsonl`,
code `2a499cfa6f504848`; `summarize.log` section A). 488 of 488 rows match exactly (val, test, losses, check,
params, MACs, diverged flag):
- pointer finals, width 64: all 4 arms x K = 2, 3, 4 x seeds 0-9 (120 rows);
- width 128, K = 4: loop and plain-param, seeds 0-9 (20); fresh seeds 10-19, K = 3: loop and plain-param (20);
- tuning rows: three stage-1 stacks (`mlp_12_T2`, `lin_23_T2`, `rep_45_T2`; 27 rows) and two stage-2 stacks
  (K = 3 sc-loop, K = 4 sc-plain-param; 60 rows); alt final K = 3 (10);
- extrapolation: the stage-1 stack of `mlp_12` (6) and all five final arms (50);
- CNN: base finals (5; the retrained weights equal the saved `.pt` files), all 150 zero-shot rows, ft and sc
  finals (20).

Bit-exactness needs the same stack size. With 6 instead of 9 nets per stack, 624 of 768 stage-1 rows were
bit-equal (`summarize.log`).

**Independent reimplementation** (`rerun_indep.py`, `rerun_indep_*.jsonl`; `summarize.log` sections B-D). Frozen
constructors, one net at a time, `torch.optim`, frozen loss, the SPEC's streams. Training is chaotic over 20,000
steps, so I compare marks, not bits.
- Pointer, width 64: all 4 arms at K = 3 and K = 4 for seeds 0-9, and at K = 2 for seeds 0-1 (88 runs).
  - HT8 K = 3: +0.63 [+0.47, +0.80] 10/10 WORKS (builder +0.63 WORKS).
  - HT8 K = 4: +0.33 [-0.31, +0.95] 7/10 UNCLEAR (builder +0.60 UNCLEAR).
  - K = 2: all nets 100.00%.
  - Arm means are within 0.4 points of the builder's. The mean per-seed gap is 0.03-0.79 points.
- Extrapolation, seeds 0-1: ex-loop with explicit K groups (T = K per group), ex-loop-fixT, ex-plain-param. Per-K
  accuracies are within 5 points of the builder's (K = 4-6 loop 84.9-86.1 / 80.5-80.7 / 74.1-76.9).
- CNN, seeds 0-1: own nn.Conv2d model. Base, ft-loop, ft-noloop and sc-loop are within 1 test image (0.28 points)
  of the builder's. All 60 zero-shot cell-seed pairs drop by 51-96 points (the builder's same cells: 47-93). Zero-init add / lin loops equal
  the base at T = 3 exactly (max |logit difference| 0).

**Builder's own checks rerun:** `t3_test.py` ALL PASS (4.2e-7 and 4.8e-6, as reported), `t3_cnn.py check` ALL
PASS, `test_tcommon.py` ALL PASS (`logs/builder_*.log`).

## 2. Mismatches with the records
Only two of the 563 checks disagree.
- Section 3: "K = 2 99.97 (tied with 3 others, the tie went to the cheapest)". It is not a tie. `mlp_12_T2` has
  14,996 of 15,000 val answers right. The next three have 14,995. The pick is the same.
- Sections 2.5 and 7.5: "plain-flop for i = 1 is the closest depth (+8.5% MACs)". This is false. See B2.

## 3. Blocking issues

### B1. The SPEC's 20,000-step stage 1 picks other loops; the K = 4 conclusions do not survive
- **What the SPEC says.** Stage 1 runs at Adam 0.001 / 20,000 steps. SPEC.md has no 5,000-step fallback. The
  RESULT calls it "the allowed fallback" and lists it as deviation 1.
- **What the records already show.** The builder's own stage-2 rows contain `mlp_12_T2` at Adam 0.001 /
  20,000 steps. At K = 3 it has 14,893 of 15,000 val answers right. That is below `mlp_14_T5` (14,898), from
  the stopped 20,000-step stage 1. So the pre-registered stage 1 would not have picked `mlp_12_T2` at K = 3.
- **My test (X1, `s1_20k.py`, `extra.py`).** I ran the SPEC's stage 1 with the builder's training code: Adam
  0.001 / 20,000 steps, all 128 configurations, tuning seeds 100-102, K = 3 and 4, val only. Then I ran the
  SPEC's stage-2 grid for each pick, seeds 0-9, and fresh seeds 10-19.
  - Picks: K = 3 `mlp_12_T4` (14,992 / 15,000). Here `mlp_12_T2` ranks 27th (14,893). K = 4 `mlp_12_T5`
    (13,637). The next two are `mlp_34_T2` (13,594) and `mlp_12_T2` (13,589).
  - Both picks have the same 7-layer plain-param control as the builder's: path 6,890 parameters, 2 extra
    layers. So the builder's plain-param rows are the identical control: same nets, same init, same stream.
  - Stage-2 picks: both SGD 0.01 / 20,000 (val 100.00 and 91.71).

| K | seeds | SPEC-pick loop test % | HT8: loop - plain-param | loop - plain-same | RESULT (builder's pick) |
|---|---|---|---|---|---|
| 3 | 0-9 | 100.00 +- 0.00 (`mlp_12_T4`) | +0.65 [+0.46, +0.86] 10/10 WORKS | +0.41 [+0.32, +0.51] UNCLEAR | +0.63 WORKS; +0.38 FAILS |
| 3 | 10-19 | 100.00 +- 0.00 | +0.80 [+0.55, +1.05] 10/10 WORKS | +0.53 [+0.37, +0.72] WORKS | +0.72 WORKS; +0.45 UNCLEAR |
| 4 | 0-9 | 91.76 +- 7.24 (`mlp_12_T5`) | +0.94 [-3.52, +5.62] 4/10 UNCLEAR | -0.78 [-5.23, +3.87] UNCLEAR | +0.60 UNCLEAR; -1.11 FAILS |
| 4 | 10-19 | 93.26 +- 7.16 | +1.93 [-2.35, +6.18] 5/10 UNCLEAR | +1.06 [-3.17, +5.32] UNCLEAR | -0.63 FAILS; -1.50 FAILS |

  - At K = 4 the SPEC pick is bimodal. It reaches exactly 100.00% test on 4 of 10 seeds (0-9) and 5 of 10 fresh
    seeds. The other seeds score 84.3-88.9%. No plain net in the records exceeds 93.9% at K = 4 (60 runs, seeds
    0-19). The builder's `mlp_12_T2` never exceeds 92.9%.
- **What changes.**
  - The HT8 marks on seeds 0-9 stay the same: WORKS at K = 3, UNCLEAR at K = 4.
  - The fresh-seed K = 4 result "the sign flips: -0.63, FAILS" is a property of the 5,000-step pick. Under
    the SPEC's stage 1 it is +1.93, UNCLEAR.
  - "The plain net with 5 layers ... better than the loop at K = 4 (-1.11, FAILS)" becomes -0.78, UNCLEAR
    (fresh seeds +1.06, UNCLEAR).
  - The K = 3 "plain-same is less than 0.5 points behind the loop (FAILS)" becomes UNCLEAR (fresh: WORKS).
  - Section 4.3 ("the 5,000-step stage 1 did not cost the loop accuracy") should be replaced by this full
    check. In mean accuracy, the SPEC pick is close to the primary loop: +0.03 at K = 3, +0.33 [-4.12, +4.95]
    at K = 4. But it changes which loop is tested and what happens at K = 4.
- **Caveat.** My stage-1 stacks held 6 nets (K = 3, 4) instead of 9. So rows can differ in the last bits from a
  9-net run (624 of 768 bit-equal at 5,000 steps). The K = 3 margin is large: 99 val answers over `mlp_12_T2`.
  The K = 4 margin is small: 43 of 15,000.
- **Suggested fix.** Report the SPEC-protocol HT8 (this table) next to the primary table. Keep HT8 K = 3
  WORKS, K = 4 UNCLEAR. Drop "the sign flips" and "plain-same beats the loop at K = 4" as conclusions. Report
  the K = 4 bimodality as an observation.

### B2. The FLOP control for the i = 1 pick is not the MAC-closest depth
- The SPEC says plain-flop is "MAC-matched for i >= 2; for i = 1 the closest depth, MACs reported".
- For `mlp_12_T2` (33,024 MACs), the builder used depth 9 (35,840 MACs, +8.5%) and called it "the closest
  depth". Depth 8 has 31,744 MACs (-3.9%), which is closer.
- Width 128: depth 9 is +19.1% MACs, depth 8 is +4.9%. Extrapolation: depth 13 is +7.3%, depth 12 is -1.0%.
- **My test (X2, `extra.py d8`).** I ran depth 8 at width 64 with the same stage-2 grid on the tuning seeds,
  then seeds 0-9 and 10-19:

| K | depth-8 pick | loop - depth 8 (seeds 0-9) | RESULT, loop - depth 9 | fresh 10-19, loop - depth 8 | RESULT fresh, depth 9 |
|---|---|---|---|---|---|
| 3 | SGD 0.03 / 20,000, test 99.30 | +0.67 [+0.55, +0.80] 10/10 WORKS | +0.82 [+0.47, +1.24] WORKS | +0.79 [+0.38, +1.23] WORKS | +0.87 WORKS |
| 4 | Adam 0.003 / 20,000, test 90.66 | +0.77 [+0.10, +1.43] 9/10 WORKS | +1.64 [+0.81, +2.39] WORKS | +0.05 [-0.79, +0.86] UNCLEAR | +0.66 UNCLEAR |

- No mark changes. The reported secondary numbers change, and the K = 4 gap halves.
- **Fix.** Correct the "closest depth" sentence, or report the depth-8 numbers. Width 128 and the extrapolation
  plain-flop were not rerun. All their arms are near the ceiling or far below the loop, so their marks would
  not change.

### B3. Two divergence counts call rows runs
- Section 4.3: "26 of its 90 stage-2 runs diverged". There are 26 diverged rows of 90. That is 16 diverged runs
  of 45 (K = 2: 3, K = 3: 8, K = 4: 5). Each stage-2 run has a 5,000-step and a 20,000-step row.
- Section 6, extrapolation stage 2: "16 (ex-loop 4, ex-loop-fixT 6, plain-flop 5, plain-param 1)" counts rows.
  As runs it is 9 (2, 3, 3, 1).
- Section 6 says "counted as runs = rows". The pointer stage-2 "4 runs" are indeed 4 runs. Each one diverged
  after step 5,000.
- **Fix.** Use "rows" or give run counts.

## 4. Focus checks that passed
- **Pointer labels and majority rates.** Labels are pi^K(s). Decoded independently for every val and test set
  used: all equal. Label shares are uniform (16.5-16.8% over 200,000 draws). The majority rates in every row
  equal the regenerated sets (mean 17.29-17.36%).
- **Training stream.** It is fresh every step and identical across arms: generator 70,000 + s per (K, seed),
  in every stack. Bit-for-bit reruns confirm this. Arms with 5,000 steps see a prefix of the same stream.
- **Parameter and MAC matching (d_in = 42).**
  - Path 6,890 parameters, so 2 extra layers: 28,102 vs 26,672 (+5.4%).
  - Width 128: 88,838 vs 94,256 (-5.7%).
  - Loop MACs 33,024; plain-flop MACs 35,840.
  - All as reported, except the "closest" claim (B2).
- **Optimiser grid.** Every (width, K, arm) has the same 10 points x 3 tuning seeds.
- **Selection.** Every choice was made on val with tuning seeds 100-102. No tuning row holds a test accuracy.
  Every final recipe equals the recomputed val pick. Each final row is unique per (arm, seed). The alt and
  fresh runs re-select nothing.
- **Verdict words.** Every mark in the RESULT follows the SPEC rule applied to the printed CI.
- **Extrapolation protocol.**
  - Selection uses val at K <= 3 only.
  - The loop runs T = K + c per example. The per-example pass count equals grouped `tcommon.Looped`
    (`t3_test.py`), and my explicit-group reimplementation reproduces the accuracies.
  - Plain nets get K as a one-hot input.
  - c = 0 was picked by the cost tie rule, among 5 (config, c) pairs that are exactly tied at 100.00% val.
- **CNN function preservation.**
  - The builder's checks pass, and my own model gives exactly 0 difference for zero-init add / lin loops at
    T = 3.
  - Stacked CNN loop training is exact. In float64 with an exact learning rate, the gap to `torch.optim.SGD`
    stays at 3e-17 to 2e-16 over 30 steps, for lin (random and zero path), add and rep loops (`cnn_f64.py`).
  - The slow float64 drift in the builder's diagnostic (about 1e-10 to 2e-9) comes from the float32-stored lr,
    as the RESULT says. My first run reproduced it with a float32-to-float64 cast (`logs/cnn_f64_lr_float32_cast.log`).
- **Does HT8 depend on the optimiser or the step budget?** This uses the builder's stage-2 grid (tuning seeds,
  val, loop vs plain-param).
  - K = 3: the loop leads at every 20,000-step recipe that trains. Adam 0.001 99.29 vs 98.06; Adam 0.003
    99.73 vs 99.08; SGD 0.01 100.00 vs 98.41; SGD 0.03 100.00 vs 99.23. At SGD 0.1 all nets collapse.
  - K = 4: the loop trails at 3 of the 4 recipes where both nets train normally. Adam 0.001 90.63 vs 91.21;
    Adam 0.003 90.99 vs 91.41; SGD 0.03 88.07 vs 90.49; SGD 0.01 89.13 vs 89.05. At SGD 0.1 the plain-param
    net collapses on some seeds (38.09) and the loop less so (74.93).
  - So K = 3 is robust to the optimiser. K = 4 is not. The stage-1 step budget matters at K = 4 (B1).

## 5. Non-blocking issues and suggested wording
1. **Summary, "K = 2: all nets are at 100%".** At width 64, plain-same is 99.94 +- 0.14 and plain-flop is
   99.998. Say "the loop and plain-param are at 100.00%".
2. **"CI touches 0" (K = 4).** The CI is [-0.02, +1.22]. Say "the CI includes 0".
3. **K = 3 loop - plain-same FAILS is on the boundary.** The CI upper end is +0.49 against a threshold of 0.5.
   My independent replication gives +0.40 [+0.21, +0.66], UNCLEAR. Fresh seeds give UNCLEAR. Say "about 0.4
   points; the mark is on the FAILS / UNCLEAR boundary".
4. **The pointer test does not hold out inputs.** n = 6 gives only 5^6 x 6 = 93,750 distinct inputs. A
   20,000-step run draws 2.56 M training examples. So practically every val and test input was also a training
   input. Test accuracy measures fit to the whole input distribution, not generalisation to unseen inputs. Say
   so once.
5. **Extrapolation input encoding.** K is one-hot. For K >= 4 those input bits are never active in training, so
   their first-layer weights stay at init in every net. Plain nets therefore have no trained route to "more
   hops"; their failure is partly by construction. The loop is hurt by those bits too. Zeroing them raises my
   rerun loop's K = 4/5/6 accuracy from 86.1/80.7/76.9 to 95.8/91.7/84.1 (seed 0). Suggest one sentence on this.
6. **Hypotheses (a) and (b) of section 4.4 can now be reported as checked (labelled reviewer checks).**
   - (a) The rerun loops output pi^T(s) for T passes, whatever K is. On the K = 2 test set the agreement is
     99.9-100% for T = 1-3 (83-96% for T = 4-6). The base rates in `logs/extrap_cycles.log` match the
     "scored at T = 3" row (35.99 / 0.00 / 100 / 0.00 / 49.58 / 29.84 vs 36.14 / 0.00 / 99.98 / 1.56 / 48.53 /
     29.03).
   - (b) On unseen K, the plain-param net's output equals pi^3(s) on 55-66% of inputs (2 seeds). pi^5 equals
     pi^3 on 49.6% of K = 5 inputs, which matches the plain nets' ~45%.
7. **CNN ft.** Plain fine-tuning at the picked recipe (lr 0.003 / 1,000 steps) left test predictions unchanged
   in 5 of 5 seeds. All six ft-loop recipes tie on val at 97.68 (the base's val). The ft-loop arm differs from
   the base on one seed only (-0.56). Say that both arms are essentially the base net.
8. **Section 2.4 omits one failed check.** `logs/t3_cnn_check.log` shows the 10-step LoopCNN check failing at
   7.2e-5, before its tolerance was set to 2e-4. The RESULT mentions only the 30-step failure. The relaxation
   is justified (see section 4, CNN), but the log and the second change should be listed.
9. **"The allowed fallback" (deviation 1).** SPEC.md does not contain it. Cite where it was allowed, or call it
   a deviation only.
10. **Width 128** reuses the width-64 5,000-step pick. Under the SPEC's stage 1 that pick changes (B1), so the
    width-128 rows test a configuration the protocol would not pick. This is secondary; all arms are near the
    ceiling.

## 6. Files (all in this folder)
- `recompute.py` -> `recompute.log`: recomputation, 563 checks.
- `s1_20k.py` -> `s1_20k_shard{0,1}.jsonl`, `logs/s1_20k_shard*.log`: the SPEC's 20,000-step stage 1 (X1).
- `extra.py` -> `extra_s2_K{3,4}.jsonl`, `extra_final_K{3,4}.jsonl` (X1); `extra_d8_K{3,4}.jsonl` (X2);
  `logs/extra_*.log`. Code `76991981f809ed55`.
- `rerun_repro.py` -> `rerun_repro_*.jsonl`, `logs/rerun_repro_*.log`: bit-for-bit reruns.
- `rerun_indep.py` -> `rerun_indep_*.jsonl`, `logs/rerun_indep_*.log`: independent reimplementation. Code
  `5e6bb6f7febdf653` for the first pointer set; `cf110ee892f4fc9f` after a seeds-2-9 option was added.
- `cnn_f64.py` -> `logs/cnn_f64.log` (exact lr), `logs/cnn_f64_lr_float32_cast.log` (first run, float32 lr).
- `extrap_cycles.py` -> `logs/extrap_cycles.log`.
- `summarize.py` -> `summarize.log`.
- `vrec.py`: recorder that writes only into this folder.
- `logs/builder_*.log`: the builder's tests, rerun.
