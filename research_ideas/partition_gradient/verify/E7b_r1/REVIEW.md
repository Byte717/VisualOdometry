# Review of RESULT_E7b.md, round 1

Reviewer files are all in this folder:
- `recompute.py` -> `recompute_out.txt`: every number in the RESULT, recomputed from the JSONL.
- `rerun.py` -> `rerun_*.jsonl`: my own reimplementation of the E7b arms. It does not import `code/e7b_*.py`. From the
  repo it uses only `common.py` and `e6c_kfac.train_record`.
- `compare.py` -> `compare_out.txt`: my rerun compared row by row with the builder's records.
- `extra.py`, `check_kfacw.py`, `check_q4ft.py` (and `*_out.txt`): small extra checks.
- Logs: `logs/`. Every run ended with `EXIT 0` and `exit=0`.

## 1. Bottom line

- All 18 primary verdicts reproduce, and so do all numbers in the tables. My independent reimplementation gives
  the builder's post-hoc rows, recovery-tuning rows and trained-arm rows bit for bit.
- No bug changes a verdict.
- One stated conclusion is wrong (the builder's summary, key finding 6). On digits10, HB6 is won by the int4 post-hoc
  arm before any tuning; recovery tuning adds +0.0 points. See section 4.

## 2. What I reproduced (counts)

**Recompute from the JSONL** (`recompute.py`): 1345 checks, 0 mismatches beyond rounding. They cover:
- every cell of the section 3 tables, the HB6 table, all of 4.1-4.7 and section 5;
- the numbers quoted in the text;
- row counts and code identities (recomputed from the files on disk; both match);
- the pick re-derivations below.

**Picks re-derived from the tuning rows (val only):**
- All 24 +ft (arm, lr) picks match.
- All 33 small-dense / small-dense-q8 / lora-scratch picks match.
- The post-hoc-only pick agrees in 18/24 cells.
- The +ft lr is at a grid edge in 15/24 picks.
- All 240 ft_final rows use the recorded pick.
- All 240 rival rows use the picked lr and (picked steps + R).
- No tuning row has a test field.
- No post-hoc row from a tuning seed has a test value.

**Byte accounting, recounted with my own formulas** (ranks / kept entries x per-component cost, seed, sign bits,
index bytes): 1989/1989 post-hoc rows give the recorded bytes, budget and leftover.
- 1950 rows fit the budget.
- The other 39 are the sign arm at beta 1/32, 32 bytes over on every task. This overshoot is declared.
- The 330 trained-arm final rows: bytes and bias bytes recount correctly, and all fit.
- Small-dense widths are the largest that fit (240/240). Lora ranks are the largest that fit (90/90).

**Independent rerun** (`rerun.py`, compared in `compare_out.txt`): 2652 rows compared, 2646 equal in every field
(11682 / 11688 fields).

| part | rows | equal |
|---|---|---|
| base nets, final seeds 0-9 (val, test) | 30 | 30 |
| post-hoc arms, every arm x beta, final seeds 0-9 (val, test, bytes, ranks / ks) | 1530 | 1530 |
| +ft final at the recorded picks, every beta, R = 250 and 1000 (val0, val, test) | 240 | 240 |
| post-hoc arms, tuning seeds 100-102 (val, bytes, ranks / ks) | 459 | 459 |
| +ft tuning grid at beta 0.05 (6 arms x 3 lr x 3 seeds x 3 tasks) | 162 | 156 |
| separate 250-step +ft runs vs the builder's nested 250-step value | 54 | 54 |
| small-dense at beta 0.05, seeds 0-9: picked steps, +250, +1000 as separate runs | 90 | 90 |
| small-dense-q8 and lora-scratch at beta 0.05, seeds 0-9 | 60 | 60 |
| small-dense tuning at beta 0.05 (picked lr, 3 step counts as separate runs) | 27 | 27 |

The 6 differing rows are digits10 `kfac-W` / `kfac-W-lg` +ft tuning runs, val at R = 1000 only, at lr 0.003-0.01.
`check_kfacw.py` shows why:
- My starting factors differ from the builder's by about 3e-15.
- SGD amplifies that difference over 1000 steps in this hard, chaotic case. For example, seed 102 at lr 0.01 gives
  val 0.543 with the builder's factors and 0.607 with mine.
- The builder's code reproduces its own record exactly.
- My training loop started from the builder's factors gives the builder's number.

So this is float rounding, not a logic difference. These cells are never picked. Every `kfac-W` cell that was picked
(planted and global, beta 0.1 and 0.2) reproduces exactly from my factors.

## 3. Implementation vs SPEC (checked)

- **Byte accounting.** I checked each cost against the SPEC:
  - fp32 4(m+n) per component;
  - int8 (m+n)+8 (one fp32 scale per vector);
  - int4 ceil(m/2)+ceil(n/2)+8 (D4: 0.5 byte more for the 1 x 64 layer only);
  - sparse 4k + min(bitmap, k x ceil(log2 mn) bits);
  - sign ceil(mn/8)+4 per layer;
  - 8 seed bytes for seed arms, none for kfac-W;
  - small-dense-q8 one fp32 scale per row.
  All are correct, and my rerun reproduces every rank and kept-entry count.
- **Loss-greedy.** It uses `Xtr[:1024]` (training data). My own loss-greedy on the same calibration set gives the
  builder's ranks in all 312 lg rows (240 final + 72 tune). It follows the SPEC rule: rank-1 floor, all layers tried
  each step, stop when nothing fits.
- **Quantisation.** It is symmetric per vector: int8 codes -127..127, int4 codes -7..7. Re-quantising stored
  factors is idempotent (change 0.0 on real nets).
- **Recovery tuning starts exactly from the compressed model.** The step-0 weights of the builder's FactorNet equal
  the post-hoc weights with max abs difference 0, and the biases are equal too. I checked 24 (task, arm, beta)
  cases. The step-0 val matches in 888/888 runs.
- **D1 (balanced factor pairs) is justified.** I tested the SPEC's literal split on digits10 seed 100 at beta 0.05,
  where |u| reaches 931 and |v| is about 0.01:
  - post-hoc val is identical, with weight differences of 2e-16 or less;
  - +ft goes non-finite at all three lrs (0.001, 0.003, 0.01).
- **D8 (nested evaluation) holds.** 27 small-dense tuning runs, 60 rival runs and 54 +ft runs, all run separately,
  equal the nested values.
- **Selection.** Every choice uses val on tuning seeds 100-102. Test is read once per (method, seed). The marks
  follow the pre-registered rule in all cells.
- **HB6 rival.** It is small-dense at its picked lr, trained for (picked steps + 1000) steps, as the SPEC says. The
  digits10 seed-1 collapse (0.925 at 8000 steps, 0.797 at 9000) reproduces in a separate run. Without seed 1, HB6 on
  digits10 is still +2.6 [+1.5, +3.5] 8/9 (WORKS).

## 4. BLOCKING issues

**B1. HB6 on digits10 is won before tuning, not by recovery tuning.** This is a conclusion error. The builder's
summary (key finding 6) says "Recovery tuning lets the best post-hoc arm beat small-dense+1000 on digits10 (+4.0
...)". That is wrong. The picked arm is `seed+kfac-dW-q4`. At beta 0.05 (test, seeds 0-9):
- +ft(R = 1000) minus the same arm untuned: +0.0 [+0.0, +0.1], 1/10 wins. Tuning changes almost nothing.
- Untuned q4 minus small-dense+1000: +4.0 [+1.8, +7.2] 9/10 (WORKS). The untuned arm alone gives the whole HB6
  number.
- Untuned q4 minus small-dense at its picked steps: +2.6 [+1.7, +3.4] 9/10.

The RESULT itself states the +0.0 in section 4.6 and makes no false causal claim. But section 3 presents the digits10
win as a "+ft" result without saying this, and the summary draws the wrong conclusion from it.

Needed fix (wording only):
1. Add one sentence to section 3, HB6, and correct the summary. On digits10 the untuned int4 post-hoc arm already
   beats small-dense (+4.0 vs the rival, +2.6 vs small-dense at its picked steps), and tuning adds +0.0. On planted,
   tuning moves the picked int8 arm from -1.9 [-2.8, -0.9] to +0.3 (UNCLEAR). On global it moves from
   -2.9 [-3.2, -2.6] to -1.0 (FAILS).
2. So "does a short recovery fine-tune let a post-hoc method catch a net trained small?" has this answer: not
   needed on digits10, a tie on planted, no on global.

No other issue changes a verdict, a number or a conclusion.

## 5. Non-blocking issues and wording fixes

1. **"7-level" int4 (RESULT lines 199 and 288).** Symmetric int4 here uses codes -7..7, which is 15 levels. I
   checked that all 15 occur. Say "15-level".
2. **Section 2, "Budgets: 1989/1989 post-hoc rows fit".** In fact 1950/1989 fit. The other 39 rows are the sign arm
   at 1/32, 32 bytes over. Say "1989/1989 within budget or the declared sign overshoot".
3. **Section 3, last bullet: "every fp32 arm is far below the full net (0.42 to 0.68)".** That range is
   `seed+kfac-dW` only. The fp32 arms at beta 0.05 span 0.181 (`kfac-W`, digits10) to 0.775 (`seed+grad-dW`,
   global).
4. **Small-dense picks also sit at the steps-grid maximum.** This happens in 5/12 cells, including all three
   beta 0.05 cells that set the HB6 rival. That is the same rate as lora-scratch (5/9). Section 4.5 mentions only the
   corner (2/12). Add this. It hardly matters for HB6: the extra 250 / 1000 steps did not help small-dense on
   digits10 or global.
5. **Summary, "about 26-31% of the budget".** The uncounted bias difference is 1100/4224 = 26% (digits10) and
   1040/3545 = 29% (planted, global). Say 26-29%.
6. **Hypothesis "re-quantising undoes the small fp32 updates" (section 4.6).** I tested it on tuning seeds, val only
   (`check_q4ft.py`): digits10, q4, beta 0.05, lr 0.01, R = 1000.
   - The training loss is already 0.001-0.003 before tuning.
   - Tuning moves the factors by only 1.6-2.5%.
   - With fp factors, val rises 0.953 -> 0.957; after re-quantising, 0.954.
   - Tuning only the biases changes nothing.
   So both parts are true: little gradient signal is left, and re-quantisation removes most of what remains. The
   RESULT may cite this as a reviewer check.
7. **D1 wording.** "|u| about 1e2, |v| about 1e-3": on digits10 seed 100 the largest norms are 931 and 0.011. The
   order of magnitude is roughly right and the reason stands.
8. **kfac-W recovery tuning is numerically fragile on digits10** (section 2 above). Perturbing the starting factors by
   1e-15 moves val by up to 6 points at lr 0.01. It does not affect any picked cell or verdict. One sentence in
   section 6 would help readers.
9. **Shell exit line.** The missing shell `exit=` line of `e7b_small.py small` is harmless. The JSONL is complete
   (1369 rows = 648 + 216 + 24 + 240 + 240 + 1), `EXIT 0` was printed, and 120 of its final / rival rows plus 27 of
   its tuning rows reproduce bit for bit.
10. **Small text omissions** (not errors):
    - Loss-greedy is better at beta 0.1 on digits10 (+4.3, WORKS). This is in table 4.2 but missing from the
      summary's key finding 5.
    - The +ft lr picks on planted and global at beta 0.05 sit at the lower edge (0.001), and val still rises as lr
      falls (0.908 / 0.899 / 0.886 for planted q8). So the planted UNCLEAR could change with a smaller lr. This is
      already flagged in general terms.

## 6. Verdicts

All 18 primary verdicts confirmed:
- HB1 WORKS / WORKS / UNCLEAR;
- HB2 and HB3 WORKS on all three tasks;
- HB4 UNCLEAR on all three tasks;
- HB5 WORKS on all three tasks;
- HB6 WORKS (digits10) / UNCLEAR (planted) / FAILS (global).

The secondary and exploratory marks in sections 4.2-4.7 are also confirmed. Only B1 needs a change, and it is a
wording change about what drives HB6 on digits10.
