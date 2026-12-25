# Review of RESULT_E7b.md, round 2 (after the round-1 repair)

All reviewer files are in this folder. Every run ended with `EXIT 0` and `exit=0` (logs in `logs/`).
- `recompute.py` -> `recompute_out.txt`: every number in the RESULT, recomputed from the JSONL. It does not import
  `e7b_analyze.py` or `e7b_lib.py`. It parses the RESULT's tables and compares each cell.
- `rerun.py` -> `rerun_{final,tune,small,extra}.jsonl`: my own reimplementation of the E7b arms. It does not import
  any `code/e7b_*.py`. From the repo it uses only `common.py` and the SPEC-mandated `e6c_kfac.train_record`,
  `sqrt_pair` and `picked_recipes`.
- `compare.py` -> `compare_out.txt`: my rerun against the builder's records, field by field.
- `extra_rival.py`, `extra_ftlong.py` (and `*_out.txt`, `*.jsonl`): two exploratory checks (section 5).
- `logs/analyze_v1_rerun.log`, `logs/analyze_v2_rerun.log`: both analysis versions rerun.

## 1. Bottom line

- All 18 primary verdicts reproduce. Every number in the RESULT reproduces (7043 checks, 0 mismatches).
- My independent rerun gives the builder's records bit for bit: 684 of 684 compared rows, 3075 of 3075 fields.
  This includes all 39 rows of the repair script `e7b_r1_checks.py`.
- The round-1 blocking issue (B1) is fixed correctly. The repair changed no record and broke nothing.
- One new blocking issue (B2, wording only). The RESULT says the small-dense grid edge "matters little" for HB6,
  and answers the SPEC question with "a tie on planted". On planted that is not right once the rival may train
  longer. With the steps picked on val (tuning seeds) from a longer grid, the rival beats +ft on planted test:
  -1.6 [-2.5, -0.8] 2/10 (exploratory). The +ft arm gains nothing from longer tuning. The pre-registered HB6
  verdict (UNCLEAR on planted) stands and must not change.

## 2. What I reproduced (counts)

**Recompute** (`recompute.py`): 7043 checks, 0 mismatches beyond rounding. They cover:
- every cell of every table in sections 3, 4.1-4.6 and 9 (15 primary rows, the HB6 and decomposition tables,
  234 numeric cells of 4.1, the 4.2-4.6 tables, the lr-edge, rival and bias-inclusive tables);
- the numbers in the text (sections 2, 3, 4.1-4.7, 5, 6, 7), including all new repair numbers;
- row counts (1116 / 1884 / 1369 / 390 / 39) and code identities. The identities of the scripts on disk today
  equal the recorded ones (8e9c112297135642, d706696faa3d1964, 36f0e4edb2975f0c);
- picks re-derived from val on tuning seeds: 24/24 +ft (arm, lr) picks; 33/33 small-dense, small-dense-q8 and
  lora-scratch picks. Every final, rival and ft_final row uses its pick. No tuning row has a test value;
- bytes recounted with my own formulas for all 1989 post-hoc rows (1989 equal; 1950 fit; 39 are the declared
  sign overshoot of 32 bytes) and all 330 trained-arm final rows (330 equal; widths and ranks are the largest
  that fit; all fit). For every low-rank row the allocator stopped only when no further component fit, and the
  rank-1 floor holds whenever it fits;
- every verdict word follows the pre-registered marks.

**Logs.** Version 2 of `e7b_analyze.py`, rerun, prints `logs/e7b_analyze.log` line for line. Version 1, rerun,
prints `logs/superseded/e7b_analyze_r0.log` line for line. Sections 1-7 of the new log equal the old log.

**Independent rerun** (`rerun.py`, `compare_out.txt`): 675 rerun rows, compared 684 times (9 edge-lr rows are
checked against both the tune file and `e7b_r1_checks`). All equal.

| part | rows equal / rows |
|---|---|
| final seeds 1 and 6, every task: base nets (val, test) | 6 / 6 |
| post-hoc primary arms at beta 0.05 (val, test, bytes, ranks) | 42 / 42 |
| post-hoc, all other arms and betas | 264 / 264 |
| +ft at the HB6 cell (beta 0.05, R 1000) | 6 / 6 |
| +ft at every other (beta, R) | 42 / 42 |
| small-dense, small-dense-q8, lora-scratch finals, every beta | 66 / 66 |
| small-dense rivals (picked steps + 250 / + 1000), every beta | 48 / 48 |
| tuning seeds: post-hoc at beta 0.05, all arms (val, bytes, ranks / ks) | 117 / 117 |
| tuning seeds: +ft grid of the primary picked arm (val0, val at R 250 / 1000) | 27 / 27 |
| tuning seeds: small-dense grid, digits10 beta 0.05 (re-derives the pick 0.03 / 8000) | 27 / 27 |
| repair rows `e7b_r1_checks`: lr_edge / int4_codes / q4ft | 24 / 24, 9 / 9, 6 / 6 |

In the q4ft rows even the float fields (losses, relative changes, scale changes) agree exactly.

## 3. Round-1 issues: were they fixed?

- **B1 (blocking): fixed correctly.** Section 3 now says the digits10 win comes before tuning. All its numbers
  are right: untuned int4 minus rival +4.0 [+1.8, +7.2] 9/10; minus small-dense at its picked steps
  +2.6 [+1.7, +3.4] 9/10; tuning adds +0.0 [+0.0, +0.1] 1/10; +ft test equals untuned test in 9/10 seeds; planted
  -1.9 -> +0.3; global -2.9 -> -1.0. The new decomposition in section 4.6 is right too (digits10 untuned beats the
  rival at every beta; the other four WORKS cells are won by tuning). The bias-inclusive caveat (-1.0 untuned,
  +1.2 tuned) is right. No sentence still claims that tuning made the digits10 win. REPORT.md has no E7b text.
- **Non-blocking 1-10: all addressed.** "15-level" (all 15 codes occur in 9/9 nets: reproduced). 1950/1989 fit.
  0.181-0.775. Small-dense at the steps maximum in 5/12 cells, including the three HB6 rival cells. 26.0% and
  29.3%. The re-quantisation test, now a tested exploratory finding (0 of 22188 int4 codes change; +0.46 vs
  +0.09 points: reproduced exactly). D1 wording (931 and 0.011). The kfac-W fragility note. The exit-line note.
  The lr-edge check (reproduced exactly: planted 0.9077 / 0.9070 / 0.9051, global 0.9087 / 0.9046 / 0.9006,
  digits10 0.9554 at lr 0.03, +0.2 points = 2 of 359 val examples on one seed).

## 4. Implementation vs SPEC (checked again)

- **Bytes.** fp32 4(m+n); int8 (m+n)+8; int4 ceil(m/2)+ceil(n/2)+8 (D4); sparse 4k + min(bitmap, coordinate
  list); sign ceil(mn/8)+4 per layer; seed 8 bytes for seed arms only; small-dense-q8 one fp32 scale per row.
  Recomputed for every row (section 2). The budget is never exceeded except the declared sign arm at 1/32.
  In my full scan the sparse byte count never decreases with K (48/48), so the builder's bisection is valid.
- **Loss-greedy** uses `Xtr[:1024]` only. My own loss-greedy on that set gives the same ranks in every rerun row.
- **Quantisation.** Symmetric per vector (int8 -127..127, int4 -7..7). My own quantiser gives identical results.
- **Recovery tuning** starts exactly from the compressed model: step-0 val equals post-hoc val in 888/888 runs,
  and equals the val of the matching post-hoc row in 888/888. My own tuning loop gives the same val and test.
- **+ft pick** is on val, tuning seeds (24/24 re-derived). One tie: digits10 beta 0.1 R 1000, lr 0.003 and
  0.01 have equal mean val; the documented order rule picks 0.003. No effect.
- **HB6 rival** is small-dense at its picked lr for (picked steps + 1000) = 9000 steps on all three tasks.
- **Selection.** Every choice uses val on tuning seeds 100-102. Test is read once per (method, seed).

## 5. BLOCKING issues

**B2. On planted, the HB6 "tie" and "this matters little" depend on the SPEC's steps grid.** Wording only; no
verdict changes.

The RESULT (section 4.5) says small-dense may be under-tuned, but "For HB6 this matters little". Section 3 and
section 9 answer the SPEC question with "a tie on planted". I tested this (exploratory, added after seeing the
results, same protocol as the RESULT: pick on val with tuning seeds, read test once):
- Steps beyond the grid (`rerun_extra.jsonl`, val, tuning seeds; my 8000-step rows equal the builder's). On
  planted, small-dense val keeps rising: lr 0.01 gives 0.898 / 0.908 / 0.914 at 8000 / 16000 / 32000 steps; lr
  0.03 gives 0.907 / 0.906 / 0.914. On digits10 and global more steps do not help (0.936 -> 0.933; 0.923 -> 0.922).
- Rival with the extended grid (`extra_rival_out.txt`). The val pick moves to lr 0.01 / 32000 steps on planted
  (val 0.914, vs 0.907 for the recorded pick). On final seeds its test is 0.922 (0.923 at +1000 steps).
  +ft (R 1000) minus this rival: **-1.6 [-2.5, -0.8] 2/10 (FAILS)**; at the picked steps -1.5 [-2.4, -0.7].
  On global the pick moves to 16000 steps and the result is unchanged (-0.9 FAILS). On digits10 the pick does not
  move (+4.0 WORKS).
- The +ft arm does not catch up with longer tuning (`extra_ftlong_out.txt`, val, tuning seeds). On planted, val
  falls as R grows: 0.908 / 0.906 / 0.895 at R 1000 / 4000 / 16000 (lr 0.001). The same on global. On digits10,
  R 16000 adds almost nothing (test 0.958; +3.9 WORKS against the recorded rival).
- Compute does not excuse the rival. 33000 steps of the width-12 net take about 828 x 33000 = 27M
  multiply-adds per example, against 17728 x 4000 = 71M for the base net alone.

Needed fix:
1. Section 4.5: limit "For HB6 this matters little" to digits10 and global. Add that on planted the rival was
   step-limited: with the steps picked on val from a longer grid it beats +ft by -1.6 [-2.5, -0.8] 2/10
   (reviewer's exploratory check), and longer recovery tuning does not help +ft.
2. Sections 3 and 9 (answer to the SPEC question): "a tie on planted" holds only on the SPEC's steps grid. Say
   so, and say that against a longer-trained rival the answer on planted is no.
3. The pre-registered HB6 verdicts stay WORKS / UNCLEAR / FAILS.

## 6. Non-blocking issues and wording fixes

1. HB6 discussion: add that against small-dense-q8 (same weight bytes, int8 weights) the digits10 +ft arm only
   ties: +0.3 [-0.6, +1.2] 6/10 (UNCLEAR). It is in the 4.6 rival table but not in the text.
2. Section 4.6, "a rival that is unusually good at 8250 steps, 0.917": planted small-dense reaches 0.922 test with
   more steps. Say "better than at 8000 and 9000 steps" instead of "unusually good".
3. Section 3, HB5 "about 3.8 x the rank": the observed rank ratios at beta 0.05 are 3.70 / 3.66 / 3.85 (cost ratio
   512/136 = 3.76). "About 3.7 x" is closer; this is a nit.
4. Section 8 says both trained arms "may be under-tuned". With B2's numbers this can be stated plainly for planted.
5. The docstring of `code/e7b_lib.py` still says "|u| ~ 1e2, |v| ~ 1e-3". Leave it: editing it would change the
   code identity of recorded runs. The RESULT text is already correct.

## 7. Verdicts

All 18 primary verdicts confirmed:
- HB1 WORKS / WORKS / UNCLEAR; HB2 and HB3 WORKS on all three tasks; HB4 UNCLEAR on all three tasks;
- HB5 WORKS on all three tasks; HB6 WORKS (digits10) / UNCLEAR (planted) / FAILS (global).

The secondary and exploratory marks in sections 4.1-4.7 are confirmed too. HB6 on digits10 is robust: more
small-dense steps, longer tuning and dropping seed 1 (+2.6 [+1.5, +3.5] 8/9) all keep it WORKS. Only the planted
reading of HB6 (B2) needs new wording.
