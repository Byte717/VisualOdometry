# REVIEW T4cd, round 2 (independent reviewer, after the round-1 repair)

Reviewed: `RESULT_T4cd.md` (repaired), `code/t4cd_*.py` (including the new `t4cd_r1.py`, `t4cd_r1_pipeline.sh` and the
new repair section of `t4cd_analyze.py`), every `results/t4cd_*.jsonl` record, against `SPEC_T4.md` (T4c, T4d), SPEC.md
section 0 and the round-1 review (`verify/T4cd_r1/REVIEW.md`). Everything I ran is in this folder. Python:
`~/.venvs/orin/bin/python`, CPU, `OMP_NUM_THREADS=1 nice -n 15`. I changed no builder file and wrote nothing outside
`verify/T4cd_r2/`.

## Verdict in one paragraph
Both round-1 blocking issues are fixed correctly. The recorded numbers and marks are unchanged, and the new labels
("not determined by the protocol" for HT15 `mlp` - `add` and for the T4d mark) are right. Every number in the RESULT
matches the records (1,607 checks, 0 mismatches). Every rerun is bit-equal (290 of 290 rows; 140 of them are repair
rows). I ran four more faithful implementations of T4c stage 2. In all of them HT14 WORKS, HT15 `lin` - `add` WORKS and
HT16 FAILS for every variant, so these marks keep their label. HT15 `mlp` - `add` WORKS in three of them and is UNCLEAR
in the fourth, which rounds exactly like the builder's unstacked run; this fits "not determined by the protocol". I
found no blocking issue. Some wording should be sharpened (section 7): the `lin` - `add` label rests on margins of 1
to 3 val answers, the descriptive `mlp` - `lin` row is not "same mark" in every implementation, and the HT16 range
widens.

## 1. What I reproduced (counts)
- **Recompute** (`recompute.py`, `logs/recompute.log`). My own aggregation of the JSONL; only `common.paired_ci` is
  shared. Val counts are recomputed from the stored per-K accuracies; picks use my own tie-rule code (both readings).
  Parameters and MACs come from freshly built modules. **1,607 checks of RESULT numbers, 0 mismatches.** Covered:
  record counts and code identities (all five stored identities equal the current files: `455b2167...`,
  `f3f21093...`, `0c6b8007...`, `a9c93fb6...`, `aba3086c...`), built-in checks, the section 3 picks and marks, tables
  4.1-4.9, costs (section 5), divergences (section 6), deviation 1, every number of section 9 (picks per
  implementation, tie counts, per-recipe deviations, P at the U picks, the marks table, the alternative tie reading,
  U = Ur and S15 = reviewer bit-equality counts, T4d per implementation, `plain_d6`), and the two figure CSV files.
  My first run had 2 mismatches; both were typing errors in my own expected values (fixed; see the log).
- **Bit-for-bit reruns with the builder's code** (`rerun.py`, lanes `laneA.sh`, `laneB.sh`; `compare.py` ->
  `logs/compare.log`): **274 of 274 rows equal in every compared field.**
  - Primary arms, recorded runs: T4c finals of `rep`, `add`, `lin`, `mlp` (40 rows, 10-net stacks); T4d finals of
    `mlp_23_T6`, `plain_d7`, `lin_23_T6` (30 rows).
  - Tuning stage, recorded runs: T4c stage 2 of `add` and `mlp` (60 rows, 15-net stacks).
  - Stacked finals at the U picks: `add` Adam 0.003 / 20,000 and `mlp` Adam 0.003 / 5,000 (20 rows).
  - Repair rows: T4c U finals (7 recipes x seeds 0 and 9, 14 rows), T4c U stage 2 (4 recipes x 3 tuning seeds, 24
    rows), T4c S1 stage 2 (12 rows), T4d S15 `plain_d6` stage 2 and finals (40 rows), T4d U finals (5 configurations x
    seeds 0 and 9, 10 rows), T4d U stage 2 (18 rows), T4d S1 stage 2 (6 rows).
- **K-input check, my own code** (`kswap_check.py`, `logs/kswap_check.log`): 16 saved nets (seeds 0 and 9 of every
  final and shared arm). 928 of 928 fields equal the builder's `t4cd_r1_kswap` rows, and acc(K, K) equals the recorded
  test accuracy for every K. For the 40 final nets, the builder's kswap values that I compared (K' = 3 accuracy at
  K 4-8 and one agreement field) also equal the round-1 reviewer's own kswap rows.
- **SPEC checks** (`spec_checks.py`, `logs/spec_checks.log`): all pass (section 3).

## 2. Mismatches
None beyond rounding.

## 3. Checks against the SPEC and the repair (all passed)
- **T3 reproduction.** The check rows equal T3's recorded rows in val K 1-3 and test K 1-6 for 10 of 10 seeds; my
  rerun of the 40 T4c finals is bit-equal, and round 1 reran the check itself. The strict 10-of-10 version in
  `t4cd_analyze.py` passes.
- **Data.** Val sets exist only for K 1-3 (seed 90,000 + 100 s + K); test sets for K 1-8 (seed 80,000 + 100 s + K).
  I regenerated them for seeds 0 and 101: equal, and the one-hot K bit is where expected. The training stream of a
  seed is the same alone and inside a stack. T4d data regenerate equal.
- **Nothing is chosen with K > 3 or with test.** Stage-2 rows hold no test field (T4c, 360 rows incl. repair) or only
  `test_majority` (T4d, 540 rows). Picks, the near-tie set, the T4d best loop and every implementation's picks use
  val only.
- **Pair and inits.** All 680 T4c loop rows (except T3's `mlp_12` check) and all 460 T4d loop rows use (2, 3); c = 0;
  T = 6 in T4d. Rebuilt modules: `lin` F = 0, `mlp` G2 = 0 and c2 = 0 (G1 He-init, as in T3), `add` alpha = 1 and
  trainable; alpha0 = 1 only for `add`.
- **Picks and tie rule.** My own code gives every recorded pick under both readings. No lr is shared between SGD and
  Adam, so the literal clause "SGD before Adam" never decides; the RESULT now says this.
- **Metrics.** P = mean of acc(K, K) over K 4-6 per seed, paired by seed; HT16 = mean over K 1-3 of acc(K, K + 2) -
  acc(K, K), evaluated with T = K + 2 passes. The verdict words follow the marks.
- **T4d matching.** `plain_d7` has the `mlp` loop's 30,152 parameters exactly; `plain_d25` its 103,424 MACs exactly.
  `plain_d6` (25,992) is the rule's plain-param for `lin` (25,928; 4,096 / 4,160 rounds to 1 layer).
- **Repair implementations are faithful.** U uses `torch.optim` SGD (momentum 0.9, dampening 0) and Adam (defaults),
  the same formulas as `t3_stack.MultiOpt`; the same batches, inits and scoring. U and the reviewer's Ur agree bit for
  bit (106/106, 70/70, 138/138, 50/50); the 26 other rows are diverged SGD 0.1 nets scored differently, which moves
  no pick.

## 4. Round-1 blocking issues: fixed?
- **B1 (HT15 `mlp` - `add`).** Fixed. The mark stays WORKS as recorded, with "not determined by the protocol". All
  numbers check (U picks `add` Adam 0.003 / 20,000 and `mlp` Adam 0.003 / 5,000; -2.25 [-5.52, +0.78] 4/10 with U
  finals, -0.41 [-2.24, +1.39] 5/10 with stacked finals; `lin` - `add` +2.02 to +27.72). The summary, section 3 and
  4.3 say this.
- **B2 (T4d).** Fixed. WORKS as recorded, "not determined by the protocol"; U picks `lin` (8,793 vs 8,660), and
  `lin_23_T6` - `plain_d6` FAILS (-0.35 [-0.97, +0.33] U finals; -0.44 [-0.99, +0.00] stacked). Deviation 6 is
  corrected. All numbers check.
- **Round-1 non-blocking items 1-9:** all applied, and the numbers check (K swap, arm names, 0.28-1.22 range, per-seed
  P of the bimodal `add` recipes, tie-rule reading, "`lin` and `mlp`" in 4.5, "almost all" in section 8, strict check
  (b), per-seed rounding sentence with 6.77 and 13.27).
- **Did the repair break anything?** No. A diff against `logs/RESULT_T4cd_before_r1.md` shows only additions and
  rewording; every old number still checks. The original record files are dated before the repair and their code
  identities equal the current files.

## 5. Extra faithful implementations (mine; trying to break the repaired claims)
All use the builder's data, batches, inits, grid, scoring and tie rule; only the order of float operations differs.
- **S3** (`rerun.py c_s3`): the builder's stacked code with one 3-net stack per recipe (the three tuning seeds).
- **Ug** (`rerun.py c_ug`): U with the loss written as a weighted sum of per-K-group means.
- **Um** (`impl2.py`): unstacked, masked forward over the whole batch (per-example pass count via `torch.where`, as
  in `t3_stack`, but with the frozen module's layers and `torch.optim`). At init it equals U's grouped forward within
  7e-7.
- **Uo** (`impl2.py`): U with the K groups run in the order 3, 2, 1.
- Finals at the Um and Uo picks with their own training (`impl2.py final`, 80 runs). No run in these files has an
  `error` field; the only divergences are SGD 0.1 stage-2 runs.

S3 rounds almost like the recorded runs (114 of 120 stage-2 rows equal to B15). Ug rounds exactly like U (120 of 120
rows equal). So S3 and Ug add no new picks. Um and Uo give new picks (`logs/impl_analyze.log`):

| implementation | `rep` | `add` | `lin` | `mlp` |
|---|---|---|---|---|
| B15 (recorded), S3 | Adam 0.001 / 20,000 | SGD 0.01 / 20,000 | SGD 0.03 / 5,000 | SGD 0.01 / 5,000 |
| S5, S1 | Adam 0.003 / 20,000 | SGD 0.01 / 20,000 | SGD 0.03 / 5,000 | SGD 0.01 / 5,000 |
| U, Ug | SGD 0.01 / 20,000 | Adam 0.003 / 20,000 | SGD 0.03 / 5,000 | Adam 0.003 / 5,000 |
| Um | Adam 0.003 / 20,000 | SGD 0.01 / 20,000 | SGD 0.03 / 5,000 | **Adam 0.003 / 20,000** |
| Uo | SGD 0.01 / 20,000 | **SGD 0.03 / 20,000** | SGD 0.03 / 5,000 | Adam 0.003 / 5,000 |

Marks at these picks (seeds 0-9; stacked finals / the implementation's own finals):

| difference | Um | Uo |
|---|---|---|
| HT14 `add` - `rep` | +47.36 / +48.75 WORKS | +51.93 / +51.31 WORKS |
| HT15 `mlp` - `add` | +29.40 / +28.40 WORKS | +22.47 / +22.06 WORKS |
| HT15 `lin` - `add` | +27.72 / +26.07 WORKS | +26.21 [+12.03, +42.05] / +24.26 [+11.84, +39.24] WORKS |
| HT16 `rep`, `add`, `lin`, `mlp` | FAILS x 4 (-70.54, -61.81, -56.59, -56.32 stacked) | FAILS x 4 (-72.29, **-46.64**, -56.59, -56.43 stacked) |
| `mlp` - `lin` (descriptive) | **+1.68 [+0.50, +2.62] 8/10 / +2.33 [+0.69, +3.84] 7/10 WORKS** | -3.74 / -2.20 FAILS |

Um and Uo are new roundings: each equals U in only 46 of 120 stage-2 rows (val K 1-3).

Reading. Every recorded "determined" mark keeps its mark in all eight implementations (B15, S5, S1, S3, U, Ug, Um,
Uo). HT15 `mlp` - `add` is WORKS in six of them and UNCLEAR in U and Ug (one rounding), so "not determined by the
protocol" stays right. The picks of `rep`, `add` and `mlp` each land on three different recipes; `lin` always lands on
SGD 0.03 / 5,000.

## 6. BLOCKING issues
None found.

## 7. Non-blocking issues and suggested wording
1. **`lin` - `add` "determined by the protocol" rests on 1-3 val answers in U.** It WORKS in all eight
   implementations, but only because `lin` always lands on SGD 0.03 / 5,000, which sits at exactly 18,000 of 18,000.
   The next recipe the tie rule would prefer, SGD 0.01 / 5,000, sits at 17,981 (stacked runs), 17,997 (U), 17,999
   (Um) and 17,989 (Uo). If it reached 18,000, both tie readings would pick it. With `add` at U's pick, `lin` SGD 0.01
   / 5,000 - `add` Adam 0.003 / 20,000 is -16.05 [-18.55, -13.82] 0/10 FAILS (stacked finals of 4.3). In U, if SGD
   0.03 / 5,000 lost one answer, `lin` would move to Adam 0.001 / 20,000 (at 18,000 in U), and `lin` Adam 0.001 /
   20,000 - `add` Adam 0.003 / 20,000 is -4.93 [-6.92, -2.89] FAILS. So in U the `lin` pick is 1 to 3 val answers from
   a FAILS. No implementation I ran lands there, so this is not a verified flip. Suggested wording for the summary and
   section 3: "`lin` - `add` WORKS in every implementation tried (eight, four of them the reviewer's). In the unstacked
   run its pick is 1-3 val answers from recipes where it FAILS, so it is more robust than `mlp` - `add` in the runs
   made, not proven robust."
2. **Descriptive `mlp` - `lin` is not "same mark" in every implementation.** The 9.2 table gives "same mark" (FAILS).
   Um picks `mlp` Adam 0.003 / 20,000 (P 98.46%), and there `mlp` - `lin` is +1.68 [+0.50, +2.62] 8/10 WORKS
   (stacked) and +2.33 [+0.69, +3.84] 7/10 WORKS (Um finals). This agrees with the RESULT's own 4.3 reading ("the
   order between `lin` and `mlp` is not determined by the protocol"). Suggest "no (WORKS in the reviewer's Um)" in that
   cell.
3. **Ranges widen.** HT16 is FAILS everywhere, but at Uo's `add` pick (SGD 0.03 / 20,000, the bimodal recipe) the
   `add` drop is -46.64 (stacked) / -47.45 (Uo finals). Section 3 says "mean d -56.41 to -72.29" across
   implementations; with Uo this is -46.64 to -72.29. Uo also gives a third `add` pick and Um a third `mlp` pick (not
   only "could land", section 9.6). HT14 (+47.36 to +74.80) and `lin` - `add` (+2.02 to +27.72) ranges still hold.
4. **The implementations are not independent in rounding.** S5, S1 and S3 reproduce most B15 stage-2 rows (val K 1-3
   equal in 102, 85 and 114 of 120 rows), and the reviewer's Ur, my Ug and the builder's U are one rounding. "Every
   faithful implementation I checked" therefore covers about two rounding families in the builder's set. Worth one
   sentence.
5. **Timing of the determinacy rule.** "Rule fixed in `code/t4cd_r1.py` before its runs" is true, but it was written
   after the round-1 review had already shown which marks flip. Say "fixed after review round 1, before the repair
   runs".
6. **Summary T4d sentence** "The `mlp` loop beats `plain_d7` in both implementations (+1.41 stacked, +2.03 unstacked)":
   both numbers are at the recorded recipes; U's own `mlp` pick is Adam 0.001 / 20,000 (not run). Add "at the
   recorded recipes".

## 8. Process notes (mine)
- Lanes A-J ran one training process each, at most two lanes at a time; all exit 0 (`logs/lane*.log`); no `error`
  rows in any of my records.
- Four times I edited one of my own scripts with a short system `python3` text-replacement command (well under a
  second, no training) while two training lanes ran. So for those moments I had 3 Python processes. Every other
  Python command ran with at most one lane active.
- `rerun.py` mode `c_s3f` exists but was not used.

## 9. Files (this folder)
- Recompute: `recompute.py` -> `logs/recompute.log`. SPEC checks: `spec_checks.py` -> `logs/spec_checks.log`.
- Bit-for-bit reruns: `rerun.py`, `vrec.py`, `laneA.sh`, `laneB.sh`, `rerun_*.jsonl`; `compare.py` -> `logs/compare.log`.
- K-input check: `kswap_check.py` -> `kswap_check.jsonl`, `logs/kswap_check.log`.
- Extra implementations: `rerun.py` (S3, Ug), `impl2.py` (Um, Uo), `laneC.sh`-`laneJ.sh`, `impl_c_{s3,ug,um,uo}.jsonl`;
  `impl_analyze.py` -> `logs/impl_analyze.log`.
