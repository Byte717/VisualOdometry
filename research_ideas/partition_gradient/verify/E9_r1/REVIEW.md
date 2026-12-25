# Review of E9, round 1 (`RESULT_E9.md` against `SPEC_E9.md`)

2026-12-24. Independent reviewer. CPU only, 1 thread, `nice -n 15`, `~/.venvs/orin/bin/python`. No downloads. At most
2 of my processes at a time. I wrote only inside `verify/E9_r1/`. I did not edit any builder file.

## Bottom line

The RESULT is right. Every number I checked matches the records. Every verdict follows the pre-registered marks.
I found no bug and no blocking issue. Reruns from scratch with my own code match the records bit for bit.
I list four small wording fixes and three caveats worth one sentence each.

Pre-registered verdicts (all-bytes, beta 0.05, test, final seeds 0-9), all confirmed:

| hypothesis | digits10 | planted | global |
|---|---|---|---|
| HE9 | +0.2 [-0.5, +0.9] 5/10 UNCLEAR | -5.2 [-6.6, -3.8] 0/10 FAILS, HURTS | -1.2 [-2.3, -0.3] 2/10 FAILS, HURTS |
| HE10 | -0.0 [-0.1, +0.0] 0/10 FAILS | +1.2 [-1.0, +3.1] 7/10 UNCLEAR | -1.6 [-2.1, -0.9] 1/10 FAILS, HURTS |
| HE11 | +1.6 [+0.8, +2.1] 9/10 WORKS | +0.0 FAILS (same pick) | +0.0 FAILS (same pick) |

3 of 9 predictions met (HE9 planted and global, HE10 global), as the RESULT says.

## 1. What I reproduced

**Recompute from the JSONL** (`recompute.py`, output `recompute_out.txt`). My own code. It imports nothing of the
builder's except `common.paired_ci`, the protocol's CI.
- 525 checks, 0 mismatches. 392 of them are table cells of the RESULT, parsed from the markdown and compared cell by
  cell: the three primary tables, the 4.1 table (54 marks and CIs), 4.3, 4.4, 4.5, the section 5 costs table and the
  rival-widths table. The rest are prose numbers, tallies, counts and checks.
- Row counts (13457 in all, 0 error rows), the code identity `fcf6a825e529f3e3` (my own sha256 of the current files),
  kinds, timestamps.
- Every one of the 8424 arm rows: bytes recomputed from its ranks with my own formulas in both accountings. Budget,
  seed bytes (0 for `W-q`, 8 otherwise), fp32 biases (1320 / 1284), one rank byte per layer, b-bit components. 0
  mismatches, 0 rows over budget. Greedy is maximal in every row (no further component of any layer fits in the
  leftover). Leftover mean 29.7 / 29.8, max 90 / 128, as stated.
- Rival widths and bytes for all 36 (task, beta, accounting, kind) cells, all 72 pick rows and all 520 final rows.
  Weights-accounting widths equal E7b's (18/18).
- a_T from my own recurrence for all 156 nets and all 8424 arm rows: equal. `seedA-q` at lambda 0 equals `seed-q` at
  lambda 0 in every row.
- Every pick re-made from the tuning rows with my own implementation of the SPEC's rule (counts, then smaller lambda,
  then fewer mean bytes, then SPEC order): 108/108 compression picks and 72/72 rival picks agree, including the
  runner-up and the near-tie flag. A float-mean rule would change no compression pick.
- Exact count ties decided by the tie rule: 6 compression picks, 0 rival picks. One of them is the primary digits10
  pick (`W-q` vs `seedA-q` at 1e-2, b 4, 1047 answers each, 4194 vs 4202 bytes). The RESULT discloses it.
- Near ties: 12/108 and 17/72. Near-tie runner-ups change the mark word in 5 readings in 4 cells, none in the primary
  cell. As stated.
- Built-in checks redone directly against the reference records, not through the builder's flags: check 1 270/270
  final rows (60/60 required) and 81/81 tuning rows; check 2 120/120 (E8a test), 120/120 (E7a test), 120/120 and 36/36
  (E8a val); check 4 60/60 final rows and 486/486 tuning rows.
- Picks were written before any final-seed row, in file order and by timestamp (compression picks 17:02:57, first
  final row 17:02:59; rival tuning ends 17:16:31, picks 17:16:51, first final rival row 17:16:53). Test was not used
  for any choice.
- The figure's CSV (72 rows): mean and sd equal the records.
- `e9_test_bytes.py` rerun: 119/119 PASS, log identical. `e9_analyze.py` rerun (no `--figure`): output identical to
  `logs/e9_analyze.log` except the figure line.

**Reruns from scratch** (`rerun.py`). My own reimplementation. From `common.py` I use only the data, `MLP`, `Batches`,
`loss_fn` and `evaluate`. My training loop records the K-FAC moments with `retain_grad` on each layer output, not
with hooks. I wrote my own sqrt, whitened SVD, greedy, balanced factors, b-bit quantiser, refit, byte functions, a_T
recurrence, rival loop and int8 row quantiser. `W-q` never touches W_0 in my code.

| sample | rows | bit-identical |
|---|---|---|
| final seeds 0 and 7, all 3 tasks x 4 lambdas: dense net (val, test) and all 54 arm rows each (3 arms x 3 b x 3 betas x 2 accountings; ranks, bytes, val, test) | 1320 | 1320 |
| tuning seed 101, all 3 tasks x 4 lambdas: dense val and all 54 arm rows each | 660 | 660 |
| rivals, final seeds: every primary rival pick (HE9 on all tasks, HE11 lambda-0 pick) at seeds 0 and 7, one near-tie runner-up, and two collapsing lr-0.1 picks (one collapsed and one normal seed each) | 13 | 13 |
| rivals, tuning seeds: 6 runs at 2000 / 4000 / 8000 steps (fp32 and int8), lambda 0 to 3e-2 | 18 | 18 |

2011 of 2011 rerun rows match bit for bit. The collapses of the lr-0.1 rivals reproduce exactly (digits10 w 33
seed 0: test 0.103; global w 23 seed 1: test 0.502).

## 2. Mismatches

None beyond rounding. 0 of 525 recompute checks, 0 of 144 figure values, 0 of 2011 rerun rows.

## 3. Blocking issues

None.

## 4. Implementation against the SPEC

- **All-bytes accounting.** Correct in every arm: fp32 biases of the 5 x 64 net, 8 seed bytes only for `seed-q` and
  `seedA-q`, one byte per layer for r_l, b-bit components at ceil(m b / 8) + ceil(n b / 8) + 8. Rivals count weights
  (fp32, or int8 + 4 bytes per row) plus fp32 biases. Widths are the largest equal widths that fit.
- **`W-q` stores no seed.** Its base is zero in the code and in my rerun, and its bytes carry no seed.
- **`seedA-q` uses the right a_T.** The recipe's eta and T with mu 0.9 and the net's lambda. My recurrence gives the
  same values (digits10 0.301 / 4.4e-6 / 6.0e-18; global 0.134 / 2.2e-10 / 4.5e-46).
- **Refit.** Applied in every arm and configuration, with the arm's own target (W, W - W_0, W - a_T W_0). My
  reimplementation refits every arm the same way and matches bit for bit.
- **Picks.** Made on val of tuning seeds 100-102 only, with the SPEC's tie order. D1 (integer counts) and D2 (mean
  bytes) are faithful readings. The one byte-decided primary pick has the same ranks as the alternative.
- **Pairing.** HE9-HE11 pair by final seed. Both sides use the same data split `C.TASKS[task](s)`.
- **Marks and predictions.** Recomputed from exact CIs for all 54 (cell, hypothesis) readings. All match.
  "FAILS, HURTS" counts as FAILS for predictions (D6), as in E8b.
- **Deviations D1-D10.** Each matches the code. None changes a verdict.

## 5. Confound probes (exploratory, after the results; no pre-registered verdict can change)

- **Both digits10 near ties at once.** HE9 with both runner-ups (`seedA-q` 1e-2 b 4 vs `small-q8` 2000 steps):
  -0.03 [-0.83, +0.75] 7/10, UNCLEAR. With one runner-up each: +0.14 and +0.00, UNCLEAR. The digits10 tie is robust
  to the near ties (`extra.py records`).
- **Rival grid edges on digits10.** The primary rival (`small-q8` w 20, lr 0.01, 4000 steps, lambda 1e-2) sits at the
  grid's lowest lr. On tuning seeds (val only), lr 0.003 and up to 16000 steps, at every lambda, for `small-q8` w 20 and
  `small` w 9: no configuration beats the pick's 1048 val answers (best probe 1043 at 16000 steps). The rival is not
  under-tuned on these axes (`extra.py rival`, `extra_rival.jsonl`). Nesting with decay on also checks out (digits10 w
  20, lr 0.01, lambda 1e-2, seed 100: separate 2000-step run equals the nested evaluation).
- **Finer decay grid for compression.** On tuning seeds (all-bytes, 0.05): digits10 at 3e-3 and 5e-3; planted and
  global at 1e-4 and 3e-4 (`extra.py comp`, `extra2.py`).
  - digits10: (5e-3, `W-q`, b 4) has 1049 val answers against the pick's 1047. On final seeds, test 0.970 (pick
    0.969). HE9 with it: +0.22 [-0.42, +0.89] 4/10, still UNCLEAR.
  - planted: (3e-4, `seed-q`, b 4) has 7805 against 7800. Test 0.853. HE9 with it: -6.0 [-7.7, -4.3], still FAILS, HURTS.
  - global: no extra decay beats the pick (lambda 0, `W-q`, b 8).
- **Bias bytes.** At beta 0.05 the compression arms spend 31% (digits10, 1320 of 4224) and 36% (planted and global,
  1284 of 3545) of the budget on fp32 biases. The picked rivals spend 10% (440) and 6% (224). The weights accounting
  counts no biases on either side. There, HE9 has the same mark words: digits10 UNCLEAR (+0.5 [-0.2, +1.2]), planted
  and global FAILS, HURTS. So the verdicts do not hinge on the fp32-bias convention.
- **Collapsed nets.** No compression pick uses a collapsing decay (planted 3e-2, global 1e-2 and 3e-2). The primary
  rivals have no collapsed seeds. Collapses affect only the secondary all-bytes 0.1 digits10 cell (HE9 WORKS, HE11
  HURTS) and the descriptive `small-q8` entries, as the RESULT says.

## 6. Non-blocking issues and suggested wording fixes

1. **Section 4.5, "Planted and global at 3e-2 are near chance for every arm."** Wrong for planted. Mean test at 3e-2:
   `W-q` 0.669 and `seedA-q` 0.669 (the dense net: 0.668). 6 of 10 seeds are at 0.67-0.86; 4 are collapsed (seeds 2,
   6, 7, 9, test 0.50-0.60), as in the dense net. Only
   `seed-q` is near chance (0.511). Global is near chance for every arm (0.499-0.501). Suggested: "At 3e-2, global is
   at chance for every arm. On planted, `seed-q` is at chance (0.511), while `W-q` and `seedA-q` (0.669) equal the
   dense net (0.668, 4 of 10 seeds collapsed)."
2. **Section 4.5, "seedA-q matches W-q."** True at 1e-2 and 3e-2. At 1e-3 (a_T about 0.3 on digits10 and planted)
   `seedA-q` is above `W-q`: digits10 0.961 vs 0.947, planted 0.870 vs 0.867. Suggested: "seedA-q matches W-q where
   a_T is tiny (1e-2, 3e-2) and is above it at 1e-3 on digits10 (+1.4 points)."
3. **Section 4.1, last near-tie bullet.** "FAILS ... becomes WORKS (+0.5) or FAILS, HURTS (-0.5)." The second reading
   keeps the FAILS word, so only side A changes the word. The count (5 readings in 4 cells) is right. Suggested: "...
   becomes WORKS (+0.5) with side A's runner-up; side B's runner-up gives FAILS, HURTS (-0.5), the same word."
4. **Wall clock.** Section 1 says 17:00-17:21; section 8 says "about 25 minutes". The records span 17:00:59 to
   17:21:21, about 20 minutes. Suggested: "about 20 minutes".

Caveats worth one sentence each (not errors):

5. **The digits10 rival is at the lowest lr (0.01).** Section 4.2 and section 8 list only the steps-grid edge. My
   probe shows that lr 0.003 and 16000 steps do not help it on val (section 5 above). This can be added as the
   reviewer's exploratory check.
6. **Asymmetric search.** The SPEC fixes the base nets at the recipe's lr and steps. Only decay, arm and b are
   searched (36 configurations). The rival searches lr, steps, decay and kind (72). This is by design. The conclusion
   reads "post-hoc compression of a recipe-trained 5 x 64 net with decay searched", not "any compression pipeline".
   A finer decay grid does not change HE9 (section 5 above).
7. **The near-tie bound of 0.1 points** is the builder's reporting device, not in the SPEC. It is applied
   consistently. On digits10 it means one val answer.

## 7. Files (all in `verify/E9_r1/`)

- `recompute.py` -> `recompute_out.txt` (525 checks, 0 mismatches, `EXIT 0`).
- `rerun.py` (parts `comp_tune`, `comp_final`, `small`) -> `rerun_comp_tune.jsonl` (660), `rerun_comp_final.jsonl`
  (1320), `rerun_small.jsonl` (31); every row carries `equal`, all true. Logs: `logs/rerun_*.log`, each ends with `EXIT 0`
  and `exit=0`.
- `extra.py` (parts `records`, `rival`, `comp`) -> `extra_rival.jsonl`, `extra_comp.jsonl`; logs
  `logs/extra_records.log`, `logs/extra_rival.log`, `logs/extra_comp.log`.
- `extra2.py` -> `extra2.jsonl`, `logs/extra2.log`.
- `logs/e9_test_bytes_rerun.log`, `logs/e9_analyze_rerun.log` (builder scripts rerun read-only, stdout only).
