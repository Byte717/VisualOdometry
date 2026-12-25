# Review of RESULT_E7c.md, round 2 (after the repair)

Reviewer: independent agent, 2026-12-24. CPU only, `OMP_NUM_THREADS=1 nice -n 15`, `~/.venvs/orin/bin/python`.
I did not edit any builder file. Everything I wrote is in `verify/E7c_r2/`.

## Verdict in one paragraph

The repair is correct. Blocking issue B1 from round 1 is fixed in every place the review named. The new control
arms are built as described. Their numbers match the round-1 reviewer's rows and my own reruns bit for bit. The
repair broke nothing: sections 1-10 of the analysis log are unchanged, and every number in the RESULT matches the
records. All pre-registered verdict words follow the marks. I found no blocking issue. One new exploratory run is
worth adding to the RESULT. The extended-grid gain of `lora-gboth` over the control on global (key finding 8) does
not replicate on fresh seeds 10-19. That strengthens the repaired main conclusion and weakens finding 8.

## 1. What I reproduced (counts)

**Numbers from the records** (`recompute.py`, output `recompute_out.txt`). This is my own script. It loads the
JSONL with `json`, recomputes the 78 picks, and runs its own bootstrap (identical to `common.paired_ci` in 366/366
calls). It parses all 21 markdown tables of the RESULT and compares every numeric cell. It also checks a
hand-typed list of inline numbers from every section, including sections 10.1-10.5.
- 273 cells, **1,616 numbers**, 204 verdict and arm words, and 22 record counts in the commands table.
- **0 mismatches beyond rounding.** My script first flagged three cells. All three came from my script, not the
  RESULT: a cell that prints 789 once for two tasks; "about 10-21 times" (exact 10.5-21.4); and E6f's budget,
  which is 3,304 in `e6f_scratch.jsonl` (E6d's formula gives 3,305; the RESULT quotes E6f, correctly).
- 78/78 picks agree with the recipe and `tune_val` of the final rows. The only ties are warm-proj on digits10 (6
  grid points at val 0.1049, both betas), as stated. No tuning row has a test field.
- `figures/e7c_fill_decomp.csv`: 56/56 rows match.
- Deviation 3 cites a round-1 reviewer number. I recomputed it from `verify/E7c_r1/conf_extra.jsonl`:
  -1.1 [-2.0, -0.1] 2/10, as stated.
- The analysis log: lines 1-578 (sections 1-10) are identical to `logs/superseded/e7c_analyze_r0.log`.
- Code identities match the current files: `e7c_run.py` set 85572ac237c840ea, `e7c_fill.py` set
  54dc79e74079a2d1, `e7c_fresh.py` b2b70cb377b13098, `e7c_sdext.py` 0a4e0147f50ed84b, `e7c_analyze.py` sha256
  eda6c36edff6c969. All 778 repair rows carry 54dc79e74079a2d1, so the fill rule in the docstring was in place
  before the first repair run. Every builder log ends in `EXIT 0`.

**Rerun with the builder's code** (`rerun.py`, `rerun_s0.jsonl`, `rerun_s1.jsonl`). I used seeds the round-1
review did not use. **142/142 rows are identical, bit for bit.** I compared up to 19 fields per row (val, test,
both losses, ranks, stored values, biases, trainable parameters, factor norms, warm-up and projected val,
divergence flag); 1,433 field comparisons in all.
- 69 finals: all 7 primary arms on all 3 tasks at beta 0.1 (seeds 2 and 5) and beta 0.05 (seed 4), plus both
  exploratory arms at beta 0.1 (seed 2). These include 3 diverged digits10 warm-proj runs.
- Repair rows: 24 control-arm finals (both arms, 3 tasks, 2 betas, seeds 1 and 6), 18 fresh-seed rows (6 arms,
  3 tasks, seed 13) and 6 extended-grid finals (16,000 steps, seed 3).
- 2 `e7c_fresh` rows, 2 `e7c_sdext` finals and 4 reference rows.
- 17 tuning evaluations from 8 runs: primary, warm-proj (the diverged lr 0.03 / 8000 run, val 0.508), control
  arms (one diverged at lr 0.1) and two 16,000-step extended-grid runs.
- Structure: in all 109 LoRA-type finals the frozen base is a buffer equal to the seeded init W0. warm-proj is
  included. The only trainable parameters are U, V and the biases, plus the 6 scalars of lora-u-beta.
- One extra row in `rerun_s0.jsonl` carries an `error` field. It is a bug in my script: I applied the LoRA budget
  check to `small-dense-tot`, which matches weights plus biases by design. The builder's `e7c_sdext.py` has no such
  check. I fixed my script and reran that row (`logs/r2_rerun_fix_sdtot.log`): identical.

**Independent reimplementation of the repair arms** (`indep_fill.py`, `indep_fill.jsonl`). I wrote my own
uniform and fill ranks, start statistics without hooks (autograd on the pre-activations), damped square roots
(numpy eigh), whitened SVD (numpy), He-uniform draw, LoRA forward and SGD-with-momentum loop. I used `common.py`
only for data, the seeded init, Batches, the loss and evaluation.
- Fill ranks: 6/6 settings agree, covering all 60 control-arm finals.
- **18/18 finals identical** (val, test and test loss): lora-ufill and lora-ginit-fill on 3 tasks at beta 0.1
  (seeds 0 and 8) and beta 0.05 (seed 8).
- V of lora-ginit-fill and lora-gboth agrees with the builder's to within 1.1e-15 (up to row sign). The greedy
  ranks of lora-gboth agree in 9/9 cases. U = 0 at the start. Rows have norm sqrt(2).

**Structural checks over every record** (`checks.py`, `checks_out.txt`): 2,926 rows, **0 problems**.
- Stored values = sum_l r_l (m_l + n_l), plus 6 for lora-u-beta, and never above the budget. The budget equals
  the small-dense weight values. Biases are 330 or 321.
- lora-galloc and lora-gboth have the same ranks for every (task, beta, seed); there are 108 such keys. ginit
  and lora-u use the uniform ranks. The control arms use the fill ranks.
- Tuning rows use seeds 100-102, finals 0-9 and fresh runs 10-19. The fresh rows (200) use the val picks. The
  extended-grid finals (60) use the extended-grid pick. warm-proj's warm-up is 10% of the steps and is counted in
  the total.

In total, 160 rerun rows match the records exactly: 142 with the builder's code and 18 with my own code.

## 2. Round-1 blocking issue B1: fixed

- Section 4, the sentence after the arms 3/4 table, now says the gain comes with budget use. Key findings 2-4,
  the HC1 caveat in section 3, section 9 and the 10.5 tables have been rewritten. The phrase "comes with the
  gradient ranks" now appears only where the RESULT quotes its old wording.
- The control arm `lora-ufill` is the round-1 reviewer's arm. The builder's finals equal the reviewer's 20/20
  and the fresh rows 80/80. I checked both in `recompute.py`.
- The repaired numbers are right: on global, lora-ufill - lora-u is +3.7 [+3.0, +4.4] WORKS and lora-gboth -
  lora-ufill is -1.2 [-2.0, -0.4] FAILS. On planted they are +0.8 [+0.1, +1.3] WORKS and +0.4 [-0.7, +1.3]
  UNCLEAR. lora-galloc - lora-ufill is +0.2, +0.1 and -0.1, all UNCLEAR.
- Every round-1 non-blocking point is handled as the 10.1 table says. The `e7c_run.py` docstring still gives the
  wrong factor norms. That is disclosed and keeps the code identity valid.
- No pre-registered verdict changed. None should have: the verdicts come from the same records.

## 3. Implementation against the SPEC (checked again)

- **Budgets:** equal across arms and counted as the SPEC says; see the structural checks above. The 8-byte seed is
  outside the budget. The RESULT discloses this; it is 0.2% at digits10 beta 0.05 and changes no verdict.
- **ginit / gboth:** V rows are q_k^T A^-1 from the top right singular vectors of B G A, rescaled to norm sqrt(2).
  U = 0 at the start. My code reproduces this independently, and the trained finals are identical.
- **Start statistics:** 50 batches of the separate stream `Batches(n, 64, 3000 + s)` with no update. The SPEC asks
  for the training stream; the RESULT lists this as deviation 1. My hook-free statistics give the same V.
- **warm-proj:** only the seed and the factors are stored, plus biases as in every arm. The base is the seeded W0
  in every rerun.
- **Selection:** every pick uses val on tuning seeds 100-102. The control-arm and extended-grid picks do too. Test
  is read once per (arm, seed) in the primary tables.
- **small-dense = E7b:** 162/162 tuning evaluations and 60/60 finals are identical.
- **Verdict words:** all follow the marks. The borderline cells keep their marks in 200/200 bootstrap seeds
  (`boot_stability_out.txt`). The exception is fresh-seed planted lora-gboth - lora-ufill: UNCLEAR in 190/200 and
  WORKS in 10/200. The RESULT reports it as UNCLEAR with a CI lower bound of -0.0, which is fair.

## 4. BLOCKING issues

None.

## 5. Non-blocking issues and suggested wording

1. **The extended-grid gain on global does not replicate on fresh seeds** (new exploratory runs,
   `conf_ext_fresh.py`, `conf_ext_fresh.jsonl`, `conf_ext_fresh_out.txt`). I ran the extended-grid picks on
   seeds 10-19, which took no part in any pick. That is 60 new runs for the 6 cells whose pick changed; the other
   cells reuse the builder's fresh rows at the same recipe. On global:
   - lora-gboth - lora-ufill: **-0.0 [-0.4, +0.3] 3/10 FAILS**. On seeds 0-9 it was +1.0 [+0.2, +1.7] WORKS.
   - The directions alone (lora-ginit-fill - lora-ufill): +0.2 [-0.3, +0.8] UNCLEAR. On seeds 0-9 it was +1.3 WORKS.
   - HC1 is +2.1 [+1.1, +3.0] WORKS and lora-ufill - lora-u is +2.1 [+1.2, +3.0] WORKS. So on fresh seeds the
     control matches the whole HC1 gain under the extended grid too.
   - Pooled over seeds 0-19 (extended grid): lora-gboth - lora-ufill is +0.5 [+0.0, +1.0] UNCLEAR, and the
     directions are +0.8 [+0.3, +1.2] WORKS. On the pre-registered grid they are -1.0 and -1.3, both FAILS
     (`pooled_out.txt`). So the sign of the direction effect still depends on the grid, but the effect is smaller
     than the seeds 0-9 numbers suggest.
   - On planted, under the extended grid on seeds 10-19, every difference is UNCLEAR. HC1 is +1.0 [-0.1, +2.0]
     and lora-gboth - lora-ufill is +0.8 [-0.0, +1.6].
   Suggested addition to key finding 8 and section 10.4: "On fresh seeds 10-19 with the extended-grid picks
   (review round 2), lora-gboth - lora-ufill on global is -0.0 [-0.4, +0.3] FAILS and the directions add
   +0.2 UNCLEAR, while lora-ufill - lora-u is +2.1 WORKS. The +1.0 over the control did not replicate."
2. **"Budget use explains all of the global HC1 gain"** (section 3 caveat, 10.2 summary, 10.5 table) is true on
   the pre-registered grid. On seeds 0-9 with the extended grid the control explains +3.1 of +4.1. Point 1 shows
   that remainder does not replicate. Suggested wording: "on the pre-registered grid, and on fresh seeds under
   both grids".
3. **Pooled seeds 0-19 support the repaired conclusions** (exploratory, `pooled_out.txt`, pre-registered-grid
   picks). The planted remainder lora-gboth - lora-ufill is +0.6 [-0.1, +1.2] UNCLEAR. At about equal spend the
   gradient ranks (lora-galloc - lora-ufill) are -0.2 FAILS, +0.3 UNCLEAR and -0.1 FAILS. On digits10, lora-ginit
   - lora-u is +0.4 UNCLEAR, while lora-gboth - lora-galloc is +1.1 WORKS. This matches the RESULT's statement
   that only the directions given gradient ranks replicate. These could be added as one line in 10.3.
4. **Line 4 says "Every number below is printed by code/e7c_analyze.py".** Two items are not: the deviation 3
   number and the `lora-ufill3` figures in section 9 (1,685 values, 11 over budget). Both come from the round-1
   review and are labelled as such where they appear, so this is a nit. Suggested: "apart from two reviewer
   numbers, marked where they appear".
5. Nit: "about 10-21 times more" compute. The exact range is 10.5-21.4 (beta 0.1 to beta 0.05).

## 6. Process notes (my own)

- Twice I briefly had 3 of my python processes running instead of at most 2. The first was `pooled.py`, about
  1 s, while the two rerun shards ran. The second was the one-row sdext rerun, about 5 s, while the two
  `conf_ext_fresh.py` shards ran.
- My `rerun.py` bug (the budget check on small-dense-tot) left one `error` row in `rerun_s0.jsonl`. I kept it,
  in line with the append-only rule. The fixed rerun of that row is identical.

## 7. Files

- `recompute.py`, `recompute_out.txt`: recomputation of every RESULT number (0 mismatches).
- `rerun.py`, `rerun_s0.jsonl`, `rerun_s1.jsonl`, `logs/r2_rerun_*.log`: 142 bit-exact reruns with the builder's
  code.
- `indep_fill.py`, `indep_fill.jsonl`, `logs/r2_indep_fill.log`: independent control arms (18/18 identical) and V
  checks.
- `checks.py`, `checks_out.txt`: structural checks over 2,926 rows.
- `conf_ext_fresh.py`, `conf_ext_fresh.jsonl`, `conf_ext_fresh_out.txt`, `logs/r2_conf_ext_fresh_s*.log`:
  extended-grid picks on fresh seeds (point 1).
- `pooled.py`, `pooled_out.txt`: pooled seeds 0-19 (point 3).
- `boot_stability.py`, `boot_stability_out.txt`: marks over 200 bootstrap seeds.
- Every log and output file ends in `EXIT 0`.
