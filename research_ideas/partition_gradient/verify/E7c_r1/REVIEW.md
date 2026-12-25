# Review of RESULT_E7c.md, round 1

Reviewer: independent agent, 2026-12-24. CPU only, `OMP_NUM_THREADS=1 nice -n 15`, `~/.venvs/orin/bin/python`.
At most 2 of my python processes ran at a time. I did not edit any builder file. Everything I wrote is in
`verify/E7c_r1/`.

## Verdict in one paragraph

The pre-registered verdicts are right. Every number I checked matches the records. My reruns match the
records bit for bit. The code follows the SPEC, apart from the deviations the RESULT lists. There is one
blocking issue. It is about a stated conclusion, not a verdict. On planted and global, the RESULT says the
HC1 gain "comes with the gradient ranks". A control arm with random directions and no gradient information
gets the same gain once it spends the same share of the budget. So on global the gain is explained by budget
use. On planted most of it is, and the rest is UNCLEAR. HC1 stays WORKS on all three tasks, because HC1 is
defined as `lora-gboth - lora-u`.

## 1. What I reproduced

**Numbers from the records** (`recompute.py`, output in `recompute_out.txt`). It is my own script. It loads
the JSONL, recomputes the picks, runs its own bootstrap, and compares with the RESULT values, which I typed
in by hand. It covers 177 items: every table and every inline number in sections 0-7. That is 749 numbers
(means, CI bounds, win counts, ranks, counts and budgets), not counting the "/10" denominators.
**0 mismatches beyond rounding.**
- All 72 picks (task, beta, arm) recomputed from the tuning rows agree with the recipes and `tune_val` of
  the final rows. The only ties are warm-proj on digits10 (6 tied grid points at val 0.1049), as stated.
- All 1,890 tuning rows have no test field. There are no duplicate keys. The 16 error rows are exactly the
  diverged lr 0.1 warm-ups (seed 102, digits10 and planted).
- My own check of small-dense against E7b (`results/e7b_small.jsonl`) gives 162/162 tuning evaluations and
  60/60 finals identical. The reference rows also match E6c (60/60) and E6d (60/60).
- Every verdict word follows the marks. The borderline cells are stable across 200 bootstrap seeds:
  HC1 planted (lower bound +0.14) is above 0 in 200/200, and HC3 planted (lower bound -0.03) is above 0 in 0/200.

**Rerun with the builder's code** (`rerun_builder.py`, `rerun_builder.jsonl`). **128/128 rows identical, bit
for bit** (val, test, losses, ranks, stored values, factor norms):
- 95 E7c finals: every primary arm on every task at both betas, 2 seeds each (seeds 0 and 7 at beta 0.1,
  seeds 3 and 9 at beta 0.05). It adds the special cases (diverged lora-u seed 6 and lora-ginit seed 5 at
  digits10 beta 0.05, the one non-diverged digits10 warm-proj seed 9, and two collapsed lora-u-beta runs)
  and both exploratory arms on every task.
- 17 tuning evaluations, including one diverged-warm-up error row (same error text) and a warm-proj row
  with its factor norms.
- 12 reference rows, 2 fresh-seed rows and 2 small-dense-ext/tot finals.
- Structural checks on these runs: the base of every LoRA-type arm, warm-proj included, equals the seeded
  init W0. It is a buffer, not a parameter. The only trainable parameters are U, V and biases (plus the
  betas for lora-u-beta). Arms 1-5 start exactly at W0. The V rows of ginit and gboth have norm sqrt(2).
  The rms row norm of the He-uniform V is 1.407, so the two inits have the same scale.

**Independent reimplementation** (`indep.py`, `indep.jsonl`). I wrote it from the SPEC text and used
`common.py` only for the data, the MLP init, Batches, the loss and evaluation. It has its own start
statistics without hooks, scipy `sqrtm`, a priority-queue greedy allocator, its own LoRA forward and SGD
loop, and its own warm-up with moment recording. **39/39 finals have identical val, test, ranks and stored
values.** These are all six LoRA-type primary arms x 3 tasks x seeds 0 and 7 at beta 0.1, plus 3 rows at
beta 0.05. The intermediate objects also match: G is identical, B G A agrees to 1e-14 relative, V agrees
to 3e-8 up to sign (float32 level), and the warm-proj factor norms are identical.

**Confound runs** (`conf_budget.py`) reproduced another 96 builder tuning evaluations and 40 builder finals
bit for bit (lora-u and lora-gboth on planted and global).

In total, 303 rerun rows match the records exactly.

## 2. Implementation against the SPEC (checked)

- Budgets. Each LoRA arm stores at most the small-dense weight values (0 rows over budget). Values are
  counted per SPEC as r(m + n), plus 6 for lora-u-beta. Biases are not counted.
- ginit and gboth. V rows are q_k^T A^-1, where q_k are the top right singular vectors of B G A, with
  A = S_h^1/2 and B = S_g^1/2 (damped). Rows are rescaled to sqrt(2), and U = 0. The ranks of galloc and
  gboth are identical in every seed, and so are the ranks of ginit and lora-u.
- Start statistics. They use 50 batches of the separate stream `Batches(n, 64, 3000 + s)` from training
  data, with no update (asserted in the code, and confirmed by my hook-free version).
- warm-proj. The product U V equals B^-1 [B dW A]_r A^-1, with the warm-up's own moments and greedy ranks.
  The base is reset to W0. Only the seed and the factors are stored (biases in full, as in every arm).
- Selection. Every pick uses val on tuning seeds 100-102 only. Test is read once per (arm, seed) in the
  primary tables.
- Deviation 3 (E7b's grid for small-dense) changes no verdict. On the LoRA grid (lr 0.003-0.1 x
  4000/8000 steps, from the builder's small-dense-ext tuning rows), small-dense picks the same recipe in
  5 of 6 cells. On digits10 at beta 0.1 it picks lr 0.03 / 4000 instead of 2000. I ran those finals
  (`conf_extra.py sd`): HC2 on digits10 is still FAILS, -1.1 [-2.0, -0.1] 2/10.

## 3. BLOCKING issues

**B1. On planted and global, the HC1 gain is explained by budget use, not by the gradient ranks.**

The RESULT flags the confound ("part of the gain may come from using more of the budget; this was not
separated"). It then still concludes, in section 4 and in key finding 3: "on planted and global it comes
with the gradient ranks (lora-galloc WORKS, lora-ginit not)". I tested this directly (`conf_budget.py`,
exploratory). I added two arms with random He-uniform V, U = 0 and no gradient information, tuned on val
with the same LoRA grid and tuning seeds, and ran finals on seeds 0-9 at beta 0.1:
- `lora-ufill`: ranks [2, 3, 3, 3, 2, 1], 1,641 values. This equals the greedy arms' maximum and is within
  budget. It is the round-robin fill of lora-u's leftover.
- `lora-ufill3`: uniform rank 3 on the hidden layers, [1, 3, 3, 3, 3, 1], 1,685 values. This is 11 values
  over budget, which favours it.

Paired differences, test points (pre-registered grid):

| difference | planted | global |
|---|---|---|
| lora-gboth - lora-u (HC1, reproduced) | +1.1 [+0.1, +2.1] 7/10 WORKS | +2.5 [+1.5, +3.6] 10/10 WORKS |
| lora-ufill - lora-u (budget only) | +0.8 [+0.1, +1.3] 8/10 WORKS | +3.7 [+3.0, +4.4] 10/10 WORKS |
| lora-ufill3 - lora-u (budget only) | +0.3 [-0.8, +1.4] 6/10 UNCLEAR | +2.5 [+1.5, +3.6] 9/10 WORKS |
| lora-galloc - lora-ufill (gradient ranks at equal budget) | +0.1 [-0.6, +0.8] 5/10 UNCLEAR | -0.1 [-0.7, +0.5] 6/10 UNCLEAR |
| lora-gboth - lora-ufill | +0.4 [-0.7, +1.3] 8/10 UNCLEAR | **-1.2 [-2.0, -0.4] 2/10 FAILS** |
| lora-gboth - lora-ufill3 | +0.8 [-0.5, +2.0] 8/10 UNCLEAR | -0.0 [-0.7, +0.7] 5/10 UNCLEAR |

Mean test: planted lora-u 0.877, ufill 0.885, ufill3 0.881, galloc 0.885, gboth 0.889. Global lora-u 0.822,
ufill 0.860, ufill3 0.847, galloc 0.859, gboth 0.847.

On fresh seeds 10-19 (`conf_extra.py fresh`, picked recipes) the pattern repeats. On global, gboth - ufill is
-0.7 [-1.3, -0.1] FAILS and ufill - u is +3.7 [+2.5, +4.7] WORKS. On planted, gboth - ufill is
+0.8 [-0.0, +1.6] UNCLEAR.

What this changes:
- Global. lora-galloc's +3.7 over lora-u equals ufill's +3.7. Both fill arms match or beat lora-gboth.
  Budget use explains all of the global HC1 gain.
- Planted. The fill arms recover 0.3-0.8 of the 1.1 points. What is left is UNCLEAR on both seed sets.
- "Comes with the gradient ranks" is not supported on either task.
- The HC1 verdict words do not change. The digits10 conclusion (gain with the gradient directions) is not
  affected, because lora-u spends 99% of the budget there and lora-gboth spends less.

Fairness note, to be reported with this. With an extended grid (lr 0.001-0.1 x steps up to 16,000;
lr 0.1 only up to 8,000), lora-gboth on global picks 16,000 steps and beats both fill arms:
+1.0 [+0.2, +1.7] (ufill) and +1.0 [+0.5, +1.4] (ufill3). So with longer training the gradient choice may add
about 1 point on global. This is exploratory and was chosen after the builder's results were known.

## 4. Non-blocking issues

1. **HC1 on digits10 did not replicate cleanly on fresh seeds** (exploratory, seeds 10-19, picked recipes):
   +0.6 [-0.2, +1.3] 6/10 UNCLEAR (lora-u 0.943, lora-gboth 0.949). Planted gave +2.3 [+0.6, +4.3] WORKS and
   global +2.9 [+2.1, +3.8] WORKS (both budget-confounded, see B1). The seed 0-9 verdict stands. The
   digits10 "gradient directions" conclusion rests on one seed set.
2. **The HC2 WORKS recipe sits next to divergence.** On global at beta 0.1, warm-proj picked lr 0.03 /
   4000 steps. The same lr with 8000 steps diverged in 2 of 3 tuning seeds (val 0.508 and 0.495). No final
   at 4000 steps diverged (20/20, seeds 0-19). Across all warm-proj tuning runs on global, lr 0.03
   diverged 3/12 and lr 0.1 7/12. This belongs with the GPU-plan caveats.
3. **The SPEC's GPU rule.** The SPEC says that if HC2 WORKS anywhere, "that setting is the one worth a GPU
   plan". The RESULT concludes that it "does not yet justify a GPU plan". That judgment rests on
   exploratory evidence (fresh seeds, the balanced split, point 2 above). The RESULT should say plainly
   that this departs from the SPEC's pre-stated consequence and that the owner decides.
4. **The seed's 8 bytes are not in the budget.** At digits10 beta 0.05, warm-proj stores exactly 990 values
   in 10/10 seeds, galloc and gboth in 5/10, and the reference in 9/10. Adding the 8-byte seed gives
   3,968 bytes against small-dense's 3,960 weight bytes (0.2% more). The RESULT discloses the 8 bytes
   (section 5). The excess favours the LoRA arms, which lose there anyway. No verdict changes.
5. **The budget confound also exists at beta 0.05.** lora-u spends only 714 of 990 values (72%) on digits10
   and 661 of 828 (80%) on planted and global, while galloc and gboth spend 789-990. The secondary
   `lora-galloc - lora-u` and `lora-gboth - lora-u` rows at beta 0.05 carry the same caveat. (The digits10
   beta 0.05 WORKS does not rest only on the diverged lora-u seed 6: without it, gboth - u is
   +1.45 [+0.6, +2.3].)
6. **Factor-norm wording.** The `e7c_run.py` docstring says |U| ~ 100-300, |V| ~ 0.02 on digits10. The
   RESULT gives 6.8-23.4 and 0.11-0.35 (ratio 20-187) for the first digits10 beta 0.1 lr 0.003 tuning run.
   That is correct for that run. Across all digits10 beta 0.1 lr 0.003 tuning runs the ratio reaches
   about 1,470.
7. **"warm-proj as specified".** The SPEC does not fix the factor split. It came from the task
   instructions. Calling it "as specified" in the key findings and HC3 text overstates what the SPEC
   prescribes.
8. **The smoke test left no record.** The RESULT says the exploratory arms were added after a val-only
   smoke test on tuning seed 100. The code timing supports "before any final run": e7c_run.py with both
   arms (code 85572ac2...) predates the first final row. But there is no record that the smoke test read
   val only.
9. Section 9 says "No independent review was run on this result". It should point to this review.
10. Nit: "mean final run 2.2-3.7 s for every arm". The 2.2 s is small-dense-tot (exploratory). The primary
    and exploratory LoRA arms give 2.3-3.7 s.
11. Robustness, no change: under the extended grid, lora-u on planted picks 16,000 steps (val 0.889 vs
    0.873) but its test drops (0.872). HC1 on planted with extended-grid picks is +1.6 [+0.4, +2.8] WORKS.
    lora-gboth's lr-edge pick on planted (0.003) stays the same when lr 0.001 is added.

## 5. Suggested wording fixes

- Section 4, the sentence on arms 3 and 4. Replace "on planted and global it comes with the gradient ranks
  (lora-galloc WORKS, lora-ginit not)" with: "on planted and global it comes with using more of the
  budget: an arm with random directions and ranks [2, 3, 3, 3, 2, 1] (1,641 values, no gradient
  information) gains the same over lora-u as lora-galloc (+0.8 and +3.7). lora-gboth minus that arm is
  +0.4 UNCLEAR on planted and -1.2 FAILS on global (review, verify/E7c_r1)."
- Key finding 2. Change "part of the HC1 gain may come from budget use" to "on global the whole HC1 gain is
  matched by a non-gradient arm that spends the same budget; on planted most of it is, and the rest is
  UNCLEAR."
- Key finding 3. Keep the digits10 half. Replace the planted/global half as above.
- HC1 caveat (section 3) and section 9. Replace "this was not separated" with the table in B1, or cite it.
  Mention the extended-grid result (gboth +1.0 over the fill arms on global) as exploratory.
- HC2, global. Add point 2 (the neighbouring 8000-step runs diverged) and point 3 (the GPU rule).
- HC3 and the key findings. Write "warm-proj with the factor split from the task instructions (the SPEC
  does not fix it)" instead of "as specified".
- Optional: add the fresh-seed HC1 result (point 1) as exploratory.

## 6. Files

- `recompute.py`, `recompute_out.txt`: recomputation of every RESULT number (0 mismatches).
- `rerun_builder.py`, `rerun_builder.jsonl`: 128 bit-exact reruns with the builder's code.
- `indep.py`, `indep.jsonl`: 39 finals from an independent reimplementation (identical).
- `conf_budget.py`, `conf_budget.jsonl`: budget-fill control arms and extended grid (B1).
- `conf_extra.py`, `conf_extra.jsonl`: small-dense on the LoRA grid (deviation 3) and HC1 on fresh seeds 10-19.
- `conf_analyze.py`, `conf_analyze_out.txt`: analysis of the confound runs.
- `logs/r1_*.log`: logs. Each ends in `EXIT 0`. `r1_rerun_tune.log` chains three parts (tune, ref, extra)
  and records only the last exit code. All three parts printed every row, there is no traceback, and all
  their rows are in `rerun_builder.jsonl`.
