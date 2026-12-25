# X27 blind recount: notes

Written 2026-12-24, before the recount program was run.

**Files opened:** `../RULES.md` (spec) and `../rows.jsonl` (data). Before writing the program, only the row kinds, their keys and the arm/groups/void index fields were listed with a small one-off script (no loss values, curves or results were read). Nothing else in `../` was opened: not `x27.py`, `rows.judge.json`, `judge.out.txt`, `RESULT.md`.

**Program:** `recount.py` (this folder), written from RULES.md sections 3, 4 and 5 alone.
**Run:** `~/.venvs/orin/bin/python -I recount.py ../rows.jsonl > recount.out.txt`.

## Readings (where RULES.md leaves a choice)

### Section 3: e, cut, fit, censoring
1. **Constants.** C and common are taken from each arm row (all must agree; the program checks this). e = (n* − common − 4C)/(32C). The readability positions are common + 4C + e_pos·32C: 2,060.32 steps (e = .26) and 3,220 steps (e = .5). n_cut is a multiple of 16, so the rounding in RULES ("2,060") makes no difference.
2. **Centred running mean over 5 scorings.** Defined only where all 5 scorings exist (scorings 2 to N−3, numpy's "valid" mode). The first and last two scorings cannot be n_cut. The cut is the first index of the lowest mean (exact float ties go to the first).
3. **The fit.** Pool adjacent violators, equal weights, non-increasing, on the raw losses at scorings 0 to n_cut (both inclusive).
4. **n*.** f = the fit, L = the arm's loss after its cycles and the 200 common steps (`dev_loss` or `probe_loss` of the arm row, not `dev_loss_after_cycles`).
   - L ≥ f(0), or L not a number: n* = 0 (exact; e = −(common + 4C)/(32C)). NaN arms are listed.
   - L < f(n_cut) (the lowest fitted value): n* = n_cut, a lower bound.
   - Otherwise the first scoring j with f_j ≤ L; n* = n_{j−1} + (f_{j−1} − L)/(f_{j−1} − f_j)·(n_j − n_{j−1}); exact.
5. **Readability.** A yardstick is readable at a point if n_cut ≥ the position on all 3 seeds of that bed and point. dev-A loss first; probe loss if dev-A is not readable; else the point is unreadable. Real bed: e = .26 position; planted bed: e = .5 position.
6. **Median with bounds.** The median value is the middle of the 3 values (a bound counts as its value). It is exact if it would not change when every lower bound is raised to +∞; otherwise it is a lower bound. This equals RULES' wording ("middle value exact and no lower bound below it"), with ties between a bound and an exact value at the same number resolved in the way that is logically correct (the program checks the two forms agree where there is no tie).
7. **Best rate per grouping.** By the median's number (a lower bound counts as its number), ties to the lower rate. The grid is 2.5e-4, 1e-3, 4e-3. The null arm (random, rate 0, real bed) is not part of the random grouping's grid. A best rate at 2.5e-4 or 4e-3 is flagged as "at the edge".
8. **Comparisons with bounds** (section 3 literally):
   - "x ≥ t": true if the number ≥ t; false if exact and < t; else cannot be told.
   - "max of several ≥ t" (PC1, Mark 1's best of three): true if any is true; false if all are false; else cannot be told.
   - "coupling ≥ 1.1·max(random, 0)": true if coupling's number ≥ 1.1·max(random's number, 0) and random is exact; false if coupling is exact and below 1.1·max(random's number, 0); else cannot be told.
   - "|median e| ≤ .05" (null): exact: true or false by the number. Lower bound > .05: false. Lower bound ≤ .05: cannot be told, which does not fail the null control (section 3).

### Section 4: controls
9. **PC1 and PC2** pass only if their comparison is true at both planted points, and both points are readable. Anything else is "does not pass". Section 4 says a comparison that cannot be told means the control does not pass. **Main reading:** "PC1 fails" / "PC2 fails" in the marks means "does not pass" for any reason (an unvalidated positive control cannot support a decisive mark). Because section 3 says a cannot-be-told comparison never counts towards a failed control, the program also computes the marks under the literal alternative (cannot be told = not failed) and prints whether they differ.
10. **Null control.** Real bed, random grouping, rate 0, on the marked yardstick of each readable real point. Passes if no readable point gives a false. If no real point is readable it is "vacuous" (and Mark 1 is UNCLEAR anyway, since no point is readable).
11. **Null spread** = max − min of the 3 seeds' e (numbers) at a point, on the marked yardstick.
12. **Null correction.** For every grouping's chosen cell on the real bed: per-seed e − the same seed's null e, then the median with bounds (exact − exact = exact; lower bound − exact = lower bound; anything minus a lower-bound null = unknown, and that seed is treated as "cannot be told"). The best rates stay as chosen. Marks 1 and 2 are recomputed with the corrected e* (planted controls and the null control unchanged); a mark that changes is named.
13. **Void check.** Settings = 3 rates × 3 τ (columns 2 to 4 of the void curve: τ 30, 100, 300). Only scorings with u ≤ W_OR = 1,424.53 u count (all of them, if the curve ends there). A seed hits a setting if two consecutive scorings both have accuracy ≥ T_A = .90825 (accuracies are multiples of .0002, so ≥ and > agree). All scorings in the curve are used as written, including those before the averaged copy starts. Void if any setting has ≥ 2 of 3 hits. Reported per setting: hit count, the first-hit u per seed, and the median over seeds of the best level held at two scorings in a row (max over i of min(a_i, a_{i+1})). The "best rate" per τ is the rate with the highest such median (ties to the lower rate); it is flagged if it is 1e-3 (top edge).

### Section 5: marks
14. **Mark 1.** In this order: UNCLEAR if PC1 does not pass or the null control fails; UNCLEAR if no point is readable; WORKS if "best of three ≥ .11" is true at one readable point or more; FAILS if both points are readable and it is false at both; else UNCLEAR (this covers one point unreadable and the other below .11, and cannot-be-told cases). The listed UNCLEAR conditions override WORKS and FAILS.
15. **Mark 2.** In this order: FAILS if Mark 1 FAILS; UNCLEAR if PC2 does not pass or Mark 1 is UNCLEAR; FAILS if both points are readable and "coupling ≥ 1.1·max(random, 0)" is false at both; WORKS if at one readable point or more that comparison is true and "e*(coupling) ≥ .11" is true; else UNCLEAR.
16. **Verdict words.** If void: "VOID: the narrow net alone reaches the target; Design A cannot be judged on this bed", with both marks still printed. Otherwise "Mark 1 <word>, Mark 2 <word>". For a WORKS, the qualifiers of section 5 are added: "at the noise level" if a seed of the best cell is exactly below .11 or if e* − .11 < the null spread at that point; "saves no work in this build" if .11 ≤ e* < .123.
17. **The best cell** at a point is the grouping with the highest e* number there (ties: coupling, random, similar order as listed in RULES section 2), at its chosen rate.
18. **Reference dev-A accuracy at n*** is interpolated linearly on the raw reference curve (reported only).
19. e on dev-A loss is printed for every cell, flagged where dev-A is not readable, beside the marked e.

## Run record
- Before the run, the program was tested only on a made-up rows file in the session scratchpad. It had the same row structure and random numbers, and no real values. The helper functions (PAVA, n*, the median with bounds, the comparisons, the cut) were checked on toy inputs.
- **One run on the real rows**, 2026-12-24 about 22:30 EST: `~/.venvs/orin/bin/python -I recount.py ../rows.jsonl > recount.out.txt`, exit 0. No rerun.
- sha256: `recount.py` 47233ebe1815b11401723fb16084ca4b5f7351f6c3f30517cd1b552a140f4989; `rows.jsonl` 445caad19564948f5d149752a35916d46af4be7404ffeaf396eb0893f6ca6af6.
- No NaN losses, no median-form warnings, and no censored arm on the marked yardstick (probe loss). No marked arm has n* = 0.

## What the readings decided (checked after the run)
- **Cut edges (reading 2).** The dev-A cuts are 64 to 1,392 steps, far below both positions, and the probe cuts are 5,008 to 5,968. Readability does not depend on how the edges are handled. Two probe cuts sit at 5,968, the last allowed scoring. No marked arm is censored, so they do not move any marked e.
- **PC reading (9).** PC1 is false outright at the planted 0.2 point (max(coupling, similar) = .4060, exact, below .5). Both readings therefore agree: PC1 fails, and Mark 1 and Mark 2 are UNCLEAR either way.
- **Precedence (14).** Without the PC1 condition, Mark 1 would be FAILS: the best of three is exactly below .11 at both real points (.0125 and .1027). Mark 2 would then be FAILS through Mark 1. Under the rules as read, PC1's failure makes both UNCLEAR.
- **Void (13).** Rate 5e-4 hits on 2 of 3 seeds at τ 30 and at τ 100. The first hits come at 335 to 434 u, far inside W_OR, so the u ≤ W_OR reading and the ≥ / > choice do not matter.
