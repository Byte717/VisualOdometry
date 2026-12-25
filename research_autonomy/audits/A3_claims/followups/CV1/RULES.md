# A3 follow-up CV1: every model as the baseline. Rules

**Status:** written 2026-12-25 by session A3. Frozen when committed together with `cv1.py`; the commit id is the freeze. Before the freeze only `cv1.py selftest` (made-up numbers) has run.

**Approval:** the team lead, under D146, message of about 01:15 EST on 2026-12-25 ("A3-CV1: APPROVED as third, run only after S1 and DB1 are committed"; S1 is d92ad8f, DB1 is afdd2b5; "report the NARROW case as plainly as the wide one"). Scope: CPU only, stored errors only, one reviewer, a blind recount of the verdict-bearing numbers. Budget: at most .3 CPU hour. Commits by path in this folder only. **The change to a filed kill mark (the power plant, below) was approved by the team lead before the freeze (answers recorded at the end).**

**Where it comes from:** idea A3-CV1 in `team_lead/inbox/ideas/IDEAS_a3.md` (cycle 1), answering A3 findings F024 (the title asks a general question that only one baseline answers) and F090 (the control is one-sided and counted over MoGe-2 only), and feeding the owner's title decision beside X29's memo (the wording of the title stays the owner's).

## Question
Take each of the eight models of X15 in turn as the baseline b (camera unknown, cut photos, seven sets). Of the leads that other models show over b, how many are absorbed once b gets its own constant, fitted on the other six sets? Is MoGe-2, the paper's only baseline so far, typical in this, or the baseline where the constant takes away the most?

## Status of the result: [E], post hoc description, with a registered class
All seven sets are exposed. Known before the run: Table 5 (MoGe-2 as the only baseline; its own-constant gain 4.2 [.6, 8.5], X29 row L05) and X15's raw 28-pair gaps. **No own constant has been fitted for any other baseline**, so the main counts are not known before the run. The class is a description of these seven sets, not a claim about the field.

## Data and definitions
- **Models:** X15's eight runs without a suffix: `depth_pro`, `depthpro2`, `foundationgeo`, `metricanything_pointmap`, `moge2`, `moge3`, `unidepth_v2`, `unik3d` (`experiments/X15_benchmark_check/RULES.md`), from their published per-photo errors in `results/dimed_errors/errors_44runs.npz` through `e28_without_diode.read_public`. No model is run and no licence is touched (Depth Pro 2's errors are the published ones of [1]).
- **Places:** the paper's places, as in Table 5; sets equal, places equal within a set. Size error m_r = mean |e| so weighted.
- **Own constant of b:** `e28_without_diode_2.own_constant`: for each set, one constant fitted on the other six sets (the median that minimises mean |e + k|), refitted in every draw; m_{b+c} = the resulting mean |e_b + k| over the seven sets.
- **Leads:** raw lead of r over b = 100·(1 − m_r/m_b); lead over b plus its constant = 100·(1 − m_r/m_{b+c}). A lead is **shown** if the 2.5 percentile over draws is above 0.
- **Draws:** all 10,000 redraws of whole places of `e28_without_diode.means` (seed 20261223 per set), the same for every model and for the constant fit (paired). `own_constant` seeds by the index in SEVEN and `means` by the index in the list it is given, so `cv1.py` asserts that the list is SEVEN in order, and self-test C2 checks the pairing row by row. This is one seed: **the class may not reach the front matter until the D163 border rule (19 of 20 seeds) has been applied**, and every membership whose deciding lower end lies within ±1 point of 0 is listed in the output.
- For each baseline b: the own-constant gain 100·(1 − m_{b+c}/m_b); S_b = challengers shown ahead of b; of these, **absorbed** = no longer shown over b plus its constant, and the point value of the lead left over b plus its constant is at most **6.85 points**; **firm** (description) = absorbed with the upper end of that lead's interval also at most 6.85; **unresolved** = no longer shown, point value above 6.85 (possibly a real lead too small to see); **new** = shown over b plus its constant but not over b (printed; possible where the own-constant gain is negative). Every shown lead is printed with its raw and its constant-corrected value.
- **The margin 6.85** is half of X15's median smallest visible gap on seven sets, 13.7% (`experiments/X15_benchmark_check/RESULT.md`, committed before this follow-up was proposed): what remains after the constant is below half the smallest gap these sets can resolve. It was chosen before any real error was read for CV1, on made-up data only (see the deviation below).
- **Share** of b = |absorbed| / |S_b| (class basis "absorbed"). Printed as description: the classes with the bases "≤ 0" (the rule first approved), "firm" and "not shown". |S_b| is printed beside every share.

## Reproduction gates and code checks (before anything is read)
- **G1:** the raw gaps of the 28 pairs, computed as X15 does (photos equal within a set, sets equal, |Q(a) − Q(b)| over the larger), equal `X15_benchmark_check/pairs.csv` column gap7 to within .05 points.
- **G2:** MoGe-2's own-constant gain gives 4.2 (X29 L05) and UniK3D-L with its own constant over MoGe-2 with its own gives 10.2 (L12), point values within .05.
- **C1:** a challenger that is b plus b's own per-set constants (row 0) has lead exactly 0 over b plus its constant at row 0, for every b.
- **C2 (self-test):** a made-up baseline whose constant is 0 in every draw gives m_{b+c} = m_b in every row (pairing of the draws).
If a gate or check fails, the run is VOID and `cv1.py` stops.

## Classes
1. **KILLED:** more than half of the baselines (5 or more of 8) have no shown lead over them: nothing to count.
2. **NOT ANSWERED:** no lead is shown over MoGe-2, so it cannot be ranked (possible with the true camera, a description row).
3. **NARROW:** MoGe-2's share ranks first or second among the baselines with a shown lead (ties share the better rank), or fewer than 3 baselines lose any lead. Wording: "MoGe-2 is among the two baselines where the constant absorbs the largest share of the leads shown over them" (not "the control matters most over MoGe-2"). If the GENERALIZES condition is met at the same time, this is printed with the class. Report NARROW as plainly as the wide case; it argues for "over MoGe-2" in the title and contribution 1, backed by this number.
4. **GENERALIZES:** at least 5 baselines with a shown lead have half or more of their leads absorbed, and MoGe-2's share is not the largest. Wording: "over at least 5 of the 8 baselines, half or more of the leads shown over them are absorbed once the baseline gets its own constant (less than 6.85 points left, half of what the seven sets can resolve)" [E, seven sets, cut, U, post hoc].
5. **IN BETWEEN:** neither.
NARROW is checked before GENERALIZES. **Expected pool and chance rate (reviewer, point 2), stated before the run:** from X15's published pairs about 5 to 7 baselines will have a shown lead (Depth Pro about 7 leads, MoGe-3 about 4, MoGe-2 3 to 4, the others 0 to 2); if the baselines were alike, MoGe-2 would rank first or second by chance in about 2 of 5 to 2 of 7 cases. NARROW is therefore the more likely class before any data, and GENERALIZES needs nearly every eligible baseline.

## Deviations from the filed idea, said before the run
- **Runs:** the filed idea says "largest run each", but its gate is X15, which uses the runs without a suffix (`depthpro2` = Depth Pro 2 L, `moge3`). The primary table uses X15's eight; the largest runs (Depth Pro 2 H+, Table 5's headline challenger, and MoGe-3 g) are a description row.
- **Gates:** X15's verdicts (9 solid, 7 likely, 12 not shown) cannot be reproduced here (X15 uses t-based ranges and DIODE's 6 scenes); G1 checks X15's 28 raw gap point values instead. X29's L13 names the largest Depth Pro 2, not among the eight, so G2 checks L05 and L12 only.
- **Power plant (a filed kill mark; replaced with the team lead's yes):** the filed idea had "a challenger whose true lead equals the median own-constant gain plus 5 points must stay ahead over b plus its constant in at least 80% of plants" and "a planted real gain (.8·e_b) must stay ahead in 95%", and "drop the analysis if either planted control fails". Neither can decide anything: a plant built from b itself is perfectly paired with b and always detected, and a plant with realistic noise from another model cannot pass, because X15 found no gap under 5% resolving on seven sets (median smallest visible gap 13.7%). Replacement, approved by the team lead (reviewer, point 1): the class counts a lost lead only when it is **absorbed**; leads that are merely not shown are reported as **unresolved**. The .8·e_b copy of each baseline is printed as description.
- **The absorbed margin (team lead, second answer):** the first approved rule was "point value ≤ 0". The team lead then asked for two controls of it (below). On made-up data an honest offset-only challenger (equal skill to b plus its constant, true remaining lead 0) was absorbed by "≤ 0" in only 54 to 62% of plants, because a point estimate of a true 0 lands on either side of 0; the control could not reach 80% by construction. The team lead recorded this as its own mis-specification and approved the margin 6.85 instead (made-up data: true absorption 1.00, false 0.00 for every baseline and donor). The "≤ 0" class is printed as description.

## Controls of the absorbed rule (team lead), rerun live on the real errors
For each baseline b and each donor model r (cycled; 200 plants per baseline, seed 20261225, calibration stream 20261226): η = e_r − e_b with its per-set mean removed (a real model-to-model scatter), shuffled over the photos of each set in every plant. A plant is s·(e_b + k_b + η): with s = o0/C it has the same skill as b plus its constant (its only advantage over b is b's own offset; true remaining lead 0); with s = (1 − .137)·o0/C it has a real lead of 13.7% over b plus its constant (C = mean size error of e_b + k_b + η over 20 calibration shuffles; o0 = b plus its constant). The plant's point lead over b plus its constant decides absorption.
- **True absorption:** the equal-skill plant is absorbed in at least 80% of plants (pooled over baselines).
- **False absorption:** the 13.7% plant is absorbed in at most 5% of plants.
- If either fails, **CV1 reports description only**: the class is printed but labelled so. Per-baseline rates are printed.

## Description rows (do not change the class)
The classes with the bases "≤ 0", "firm" (which absorptions are firm and which point-only) and "not shown"; the .8·e_b copy of each baseline against b plus its own constant; the same table with the largest runs; the same table with the true camera (all eight have true-camera runs; constants fitted on true-camera errors); the eight own-constant gains, ordered.

## What CV1 cannot answer (to be said with any use of it)
- Eight models on seven exposed sets, not the field; one seed (D163 before any front-matter use).
- An unresolved lead may be real but too small to see.
- The constant is fitted on six of the seven sets, so sets enter fit and score in turn.
- Only the baseline gets a constant (Table 5's column 3 is the two-sided version, not repeated here). A challenger with its own offset would keep more of its lead under the two-sided control, so **the one-sided share leans toward absorbing leads, i.e. toward GENERALIZES**; leads that appear only over b plus its constant are printed as "new".
- Small denominators: a share over one or two shown leads is set by one border lead, and it counts fully in the rank and in the count.

## Run and recount
- `python cv1.py selftest` must pass; then `python cv1.py run` once, output to `run.out.txt` here, with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`.
- **Blind recount** of the verdict-bearing numbers only, by a fresh agent that reads this file and the data, writes its own program (it may import `own_constant` and `means`) and does not see `cv1.py` or `run.out.txt`: G1, G2, each baseline's own-constant gain, S_b, absorbed and unresolved sets, MoGe-2's share and rank, the two absorption-control rates (its own plants and seed), and the class (camera unknown). Agreement: the same sets for every baseline, points within .1, control rates within ±.05, the same class.

## Review
One fresh reviewer (2026-12-25, about 01:55 EST) read these rules, `cv1.py` and the code and records cited; it ran only the self-test and made-up checks. Verdict: "freeze after the fixes". Taken over:
1. Dropping the filed power plant removes a filed kill mark: the team lead's yes is asked; the class basis is "absorbed", unresolved leads are printed, and the wording says "absorbed", not "the baseline's own offset".
2. The class rule leans toward NARROW: expected pool and chance rate stated, NARROW reworded, an overlap with the GENERALIZES condition printed.
3. Small denominators: |S_b| printed beside every share, the limit named.
4. Border memberships: 10,000 draws instead of 2,000, memberships within ±1 point listed, D163 required before the front matter.
5. Changes from the filed gates and runs declared above.
6. The pairing of draws asserted in `table()` and checked by self-test C2.
7. `classify()` is in the self-test (killed, tie, generalizes, not answered).
8. MoGe-2 without a shown lead gives NOT ANSWERED; description classes are labelled.
9. The direction of the one-sided bias is stated; new leads are printed.
After the fixes the self-test passes.

## The team lead's answers (recorded before the freeze)
- About 02:05 EST: "YES, replace the filed power gate before the freeze", with absorbed = point ≤ 0, unresolved otherwise, and two controls that can fail (false absorption of a 13.7% lead ≤ 5%, true absorption of an offset-only lead ≥ 80%); "if either fails, CV1 reports description only".
- About 02:20 EST: "you're right. My true-absorption control was mis-specified … That's my error; record it as such." Approved: absorbed = the lead left over b plus its constant ≤ 6.85, half of X15's 13.7% resolution, fixed before CV1's data; the controls frozen to be rerun live with the real draws; "≤ 0" class and an interval reading printed beside it.
