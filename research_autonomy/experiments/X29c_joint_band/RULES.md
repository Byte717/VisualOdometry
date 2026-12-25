# X29c rules: one joint band over the 18 comparisons of each count (idea X29-I1; fixed before any number)

Version 2, 2026-12-25, X29's session (version 1 read by one fresh reviewer, `REVIEW_1.md`; answers in R§10). Brief: `BRIEF.md`. Program: `code/x29c_joint.py`. Exposed sets only, cut photos [E, P_cut] unless said. No model is run. Token-efficient: one fresh reviewer; a blind recount (the abstract's counts may change).

## 1. Question
The paper counts runs whose interval lies above 0: "5 of 18 published runs have less size error than MoGe-2", "two still do" beside the constant, "none" with the true camera, and with own constants "the same two". Each of those intervals covers one comparison at 95%; none is corrected for the 18 comparisons of its count. How many runs lead when one band covers all 18 at a familywise 95%?

## 2. Data and counting (X29's reviewed and recounted code, imported read-only)
P_cut (`results/dimed_errors/errors_44runs.npz`) through `experiments/X29_verdict_ledger/code/x29_ledger.py` (`read_cut`, `Ctx`): Table 5's places (blocks), X22's draws (`default_rng([20261223, j])`, 10,000), seven sets, places equal, sets equal; the constant .0407; own constants refitted in every draw (`Ctx.refit`). Whole photos (P_whole, `read_whole`) only for the description of R§5.

## 3. Families and the band (fixed first)
- **Families** (each 18 comparisons, gain of run m over its reference, cut): F1 = L01, over MoGe-2 with U; F2 = L02, over MoGe-2 + .0407 with U; F3 = L03, over MoGe-2 with K; F4 = L13, with own constants over MoGe-2 with its own constant (U). Familywise error 5% per family, two-sided (a band can decide ahead or behind).
- **Band** (studentized max-T, single step): for comparison m, the gain g_m at the data and g_mb in draw b; se_m = sd over the draws; T_mb = (g_mb − g_m)/se_m; c = the 95th percentile over draws of max_m |T_mb|; joint interval g_m ± c·se_m. **Single** (the same shape, no multiplicity): c_m = the 95th percentile of |T_mb| for that m alone. The usual percentile interval (Table 5, X29) is printed beside.
- **Classes and counts:** ahead / behind / not shown from each interval; the count of runs ahead per family, usual, single and joint.
- **EDGE (D163):** the same under each of the 20 seeds 1000 to 1019 (as X29) for F1 to F3; a family's joint result is EDGE if fewer than 19 of 20 seeds give the same joint **set** of leads (as X29 reads claims). The single count per seed is printed too. F4 is computed at the base seed only (19 refits per seed would exceed the budget; L13 is not in the abstract).

## 4. Positive controls (protect the reading)
- **Null families (familywise error):** 400 families built from F1's data by swapping each run's errors with MoGe-2's, place by place, with one coin flip per place (probability 1/2); **one swap mask per family for all 18 runs** (so their dependence is kept); masks from `default_rng([20261225, i])`. Under the swap no run differs from MoGe-2. The joint band must decide at least one comparison (two-sided, ahead or behind) in **2% to 8%** of the 400 families. The rate of false leads (ahead only) is printed beside it.
- **Planted lead:** in the first 100 of those families, MetricAnything's errors are multiplied by .80 (a lead of about 20%, its size in Table 5); the joint band must find it ahead in **at least 95 of 100**. This guards against gross errors (z about 8 against c about 2.8); it does not test power at the marginal leads. As description, the same with .91 (a lead near the three marginal ones, z about 3): its found rate is printed, not gated.
- **Scope of the check:** F2 inherits F1's check (same runs, the constant moves one column); 100 swap families of F3 (K) are printed as description; F4 (own constants refitted in every draw) is not checked and is labelled so.
- If either gated control fails: no reading, only the numbers.

## 5. Reading (fixed first; no other words)
Multiplicity is read as the joint count against the single count of the same interval shape; the single count must equal the usual (printed) count, else the interval shape differs and nothing is read.
- **"Count drops"**: joint < single = usual, not EDGE, controls hold. The sentence would read "k of 18 jointly (u singly)", u = the usual count (merged idea UD-1: print both when they differ).
- **"Count holds"**: joint = single = usual, not EDGE, controls hold. The sentence may add "holds for 18 comparisons".
- **"Shape differs"**: single ≠ usual (no reading). **"Unclear"**: EDGE, or a gated control failed.
- F1 to F4 are each read so against their usual count (5, 2, 0, 2 printed). Description: the joint leads over plain MoGe-2 that are not joint leads over MoGe-2 + .0407 (what the constant removes jointly).
- Description (no reading): the band over all 72 comparisons of F1 to F4 together; whole photos, the three re-run U leads (L08) and the four re-run models with K (L11) as families of 3 and 4.

## 6. Check before reading (Gate J; must hold, else stop)
The usual percentile intervals of the 72 comparisons equal X29's committed `ledger.csv` (members of L01, L02, L03, L13, base) to 1e-4. `ledger.csv` is among the files that must be committed and unchanged.

## 7. Forecast (written before the run; not blind for the usual intervals, which are known; the band's numbers are not)
- Gate J holds: 95%. Controls hold: 85%.
- F1: joint count 2 (largest Depth Pro 2 and MetricAnything; the desk's z for the other three leads, 2.3 to 2.6, lies below a family value of about 2.8): 80%. Single count = usual count (5): 85%. "Count drops": 70%; not EDGE: 80%.
- The marginal plant (x .91) is found in 30 to 70 of 100 (description): 60%.
- F2 stays 2, F3 stays 0, F4 stays 2: 90% each.
- The band over all 72 together keeps the two largest leads in each family: 80%.

## 8. What it cannot show
A joint band answers multiplicity inside each count; it does not make the seven sets a sample of sets (X29b), and it inherits the places as the unit (PU1). The 18 runs include several sizes of one model, so the family is not 18 independent questions; the max-T band uses their observed dependence, which is why it is used instead of Bonferroni.

## 9. Run, records, budget
`selftest` (made-up numbers), `dryrun <x22 folder> <out folder outside X29c>` (made-up numbers, 20 null families, 2 seeds) and `run <x22 folder>` (stops unless this file, the program, X29's program, the e28 programs and X29's `ledger.csv` are committed and unchanged; prints their sha256 and git HEAD). Outputs written once: `joint.out.txt`, `joint.csv` (one line per comparison and family: usual, single and joint intervals and classes; per seed the single count and the joint set). One run; repeated only for a program error (a stopped log is renamed `*.partial` by hand and recorded). CPU at most .2 h (the program stops itself at 12 min). Blind recount of F1 to F3's counts, the controls and the reading.

## 10. Review points and answers
One fresh reviewer (`REVIEW_1.md`, verbatim): no blocker; all 10 points taken over.
1. Reading baseline (joint against the printed count mixed shape and multiplicity): joint is read against single; single must equal usual, else "shape differs" (R§5).
2. EDGE on counts only: on the joint set; single count per seed recorded (R§3).
3. The .80 plant guards gross errors only: said so; a .91 plant as description (R§4).
4. F2 to F4 rely on F1's check: stated; 100 F3 swap families as description; F4 labelled not checked (R§4).
5. Two-sided count and coin flip per place not recorded: recorded; false-lead rate printed (R§4).
6. "Count rises" not a rule word: removed (joint can not exceed single).
7. Brief's "holds for 18 comparisons" and "what the constant removes": added (R§5).
8. ledger.csv not in the committed check: added (R§6, R§9).
9. Partial outputs and the dry-run guard: stopped logs renamed by hand; the guard uses the common path (R§9).
10. Self test covered only the band: reading words and the one-flip-per-place mask added.
