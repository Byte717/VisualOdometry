# X29e rules: calibrate the place-redraw intervals (idea X29-I2 as a calibration study; fixed before any calibrated class is read)

Version 2, 2026-12-25, X29's session (v1 + the ten points of one fresh review, `REVIEW_1.md`, §9). Brief: `BRIEF.md`. Program: `code/x29e_calib.py`. **Post hoc**: the usual classes are known (X29, X29d), and X29c's failed null motivated the study. Exposed sets only, [E, P_cut], [E, P_whole] or [E, P_whole − P_cut]. No model is run. Token-efficient: one fresh reviewer; a blind recount of the cells whose verdict word changes.

## 1. Question and what is already known
Every interval of Table 5 and the ledger redraws places within seven fixed sets (X22's draws, 10,000). X29c's swap null showed these intervals are too narrow. Its joint band errs in 17.25% of 400 null families (nominal 5%). Its studentized single intervals (g0 ± c·se) err in 8.1% of 7,200 null comparisons (blind recount, e9f3911). The percentile intervals the paper prints, which X29e tunes, have a null error not yet measured; it is printed as "usual" at stage 2. How wide must the intervals be to err at 5%, and which verdict words change then?

**PU1's caveat (cc44a8d), named first:** on NYUv2 and DDAD, places are related beyond every available unit; under shared random structure no unit covers (the paper's 90% intervals covered in 32.5% and 63% of plants). Calibration at the paper's units cannot fix relatedness beyond them. **Under PU1's shared-random-structure reading, a calibrated interval is still a lower bound on width.** (PU1 itself notes that NYUv2's relatedness may instead be fixed room-type differences.)

## 2. The calibration method (fixed first)
- **Stage 1, per-set shape:** each set s gets f_s = √(P_s/(P_s − 1)) · t(.975, P_s − 1) / z(.975), with P_s its number of places (NYUv2 157, KITTI 28, ETH3D 10, iBims-1 100, DDAD 50, DIODE 20, HAMMER 7). This is the small-sample correction for a mean of P_s places (bootstrap variance factor and t tails). Every column's per-set draws are widened around the data value: M_s,b → M_s,0 + m_s·(M_s,b − M_s,0) with m_s = max(1, κ·f_s) (v2: each set's factor clamped at 1, so no set is narrowed), with the same factor for both columns of a comparison. Seven-set scores, gains and changes are then formed as before, and intervals are the 2.5 and 97.5 percentiles (90%: 5 and 95), as before.
- **Stage 2, pooled level κ:** κ is the smallest value on the grid 0.70, 0.75, …, 3.00 (47 values; v2: from 0.70, because the t(.975, P_s − 1) tail per set may over-widen a seven-set mean) at which the single-interval error in X29c's swap null is at most 5.0%. The null is F1: 400 families × 18 comparisons of a run over MoGe-2, U, cut, with masks `default_rng([20261225, i])` and one coin flip per place shared by all 18 runs. **Calibrated** = this κ with the f_s. If the error at κ = 3.00 is still above 7%, the method fails: no calibrated words, only the numbers. **v2:** if the error at the chosen κ is below 3%, the calibration is over-wide: no calibrated words either.
- **v2, per comparison:** the 18 null errors at κ are printed (each over 400 families, SE about 1.1 points); any above 7% is flagged by name (description).
- **v2, 90%:** the 90% intervals' null error at κ is printed (target 10%; description).
- **Near-replicates (description; v2):** with that κ, on fresh families i = 400 … 799 (not the tuning ones), the single-interval error in F3 (K) and the joint band's familywise error in F1 (target 5% ± 2). They share the photos, so they are near-replicates, not out of sample.
- **Own constants:** refitted cells (L05, L12, L13 and their cells) are widened per set too. Their per-set draws come from a per-set version of `Ctx.refit` (the same operations; its seven-set mean must equal `Ctx.refit`'s to 1e-12).

## 3. Positive control: a planted known-coverage case (protects the calibrated words)
400 synthetic data sets with the real place counts (rng `default_rng([20261227, i])`). In set s, place means of a reference column are b_p = μ_s exp(σ_s z_p − σ_s²/2), z ~ N(0, 1) (v2: mean μ_s, so the set weights match the real ones). Those of a compared column are a_p = 0.9 · b_p · exp(τ_s ε_p) / E[exp(τ_s ε)] = 0.9 · b_p · exp(τ_s ε_p) · (1 − τ_s²/2), ε Laplace with unit variance (heavier tails than normal). So the true gain in every set, and over the seven sets, is exactly 10%. μ_s, σ_s are the set mean and log-sd of MoGe-2's place means (U, cut); τ_s is the sd of log(MetricAnything / MoGe-2) place means (U, cut), capped at 0.47 (v2: Var[exp(τε)] is finite only for τ < 1/√2 ≈ .707, and τ ≈ .47 keeps the third moment finite; the cap is printed if used). The intervals use X22's draws on the synthetic place means, usual and calibrated (with the κ of R§2).
- **Pass:** the calibrated 95% interval covers 10.0 in 93% to 97% of the 400 data sets. The usual interval's coverage is printed beside it (expected below 93%). Monte Carlo SE of a coverage over 400 sets: about ±1.1 points, so even a true .95 passes about 93% of the time.
- If it fails: the calibrated table is printed, but no verdict word is said to change ("calibration not validated").

## 4. Cells (all alike)
All 103 cells of X29d (every comparison of X29's 23 rows, each once, and its ten named single-set-dropped cells). In addition, Table 5's last column (true camera, six sets without DIODE) for the six named runs and the constant: 7 cells. Base seed 20261223; the usual 95% intervals must equal X29's `ledger.csv` to 1e-4, and (v2) the usual 90% ends and equivalence classes of the 103 cells must equal X29d's `equiv_fixed.csv` (1e-4, same class); else stop. The "usual" column uses X22's draws; for some Table 5 cells the printed ends came from X6's draws (e.g. L04 [5.4, 10.7] printed, [5.2, 10.7] here).

## 5. Output and reading
- `calib.csv` and `calib.out.txt`: for every cell, the usual and calibrated 95% intervals and classes, and the 90% intervals with X29d's equivalence class (margin 5) before and after.
- **Verdict words that change:** a cell whose class goes from ahead or behind to not shown, and an X29d "within 5%" cell that is no longer within. Widening should never strengthen a verdict. **v2 check:** per cell, an end that moves inward by more than 0.05 points, an equivalence that strengthens (to "within 5%") or a class that strengthens is flagged (expected none). The largest inward move is printed: widening the per-set scores of a ratio can move an end inward slightly (dry run, made-up numbers: 0.012 points). The number of widened per-set draws at or below 0 is printed. The list is grouped by where the paper states it (X29's rows; abstract-level marked).
- The counts again, calibrated: L01's "5 of 18", L02's "two", L03's "none", L13's, L08's "1 of 3", L11's "none". v2: the usual counts are computed from the same cells, not typed in. `calib.csv`'s header records the status (validated or not; κ search failed; over-wide).
- Which intervals the paper prints is the main lead's choice; this study only gives the table.

## 6. Forecast (written before any calibrated number; not blind: the usual intervals are known, the calibrated ones are not)
- Check holds: 95%. Stage 1 alone (κ = 1) brings the single-interval null error to 3-7%: 35%. The κ found lies between 1.05 and 1.5: 60%. (v1 forecast, kept.) v2 addition (grid from 0.70, clamp): the κ found lies between 0.85 and 1.20: 60%; usual percentile null error 6-10%: 65%; no comparison above 7% at κ: 40%; 90% null error in 8-12%: 60%.
- The synthetic control passes: 70% (expected usual coverage .88 to .93).
- F3's out-of-sample single error lands in 3-7%: 65%; F1's joint familywise error in 3-7%: 55%.
- Words that change: the leads with lower ends near 0 lose "ahead": UniK3D-L (cut, U) and FoundationGeo-1.1 (cut, U) at 70% each, Depth Pro 2 L at 60%; L05 (4.2 [.6, 8.5]) at 65%; L04 (7.9) and L06 (−15.3) keep their class (90%). L01's count drops from 5 to 2 or 3: 70%. At least one X29d "within 5%" cell is lost: 50%.

## 7. What it cannot show
Relatedness beyond the paper's units (PU1): calibrated intervals are lower bounds on width. The swap null calibrates the paired model comparisons of F1; other rows take the same factors on trust (checked out of sample on F3 only). The seven sets stay fixed (X29b covers sets as the unit). Nothing here is a method claim.

## 8. Run, records, budget
`selftest`, `dryrun <x22 folder> <out folder outside X29e>` (made-up numbers; 2 κ steps (0.70, 0.75), 20 families, 20 synthetic sets), `run <x22 folder>`. `run` stops unless this file, the program, X29's program and `ledger.csv`, X29d's program and `equiv_fixed.csv`, and the e28 programs are committed and unchanged; it prints their sha256 and git HEAD. Outputs written once. One run; repeated only for a program error. CPU at most 2 h (the program stops itself at 60 min). Blind recount of the cells whose word changes.

## 9. Review points and answers
One fresh reviewer (`REVIEW_1.md`, verbatim). All ten points taken over:
1. τ cap 1.0 lets the planted means have infinite variance → cap 0.47, printed (R§3).
2. Grid from 1.00 with t tails per set may over-widen → grid from 0.70, each set's factor max(1, κ·f_s); below 3% = over-wide, no words (R§2).
3. Pooled error can hide near-edge comparisons → 18 per-comparison errors printed, > 7% flagged (R§2).
4. F3 and the joint check used the tuning masks → fresh families 400–799, called near-replicates (R§2).
5. X29d's 90% ends and classes not checked → checked for the 103 cells, stop otherwise (R§4).
6. 90% null error never measured → printed at κ (R§2).
7. "Never strengthens" not checked → inward moves (> 0.05 points), strengthened classes or equivalences flagged; widened draws ≤ 0 counted (R§5). The tolerance is v2's own addition after the dry run showed ratio effects of about 0.01 points.
8. The 8.1% is studentized → reworded (R§1).
9. Lognormal mean and the control's SE → μ_s·exp(σ z − σ²/2); SE ±1.1 points stated (R§3).
10. Hard-coded counts, header status, which draws, caveat's scope → counts computed, status in the header, X22 vs X6 draws named, caveat qualified (R§1, R§4, R§5).
