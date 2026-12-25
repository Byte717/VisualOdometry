# X29e review 1 (one fresh reviewer, general-purpose agent, 2026-12-25; verbatim report; answers in RULES.md §9)

X29e review. I read BRIEF, RULES and x29e_calib.py, and only the imported pieces it uses. Selftest passes in 1.1 s. I did no run and no dryrun, and wrote nothing in the repo. My only numeric checks used synthetic numbers (Laplace moments and the f_s values).

1. **major**, R§3 and `synthetic()` line 112 (τ cap 1.0): Var[exp(τε)] for unit-variance Laplace is finite only when τ < 1/√2 ≈ .707. Between .707 and 1.0 the planted place means have infinite variance: at τ = 1 a 4M-sample mean came out 1.11, not 1. The control can then fail for reasons that have nothing to do with calibration. The 10% truth is exact as a population ratio of means, but only under finite moments. **Fix:** cap τ at ≤ .70, better ≈ .47 (finite third moment), and print the cap.
2. **major**, R§2 `GRID` (κ ≥ 1.00) together with f_s: f_s applies the t(.975, P_s−1) tail to each set, which over-widens a seven-set mean whose Welch df is larger. Rough normal arithmetic says ×1.12 would bring the 8.1% error down to 5%, while stage 1 alone may give about ×1.24 on a HAMMER-heavy comparison, i.e. an error near 3%. κ cannot go back down, so "calibrated" may be over-wide against the brief's 5% ± 2. Words would then be lost spuriously, or the synthetic control fails above 97% and the reading is lost. **Fix:** grid from about 0.70, with each set's factor clamped at max(1, κ·f_s). Add a rule for an error below 3% at the chosen κ. Or use √(P/(P−1)) per set plus one Welch-df t per comparison.
3. **minor**, R§2, `swap_pass`: the 5% is pooled over 7,200 correlated comparisons. It can hide under-coverage in exactly the near-edge F1 comparisons whose words may change (UK, FG, DP). The original idea's pass was per row. **Fix:** print the 18 per-comparison null errors at κ (SE ≈ 1.1 pt) and flag any above 7%.
4. **minor**, R§2 "out-of-sample" (line 178): F3 reuses the same 400 masks (`swap_mask(i)`, same NULL_SEED), and its K errors closely track the U errors of the same photos. The joint familywise error is measured on the tuning families. Neither is out of sample. **Fix:** use fresh families (i = 400…799) for F3 and for the joint check, and call them near-replicates.
5. **minor**, R§4 vs `main` check (lines 160–168): the rules promise agreement with ledger.csv and X29d. The code checks only ledger.csv at 95%. X29d's 90% ends and classes (equiv_fixed.csv: low90, high90, class), which the equivalence words rest on, are not compared. **Fix:** compare u9 and eb for the 103 cells (1e-4, same class) and stop otherwise.
6. **minor**, R§2 and R§5: the 90% intervals are widened with the κ tuned at 95%, and their null error is never measured. **Fix:** in `swap_pass`, also count 5/95 decisions at the chosen κ (target 10%) and print it.
7. **minor**, R§5 "widening never strengthens": this is asserted but not checked. With a ratio gain and HAMMER factors up to about 4, widened set scores can approach or cross 0. A strengthened equivalence (unsettled → within 5%) is not flagged. **Fix:** per cell, count widened scores ≤ 0 and print any end that moved inward or any class or equivalence that strengthened (expect 0).
8. **minor**, R§1 and R§6 wording: X29c's 8.1% is the studentized single interval (g0 ± cs·se), not the percentile interval the paper prints and X29e tunes. The percentile interval's null error at κ = 1 is unknown until "usual" is printed. **Fix:** reword both sections.
9. **minor**, R§3 `synthetic()`: b = μ_s·exp(σ_s z) has mean μ_s·e^{σ²/2}, so set weights drift from the real ones (the truth stays 10%). The control's Monte Carlo SE is about ±1.1 pt, so even true .95 coverage passes only about 93% of the time. **Fix:** use μ_s·exp(−σ_s²/2), and state the SE in R§3.
10. **minor**, outputs:
    - The usual counts (5, 2, 0, 2, 1, 0) are hard-coded. They match ledger.csv today, but should be computed from U.
    - calib.csv's header does not record whether the run was validated or κ failed.
    - The "usual" column uses X22's draws; for the P3 cells the printed Table 5 ends come from X6's draws (e.g. L04 [5.4, 10.7] vs [5.2, 10.7]).
    - The "lower bound on width" caveat holds only under PU1's shared-random-structure reading. PU1 itself notes NYUv2's relatedness may be fixed room-type differences.
    - **Fix:** compute the counts, write the status into the header, say which draws the usual column uses, and qualify the caveat.

The rest of the code matches the rules:
- The per-set refit has the same operations as `Ctx.refit`; its mean equals it to 1e-12 in the selftest.
- The ledger check maps all 103 X29d cells plus the 7 Table 5 cells correctly (L03/m and L14/L14, L06/L06 "DIODE out" rows exist).
- `swap_pass` reproduces X29c's F1 and F3 structure.
- The κ and failure rules are as written; outputs are opened once ('x'); the CPU stop is set at 60 min.

**Overall:** the rules cover the brief (method, its own planted control, all rows alike, PU1's caveat, post hoc label, output table), and the code follows them. Fix 1 and 2 before freezing; the rest are small additions and wording.