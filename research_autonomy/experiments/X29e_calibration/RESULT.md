# X29e result: the calibration is NOT validated; the calibrated table is description only, and no verdict word changes

2026-12-25, X29's session. Rules v2 and program frozen at 5d21144 before the run. Brief: `BRIEF.md`. Review: `REVIEW_1.md`. One run (exit 0, 4.3 CPU min): `calib.out.txt`, `calib.csv` (110 cells). Blind recount: `recount/` (one recounter, own code from the rules, 1.35 CPU min); it agrees exactly (§5). **Post hoc**: the usual classes were known. Exposed sets only, [E, P_cut] for every number below.

## 1. Reading (R§5)
- **Check (R§4): holds.** The usual 95% intervals of all 110 cells equal X29's `ledger.csv`, and the 90% ends and equivalence classes of the 103 X29d cells equal X29d's, to 5e-5.
- **κ = 0.90 (R§2).** The single-interval null error falls from 7.72% (usual, 556 of 7,200) to 4.99% (359 of 7,200). At κ = 0.85 it is 6.01% (433). In practice the calibration widens only the two smallest sets: ETH3D ×1.095 and HAMMER ×1.214. All other sets stay at ×1, clamped there by the max(1, κ·f_s) rule.
- **Control (R§3): FAILS.** The planted gain is 10%. The calibrated 95% interval covers it in 92.75% of 400 synthetic data sets (371); the pass band is 93–97%, so 372 were needed. The usual interval covers it in 90.25% (361).
- **So, by the frozen rule, the calibration is not validated.** The calibrated table is printed, but no verdict word is said to change. Which intervals the paper prints is the main lead's choice.

**Both gates were decided by one unit.**
- κ = 0.90 passed with 359 of 7,200 decided; the limit is 360. Two more decided comparisons would have moved κ to 0.95.
- The control failed with 371 of 400; 372 would have passed.
- The control's Monte Carlo SE is about ±1.1 points. So 92.75% is about 2 SE below 95%, but is not clearly outside the 93% gate.
- The honest summary: the calibrated intervals are close to nominal, but their own planted control does not quite pass.

## 2. What the calibrated table shows (description only)
| | usual | calibrated (κ 0.90) |
|---|---|---|
| single-interval error, F1 null (U), 400 families | 7.72% | 4.99% |
| per comparison, F1, worst of 18 | not printed | 7.0% (MoGe-2-L normal); none above 7% |
| 90% intervals' null error (target 10%) | 13.64% | 9.43% |
| near-replicates, fresh families 400–799: F3 (K) single error | 9.58% | 5.71% |
| near-replicates: F1 joint band familywise error (target 5 ± 2) | (X29c: 17.25%) | 9.2%, still too high |
| planted coverage, 95%, 400 sets | 90.25% | 92.75% (pass 93–97: fails) |

**Cells whose class would change (3 of 110, all L01, all abstract-level):**
| cell | usual 95% | calibrated 95% | class |
|---|---|---|---|
| L01 FoundationGeo-1.1 over MoGe-2 (cut, U) | 11.3 [1.2, 20.1] | 11.3 [−0.2, 21.1] | ahead → not shown |
| L01 UniDepthV2-L (cut, U) | −11.9 [−24.2, −0.9] | −11.9 [−25.6, 0.2] | behind → not shown |
| L01 Depth Pro 2 B (cut, U) | −12.4 [−23.1, −1.6] | −12.4 [−24.5, 0.05] | behind → not shown |

- **Thin survivors** keep their class with an end within 0.4 of 0:
  - L05: lower end 0.20.
  - L01 MoGe-2-B: upper end −0.21.
  - L01 UniK3D-L: 11.9 [0.39, 22.1], still ahead.
- **Counts, calibrated (usual in brackets, computed):**
  - L01: 4 (5). FoundationGeo drops; the largest Depth Pro 2 (DPH), MetricAnything, UniK3D-L and Depth Pro 2 L stay.
  - L02 2 (2), L03 0 (0), L13 2 (2), L08 1 (1), L11 0 (0).
- **Equivalence (X29d, margin 5):** all four "within 5%" cells stay within: L20, L07 without HAMMER, L23 without KITTI, L01 MoGe-2-L normal. The three changed cells go from ahead or behind to unsettled.
- **Safety checks:**
  - No end moved inward (largest move 0.000) and no class strengthened.
  - 24 widened per-set draws fell at or below 0, out of millions. That is too few to move a 2.5% end.
- **Synthetic parameters:** τ hit its 0.47 cap in NYUv2, iBims-1 and HAMMER. There the planted spread is smaller than the real one.

## 3. Forecast (R§6), scored
- Check holds (95%): yes.
- Stage 1 alone (κ = 1) gives a 3–7% error (35%): yes, 3.21%.
- κ between 1.05 and 1.5 (v1, 60%): no. κ between 0.85 and 1.20 (v2, 60%): yes, 0.90.
- Usual percentile null error 6–10% (65%): yes, 7.72%.
- No comparison above 7% at κ (40%): yes.
- 90% null error 8–12% (60%): yes, 9.43%.
- Control passes (70%): **no**, 92.75%. Usual coverage .88–.93: yes, .9025.
- F3 single error 3–7% (65%): yes, 5.71%. F1 joint error 3–7% (55%): **no**, 9.2%.
- UniK3D-L loses "ahead" (70%): no. FoundationGeo loses it (70%): yes. Depth Pro 2 L loses it (60%): no.
- L05 loses "ahead" (65%): no. L04 and L06 keep their class (90%): yes.
- L01's count drops to 2 or 3 (70%): no, it is 4.
- At least one "within 5%" cell lost (50%): no.

## 4. What it cannot show
- **Relatedness beyond the paper's units (PU1, PU2).** PU2 (875567f, KILL) found that neighbouring NYUv2 rooms are related beyond room type. That settles the caveat's qualification in R§1: it is not only room-type differences.
  - PU1's two-level plant puts NYUv2 at about 10 effective places; that is a model-based figure. This study uses 157 places there, with f_s ≈ 1.01.
  - **So on NYUv2 the calibrated intervals remain a lower bound on width.** The calibration fixes the swap null at the paper's units only.
- **Other rows take the factors on trust.** The swap null tunes F1's paired comparisons. F3 is a near-replicate on the same photos, not an out-of-sample check.
- **The joint band stays too wide in error (9.2%).** Single-interval calibration does not calibrate the band.
- **Nothing here is a method claim.** The seven sets stay fixed; X29b covers sets as the unit.

## 5. Blind recount
One recounter read only the rules and the frozen X29/X29c helpers, and wrote `recount/recount.py`. It agrees exactly:
- Decided counts: 556, 433, 359 of 7,200, so κ = 0.90.
- Factors: ETH3D 1.0950, HAMMER 1.2136.
- Synthetic coverage: 361 and 371 of 400.
- All five cells (the three changed cells and two thin survivors), usual and calibrated, to 4 decimals.

## 6. Budget
- CPU: run 4.3 min, recount 1.35 min, dry runs and tests about 3 min.
- 0 GPU h, 0 bytes downloaded. No model run, no map read.
