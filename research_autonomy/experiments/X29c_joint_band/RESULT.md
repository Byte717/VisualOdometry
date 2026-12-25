# X29c result: no reading, because the null control failed. The place-redraw band is too narrow on these seven sets (17% familywise error for a nominal 5%); jointly, 2 of the 5 leads remain

2026-12-25, X29's session. Rules v2 and program committed before any number (3d6ece6). One run, exit 0, 1.0 CPU min (`joint.out.txt`, `joint.csv`). Cut photos [E, P_cut] unless said; exposed sets only.

## Controls
- **Gate J holds:** the usual intervals of the 72 comparisons equal X29's ledger to 5e-5.
- **Null families: FAIL.** In 400 swap families from F1, where each run's errors are swapped with MoGe-2's by one coin flip per place (one mask per family for all 18 runs), the joint band decides at least one comparison in **69 of 400 = 17.2%** (allowed 2 to 8%; nominal 5%). False leads alone: 12.8%. F3's 100 families (description): 22%.
- Planted lead (MetricAnything x .80, about 20%): found in 98 of 100 (passes; it guards gross errors only). At x .91 (near the marginal leads; description): found in 24 of 100.
- **Reading by the rules: "unclear (a control failed)" for F1 to F4.** Nothing below changes a verdict of the paper.

## What the failure means (description)
- The swap null says that a 95% band built from redrawing places is too narrow here: it errs about three times as often as it should. The same redraw builds every interval of Table 5, the ledger and X29b's usual column, so their single intervals are probably too narrow as well (not measured here).
- The likely cause is the few places of some sets (HAMMER 7, ETH3D 10, DIODE 20 scans) and sets counted equally, so that these sets dominate the variance. A redraw from 7 places underestimates the spread.
- This is the question of idea X29-I2 (coverage of the intervals), deferred behind PU1. This failure is direct evidence that it matters.
- The direction is known: a band that is too narrow decides too much. A calibrated band would decide fewer comparisons, not more.

## The numbers (no reading)
| Family (printed count) | Usual | Single (same shape, no multiplicity) | Joint (max-T, c) | Joint set the same in |
|---|---|---|---|---|
| F1, L01, over MoGe-2 with U (5) | 5 | 5 | **2**: largest Depth Pro 2 23.7 [14.6, 32.8], MetricAnything 20.6 [11.9, 29.3] (c = 2.86) | 20 of 20 seeds |
| F2, L02, over MoGe-2 + .0407 (2) | 2 | 2 | 2 (the same two) | 20 of 20 |
| F3, L03, with K (0) | 0 | 0 | 0 | 20 of 20 |
| F4, L13, own constants (2) | 2 | 3 | 2 (the same two; base seed only; its control not checked) | — |

- In F1, UniK3D-L, FoundationGeo-1.1 and Depth Pro 2 L lose their lead under the joint band. So do UniDepthV2-L's loss (−11.9) and the losses of MoGe-2 ViT-B and Depth Pro 2 B. UniK3D-L 11.9 [−1.9, 25.6], FoundationGeo-1.1 11.3 [−2.5, 25.1], Depth Pro 2 L 9.1 [−.9, 19.0].
- The constant removes no joint lead: F1's two joint leads are F2's two.
- One band over all 72 (c = 3.18) keeps the same two leads in F1, F2 and F4.
- Whole photos: L08 jointly keeps MetricAnything only (14.9 [8.4, 21.5]); L11 has none ahead.
- Because the band is too narrow (above), "2 of 18 jointly" is an upper end. The two remaining leads are large (they keep their lead even under one band over all 72 comparisons).

## Forecast (R§7) against the result
| Forecast | Result |
|---|---|
| Gate J holds (95%) | holds |
| Controls hold (85%) | **null control failed** (17.2%) |
| F1 joint count 2 (80%); single = usual (85%) | 2 (DPH, MA); single = usual = 5 |
| F2 2, F3 0, F4 2 (90% each) | 2, 0, 2 |
| One band over all 72 keeps the two largest leads (80%) | yes |
| The .91 plant found in 30 to 70 of 100 (60%) | 24 (missed) |

## Records
- Review: `REVIEW_1.md` (10 points, all taken over, RULES §10).
- **Blind recount of the failed control** (asked by the team lead after the result; a fresh agent's own program from RULES.md, without X29c's outputs): 69 of 400 families decided (17.25%), 51 with a false lead (12.75%), the same as here. It adds that the single studentized interval decides 583 of the 7,200 null comparisons (8.1%, nominal 5%), so the single intervals are too narrow too, by less than the joint band.
