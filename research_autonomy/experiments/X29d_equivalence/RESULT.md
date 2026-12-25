# X29d result (post hoc): four "not shown" verdicts are in fact within 5%; the other 32 stay unsettled, including every member of "none with the true camera"

2026-12-25, X29's session. Rules v2 and program committed before any number (91a3768). One run, exit 0, 0.8 CPU min (`equiv.out.txt`, `equiv.csv`). Post hoc: an equivalence class added to X29's frozen ledger. Margin ±5 (% for gains, points for changes; the resolution limit of the seven benchmarks, X15, and R3's bar). "Within 5%" = the 90% interval lies inside (−5, +5) (TOST at 5% each side).

## Controls
- **Check holds:** the 95% intervals of all 103 cells equal X29's ledger to 5e-5.
- **Gate (double bootstrap at L20, 200 outer x 2,000 inner redraws of places): holds, near its limit.** With the truth at the margin, "within" would be called 16 of 200 times at +5 and 12 of 200 at −5 (at most 17 allowed; 10 is nominal). So at L20's noise the place redraw is slightly anti-conservative but inside the allowance. X29c found the seven-set bands far more anti-conservative (17% for 5%). "Within 5%" is therefore claimed only at noise levels like L20's.
- Description (the brief's own control, a logic check only): +6 called within 4 of 200, 0 called within 191 of 200.

## Verdicts that change their words (none is EDGE: within 5% in 20 of 20 seeds)
| Verdict (where stated) | 95% interval | 90% interval | New words |
|---|---|---|---|
| L20: UniK3D-L's change from the feeding, U (5.5 l.274, concl. "no change is shown") [E, P_whole − P_cut] | −2.3 [−5.0, .2] | [−4.6, −.2] | "under 5 points" |
| L07 without HAMMER: the constant's harm with K on whole photos (5.5 l.273, "not shown (1.9% [−1.7, 5.4])") [E, P_whole] | −1.9 [−5.4, 1.7] | [−4.9, 1.1] | "within ±5%" |
| L23 without KITTI: the constant's change from the feeding with K (5.5 l.276, ".5 points [−.3, 1.4] only") [E, P_whole − P_cut] | .5 [−.3, 1.4] | [−.1, 1.2] | "under 5 points" |
| L01's MoGe-2 with normals over MoGe-2, U (a run that "5 of 18" counts as not ahead) [E, P_cut] | .2 [−4.2, 4.2] | [−3.5, 3.6] | "within ±5%" |

## What stays unsettled (32 of 36 "not shown" cells)
- **"None with the true camera"** (L03's 18 members with L14, and L11's 4): no member is within ±5%. Of L03's, 6 are unsettled and 12 behind. The largest Depth Pro 2 (8.8 [−5.9, 21.2]), MoGe-2 with normals (5.0 [−1.1, 10.8]) and MoGe-3 (4.2 [−1.9, 9.8]) do not rule out a 5% lead. So "none" means "none shown", not "none within 5%".
- **On whole photos:** UniK3D-L 9.5 [−.0, 18.1] and FoundationGeo-1.1 4.2 [−6.8, 13.7] (U); UniK3D-L 8.2 [−5.2, 19.3] with K. Their leads are not ruled out.
- **Cells that hang on single sets:** L16 without DDAD or KITTI, L21 without DIODE, L14 without HAMMER, L05 without DIODE, and L01's three leads without KITTI. Each leaves a 5% difference open.

## Forecast (R§7) against the result
| Forecast | Result |
|---|---|
| Check holds (95%); gate holds (55%) | holds; holds (16 and 12 of 200) |
| L20 within 5 points (80%); L07 without HAMMER within ±5% (75%); both not EDGE (60%) | yes; yes; yes |
| "Words change" (80%) | yes (four cells) |
| No member of L03 or L11 within ±5% (75%) | none |
| At least 80% of "not shown" cells unsettled (85%) | 32 of 36 = 89% |

## Records
- Review: `REVIEW_1.md` (8 points, all taken over, RULES §10). Change from the brief: the double-bootstrap gate replaces the brief's control. The brief's control has exact coverage by construction; it is kept as description.
- **Blind recount agrees** (`recount/`: a fresh agent's own program from RULES.md, without X29d's outputs or program). All 103 cells have the same class, with identical 90% ends; the four within cells are within in 20 of 20 seeds; the L03 and L11 counts agree. The gate gives 15 (+5) and 12 (−5) of 200 against 16 and 12 here. The rules leave the order of the outer and inner draws open, so this difference is Monte Carlo noise; both pass.
- **Output defect, no number changed:** `equiv.csv`'s tag column holds "[E, P_cut]" with an unquoted comma, so a CSV reader shifts the later columns by one. `equiv_fixed.csv` is the same content re-quoted (written by hand after the run; recorded here). `equiv.out.txt` is unaffected.
