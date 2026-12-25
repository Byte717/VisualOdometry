# X29d rules: "not shown" or "within 5%"? Equivalence tests for the ledger's verdicts (idea X29-I3; fixed before any number)

Version 2, 2026-12-25, X29's session (version 1 read by one fresh reviewer, `REVIEW_1.md`; answers in R§10). Brief: `BRIEF.md`. Program: `code/x29d_equiv.py`. **Post hoc**: X29's ledger is known; this adds a class, it re-tests nothing. Exposed sets only, [E, P_cut] or [E, P_whole]. No model is run. Token-efficient: one fresh reviewer; a blind recount only if an abstract-level word changes.

## 1. Question
Draft 10 says "not shown" where an interval includes 0, and S5 warns that "not shown" is not "no gain". Which of the ledger's "not shown" verdicts are in fact **within ±5%** (the difference is shown to be small), and which are **unsettled** (a gain or loss of 5% or more is not ruled out)?

## 2. Cells (X29's rows and members, read through X29's own code)
Every comparison of X29's 23 computed rows (`experiments/X29_verdict_ledger/code/x29_ledger.py`, `ROWS`: interval rows and every member of claim rows), at base (seven sets, places equal, X22's draws, the constant .0407, own constants refitted in every draw), each comparison once (`SAME_AS`); plus **ten named cells**, each a set left out that the abstract or the 5.5 bullets print as not shown, all X29 cells: L07 without HAMMER (l.273), L16 without DDAD and without KITTI (l.274), L21 without DIODE (l.274), L14 without HAMMER (l.268), L23 without KITTI (l.276), L05 without DIODE (abstract, "hanging on single sets"), and UniK3D-L, FoundationGeo-1.1 and Depth Pro 2 L without KITTI (L01's members, l.268). Gains in %, change rows (L18, L20, L23, L24, L25 and their cells) in points. C1 (the trained network, on PA1's list) is not an X29 row and is not read.

## 3. The test (fixed first)
- **Margin: ±5** (% for gains, points for changes): the smallest gap the seven benchmarks can resolve (X15: no pair of large models resolves a gap under 5%) and the bar of R3's kills (R3_explore/RESULTS.md: "bar 5%"). It is a resolution limit, not a smallest gain of interest.
- **Equivalence (TOST at 5% each side):** the 90% interval (5th and 95th percentiles of the 10,000 draws) lies inside (−5, +5).
- **Classes:** ahead / behind (X29's 95% interval, unchanged); for a "not shown" cell, **within 5%** (equivalent) or **unsettled**. A cell that is ahead or behind and also within ±5% is printed as "ahead, under 5%" (description).
- **EDGE (D163):** a cell classed "within 5%" is EDGE if fewer than 19 of the 20 seeds 1000 to 1019 class it so. Refitted cells (own constants, L12, L13) are read at the base seed only (cost); none is expected near the margin.

## 4. Positive control (protects the reading; at L20's noise)
- **Gate (changed from the brief, R§10 point 1): a double bootstrap at the margin.** At L20 (UniK3D-L's change from the feeding): 200 outer redraws of places (`default_rng([20261226, 1000 + o])`), and from each, 2,000 inner redraws (places drawn from the outer sample). Taking the data value g as the truth, a truth at +5 would be called "within" when the inner 90% interval lies wholly below g, and a truth at −5 when it lies wholly above g. **Pass** if each happens in at most 17 of 200 (5% nominal, with binomial room). This sees what X29c's swap null found: place redraws from few places give intervals that are too narrow.
- **Description: the brief's version**, 200 pseudo-observations g* = δ + d_i drawn from L20's own draws, with δ = +6 (at most 10 of 200 "within") and δ = 0 (at least 160). It draws the truth from the same draws that make the interval, so its coverage is exact by construction: a logic check only.
- If the gate fails: no reading, only the classes.

## 5. Reading (fixed first)
- **"Words change"**: at least one verdict that the abstract or the 5.5 bullets state as "not shown", "none", "no change is shown" or leave out of a count ("5 of 18", "two still do") is "within 5%" and not EDGE, and the gated control holds. Each is listed with the words it would take ("under 5 points" for changes, "within ±5%" for gains). (Every stated cell lies in the abstract or the 5.5 bullets, as the brief's pass asks.)
- **"No equivalence"**: no cell is within ±5%.
- Otherwise **"no stated word changes"**, with any within-5% cells listed.
- Also listed: for "none with the true camera" (L03 with L14 as its 18th member, and L11), how many members are within ±5% and how many unsettled.

## 6. Check (must hold, else stop)
The 95% intervals of every cell equal X29's committed `ledger.csv` (base) to 1e-4; the L07 without-HAMMER cell equals X29's cell to 1e-4.

## 7. Forecast (written before the run; not blind: X29's 95% intervals are known, the 90% ends are not)
- Check holds: 95%. The double-bootstrap gate holds: 55% (X29c found undercoverage; L20's noise may be milder than the seven-set bands').
- L20 (UniK3D-L's change, −2.3 [−5.0, .2]) is within 5 points: 80%. L07 without HAMMER (−1.9 [−5.4, 1.7]) is within ±5%: 75%. Both not EDGE: 60%.
- "Words change": 80%. No member of L03 or L11 (the true-camera counts) is within ±5%: 75%.
- Most "not shown" cells are unsettled (at least 80% of them): 85%.

## 8. What it cannot show
The margin is a choice (5%, a resolution limit); a different margin moves the classes. X29c found the place-redraw bands too narrow on these sets; the gate checks this at L20's noise only, so "within 5%" elsewhere may be anti-conservative where a set with few places dominates. "Within 5%" is about these seven sets and these places (X29b, PU1), not about a new set. The test adds wording, it is no new evidence.

## 9. Run, records, budget
`selftest` (made-up numbers), `dryrun <x22 folder> <out folder outside X29d>` (made-up numbers, 2 seeds), `run <x22 folder>` (stops unless this file, the program, X29's program, the e28 programs and X29's `ledger.csv` are committed and unchanged; prints sha256s and git HEAD). Seeds are looped outermost and freed after use. Outputs written once: `equiv.out.txt`, `equiv.csv` (with a post hoc header line and a tag column [E, P_cut], [E, P_whole] or [E, P_whole − P_cut]). One run. CPU at most .1 h (stop at 6 min). A blind recount only if an abstract-level verdict's words change.

## 10. Review points and answers
One fresh reviewer (`REVIEW_1.md`, verbatim): no blocker; all 8 points taken over.
1. The brief's control has exact coverage by construction and can not see undercoverage from few places (which X29c then found): a double-bootstrap gate at the ±5 margin replaces it; the brief's version stays as description (R§4). This changes the brief's fixed control; noted for the team lead.
2. Only one leave-one-out cell: ten named cells now, all printed as not shown in the abstract or 5.5; the not-ahead members of L01 and L02 are stated too (R§2, R§5).
3. L03's count missed L14: counted as its 18th member.
4. "Unsettled only" was misleading: "no stated word changes", with the within cells listed.
5. R3's bar, C1, the pass's scope, the margin's meaning: added (R§2, R§3, R§5).
6. ledger.csv not in the committed check: added (R§9).
7. Seeds cached to the end; no CPU check in the loop: seeds outermost, freed, checked (R§9).
8. No protocol tag or post hoc label in the outputs: added (R§9).
