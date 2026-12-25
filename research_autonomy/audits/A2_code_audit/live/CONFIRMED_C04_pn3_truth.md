# Confirmed items, script group C04_pn3_truth (verifier)

## 1. FIORD "at most" c_place from a truth error alone: a Monte Carlo draw of a closed-form value, printed .22, exact .2254 (prints .23)
- File: `code/paper_numbers_3.py:37-38` (z, u, v from 400,000 normal draws; `t(c_of(u, v))` printed and put into `short`).
- For the made-up lines u = z + n_u, v = z + n_v with var z = r^2, var u = var a, var v = var b (ddof 0), c_of(u, v) has the population value 2 r^2 / (var a + var b). With 400,000 draws the Monte Carlo sd is about .001. FIORD's exact value .22543 lies .0004 above the rounding edge, and the seeded draw gives .22473. Only 69% of fresh 400k runs print the exact .23.
- Printed -> corrected: PAPER_DRAFT.md section 5.3, "FIORD with .22 of its .41" -> ".23 of its .41". N436 ".56, .22, .56" -> ".56, .23, .56". PN3 part A, FIORD row and the `short` line: .22 -> .23. iBims-1 (.56) and KITTI (.56) do not change. Every set that is not capped equals its c_place, as before.
- Verdict change: none (the "27%" of redraws comes from the bootstrap and is unchanged).
- Fix: print the closed form 2 r^2 / (var a + var b) instead of the simulation.
- Repro: `repro/C04_pn3_truth_1.py`, output `repro/C04_pn3_truth_1.out.txt`. Part (a) runs the original `truth()` and matches the stored out.txt.

## 2. Table 2, walk, single photos: "to .16 too near" omits stable.md's 10%-scatter reading of photo 1 (-.14 to -.17)
- File: `code/paper_numbers_3.py:52-54`. For stable.md the list `one` holds only .13 and .16, taken from review_numbers.md's summary ".13 to .16 (`stable`)". That summary carries only stable's perfect-model column.
- The Table 2 caption says ranges run "over two measures: the middle value of a photo, and the pull on a model that scatters by 10%". The docstring says "single photos, all notes". `one` does contain the 10%-scatter (push) values of size.md (.086), review_numbers.md (.089, and the far end -.015) and ways.md (.131). stable.md section 5, row "Foot 1", reads "-.13 to -.16 | -.14 to -.17" (perfect model | 10% scatter).
- Printed -> corrected: PAPER_DRAFT.md Table 2, Wanderland row, "Single photos run from .015 too far to .16 too near" -> "... to .17 too near". N438 third value ".015, .160" -> ".015, .170". PN3 part B line 22, ".160 too near" -> ".170 too near".
- .16 holds under no consistent rule. With stable left out entirely the end is .131. With both of stable's measures it is .17. With stable's second reading as well (its own note calls that one "sign sure, size not") it would be .52.
- Verdict change: none.
- Repro: `repro/C04_pn3_truth_2.py`, output `repro/C04_pn3_truth_2.out.txt`. It runs the original `faults()` and reads `one` from the original source.
