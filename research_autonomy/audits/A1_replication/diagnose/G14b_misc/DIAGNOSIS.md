# A1 diagnosis, group G14b_misc: rows L524.5 and L524.6 (S5, "Small gains need many places")

Paper, `reports/PAPER_DRAFT.md` line 524: "... and 300 to 2,983 with the spreads that we measured on the photos of Table 1 between our average and two single models, MetricAnything and UniK3D. [P] <!-- N167; experiments/R4_final/power.json -->"

| Row | Printed | Replicator (primary) | Source | Cause |
|---|---|---|---|---|
| L524.5 (lower end) | 300 | 247.9 (RELLIS-3D, vs MetricAnything) | 300 (RELLIS-3D, vs UniK3D) | AMBIGUOUS_TEXT |
| L524.6 (upper end) | 2,983 | 2,254.0 (ZEDD, vs UniK3D) | 2,983 (ZEDD, vs UniK3D) | AMBIGUOUS_TEXT |

## Source

- Values: `experiments/R4_final/power.json` line 23 (`"rellis: ensemble vs UniK3D"`, `sites_for_5pct: 300`) and line 11 (`"zedd: ensemble vs UniK3D"`, `sites_for_5pct: 2983`). These are NUMBERS.md row N168 (`reports/NUMBERS.md:417`). The paper's comment cites only N167, which holds the assumed-spread pair 71 and 502.
- Program: `experiments/R4_final/power.py`, lines 12 to 19. For each data set (ZEDD, RELLIS-3D, FIORD) it reads arm records with unknown camera (`/U`) and takes |e_med| per photo. It averages photos equally within a place for the average of four (`ensemble`), MetricAnything and UniK3D. Then it computes sd = SD (ddof 1) over places of (single − average) and divides by **the average of four's mean |e| over places** (`m = a[:, 0].mean()`). n = ceil((2.8 · sd/m / .05)²), where 2.8 ≈ z.975 + z.80 (paired test, two-sided at 5%, power 80%). There are 6 values (3 sets × 2 models), and the paper prints their minimum and maximum. The docstring states the question: "How many sites does a paired test need to see a given gain over the frozen ensemble?" `R4_final/PROTOCOL.md` line 13 says the same: "Confirming a 5% gain on reserved data". So in the source, the 5% is a gain **over the average of four**, which is 5% of its error. The measured spread between the average and a single model stands in for the spread between the average and a future model.

## Replicator

`recompute/G14b_misc/recompute_g14b.py`, lines 189 to 233. The replicator used the same records (`experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz`, RELLIS-3D motion-corrected), the same per-place means and the same per-set grouping. It used the same SD (ddof 1) of the per-place difference. Its denominator differs: it divides by the **single model's** mean |e| (`cv_ref = sd / mr.mean()`). That reads the 5% as a gain of the average over MetricAnything or UniK3D, which is how every other gain between the average and a single model is stated in the paper (for example, Table 1). It also used the exact (z.975 + z.80)² = 7.849 without rounding up, where the source uses 2.8² = 7.84 with ceil.

## Verification

I wrote `diagnose/G14b_misc/check_power.py` (output in `check_power.json`). It recomputes all six values from the stored raw records in two ways:

1. **The source's method on the stored records reproduces power.json exactly.** All six `paired_sd_over_mean` values agree to all printed digits (for example, .9752490 and .3088588), and the six `sites_for_5pct` values agree (1587, 2983, 392, 300, 845, 422). The range is 300 to 2,983. So the data do not differ. RELLIS-3D in power.json is the motion-corrected file; `rellis_nocomp` would give 328 and 346, which do not match.
2. **The same place means with the single model's mean as the denominator reproduce the replicator:** 247.86 (RELLIS-3D vs MetricAnything) and 2,254.00 (ZEDD vs UniK3D). The only material difference is the denominator. The ratio of the single model's mean to the average's mean is 1.15 on ZEDD and 1.26 on RELLIS-3D for MetricAnything. For UniK3D on RELLIS-3D it is .81: UniK3D has less error there than the average, which is why the minimum moves from "vs UniK3D" (source) to "vs MetricAnything" (replicator).
3. **The 2.8 shortcut and the ceil are immaterial.** With the source's denominator and the exact z the values are 299.5 and 2,986.1, against 300 and 2,983. That is a difference of 0.1% to 0.2%, covered by the paper's "about" and by 5%. Strictly at 0.55 u, 2,986 against 2,983 would still differ. The paper's "in about 80% of tests" is this shortcut, and it is not a source error.

No source error was found: the formula is a standard paired z-test sample size and matches its stated question. The replicator's arithmetic is correct for its reading.

## Cause: AMBIGUOUS_TEXT (both rows)

The paper defines a **gain** as "the cut in average |e|, in percent, against a named model" (line 79). The sentence on line 524 names no model against which the 5% is measured. It names only the pairs whose spread is used. Under the paper's usage elsewhere ("the average gains X% over MetricAnything"), a reader takes the single model as the reference, which gives 248 to 2,254. The source takes the average of four as the reference (a future gain over the frozen average), which gives 300 to 2,983. Both readings fit the text, and neither is wrong. The text also does not state the test (paired, two-sided, 5% level), the grouping (one spread per data set, range over the six), or that 2.8 stands for z.975 + z.80. The replicator had to infer all of these and inferred them correctly except the reference.

## Correction (clarification, not a change of numbers)

Line 524, old: "To find a 5% gain in about 80% of tests takes about 71 to 502 separate places"
new: "To find a gain of 5% over our average in about 80% of tests (paired test, two-sided at the 5% level, spread divided by the average's error) takes about 71 to 502 separate places"

and old: "between our average and two single models, MetricAnything and UniK3D. [P] <!-- N167; experiments/R4_final/power.json -->"
new: "between our average and two single models, MetricAnything and UniK3D, one spread per data set. [P] <!-- N167, N168; experiments/R4_final/power.json -->"

(If the authors prefer the gain of the average over the single model, consistent with Table 1, the range would become "248 to 2,254". It is the minimum of RELLIS-3D vs MetricAnything and the maximum of ZEDD vs UniK3D, with exact z.)

## Matters

No. The S5 paragraph is a [P] description. Under either reference, a 5% gain needs hundreds to thousands of places, far more than the 70 places of Table 1. The conclusion "small gains need many places" and every verdict in the paper stand. Only the method sentence and the comment's N-row citation need completing.
