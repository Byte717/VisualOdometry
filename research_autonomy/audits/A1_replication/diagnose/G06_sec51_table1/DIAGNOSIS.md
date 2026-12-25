# A1 diagnosis: G06_sec51_table1 (rows L169.7 and L592.5)

Both rows are the same number in two places: the TUM-Ref gain of the average of four models over MetricAnything, unknown camera, on the 215 photos cut by the MoGe loader. Section 5.1 (line 169) and S8 (line 592) both print it as 25.2%. The blind replicators (tasks __a and __b, working independently) both got 24.65 under their primary reading, so both rows were classed DIFFERS (tolerance .055).

## What the source gives
- **Value:** 25.2. It is in `experiments/X16_benchmark_cutouts/tumref_two_ways.out.txt:9` ("average of four over MetricAnything, gain in %, uncut | cut | cut minus uncut: 29.4 | 25.2 | -4.2"), and NUMBERS.md:724 (row N560) copies it as "29.4; 25.2". The paper's comments at lines 169 and 592 cite N560. The paper copies its source correctly.
- **Method:** `code/x16/tumref_two_ways.py:36`. For each photo, the source takes the mean of the four members' signed per-photo errors e_med, `np.mean([e[w, m] for m in FOUR], 0)`. It then takes |.|, averages over the photos (photos equal, one scene), and computes gain = 100·(1 − mean|ē| / mean|e_MetricAnything|). It does this for the uncut records (`results/tumref`) and the cut records (`results/tumref_eval`). It never builds an averaged depth map.

## What the replicators did
The paper defines the average of four as "equal weights on log depth" (section 5.1, line 154). Table 1 scores that average as the error of the pixelwise mean of the four ln-depth maps (`code/arms.py:60`, gate1: `e = mean([L[m] for m in ENS])`, the arm `ensemble/U`). Line 169 sets the TUM-Ref number right beside the gain of Table 1. So both replicators took as primary the `ensemble/U` arm that the R2 pipeline stored for the cut TUM-Ref photos (iLab `results/dry/tumref/arms.jsonl`, from the parity dry run of R2 PROTOCOL line 16). That gives 24.65. Both also gave the mean-of-signed-e reading as an alternative and got 25.24 (NOTES.md of __a, "Ambiguities"; NOTES.md of __b, "Readings").

## Checks I ran
1. **I ran the unchanged source program on the raw records the replicators copied from iLab.** I pointed `code/x16/tumref_two_ways.py` at a staging folder (`stage/results/{tumref,tumref_eval}`, links to `recompute/G06_sec51_table1__a/ilab_raw`). Its output, `source_rerun.out.txt`, is byte-identical to the stored `tumref_two_ways.out.txt`. So the source used the same data, and its 25.2 is reproduced. The two replicators' copies of these files have identical SHA-256 sums.
2. **I computed both readings from the same records** (`check_tumref_average.py`, output in `check_tumref_average.out.txt` and `.json`). Unknown camera, 215 photos:
   - Mean of the members' signed e (the source's method): **25.237** (cut) and 29.428 (uncut).
   - Averaged ln-depth map (`ensemble/U`, the Table 1 construction): **24.648** against the dry run's own MetricAnything arm, 24.647 against `tumref_eval`'s MetricAnything.
   - The member arms of the dry run equal the `tumref_eval` records to within 8.3e-5 per photo, so these are the same photos scored the same way.
   - Per photo, |e_map − mean e| has a median of .0016 and a maximum of .016. Mean |e| is .06373 for the map and .06323 for the mean of e, against .08457 for MetricAnything.
   - With the true camera the readings are 42.85 (map) and 43.06 (mean of e).

The replicators made no error. Their 24.65 equals the averaged-map value, and their alternative equals the source.

## Cause: SOURCE_METHOD_DIFFERS_FROM_PAPER (the text is incomplete)
In 5.1 the paper defines the average of four as equal weights on log depth, and Table 1 scores the averaged map. Line 169 compares the TUM-Ref gain directly with "the gain of Table 1". The source scores a different quantity: the mean of the members' per-photo signed median errors. Since e is a median over pixels (and each model has its own mask), this is not the error of the averaged map. Neither TUM-Ref passage says which quantity is used.

The paper knows the distinction. In S8's X22 paragraph (line 649) it writes that an average "is here the mean of the signed errors, which is close to the error of the averaged map but not the same". It leaves that note out for TUM-Ref. On these 215 photos the two quantities differ by .59 points, enough to change the printed .1 digit.

The source's choice is not a bug. No averaged maps exist for the uncut photos, so the mean of e is the only like-for-like way to set uncut (29.4) beside cut (25.2). This is close to AMBIGUOUS_TEXT, but the paper's own definition points to the map, so the text, not the source and not the replicator, needs the fix.

Earlier audit A2 had this as an UNCONFIRMED finding (L02_weighting, repro `L02_weighting_4.py`). It bounded the effect at about .01 points from Gate 1 and thought TUM-Ref had no ensemble arm. The dry-run arm exists, and on TUM-Ref the effect is .59 points (U) and .20 points (K). So that bound does not hold here.

## Correction (method sentence; numbers can stay)
- **Line 169.** Old: "On the 215 photos of TUM-Ref, where we have both, the average gains 29.4% on uncut and 25.2% on cut photos (S8)." New: "On the 215 photos of TUM-Ref, where we have both, the average gains 29.4% on uncut and 25.2% on cut photos (S8; here an average is the mean of the four members' signed errors, because no averaged maps were kept for the uncut photos; the averaged map of Table 1, kept for the cut photos, gives 24.6%)."
- **Line 592.** Old: "The average of four gains 29.4% over MetricAnything on the uncut photos and 25.2% on the cut ones." New: "The average of four gains 29.4% over MetricAnything on the uncut photos and 25.2% on the cut ones; an average is here the mean of the members' signed errors (the averaged map, as in Table 1, was kept only for the cut photos and gives 24.6%)."
- The 24.6% clause is optional. If it is added, it needs a NUMBERS row whose source is iLab `results/dry/tumref/arms.jsonl` (`ensemble/U` against `metricanything_pointmap/U`). The minimal fix is the method sentence alone.

## Matters?
No. The passage is exposed [E] context for Table 1, with one room and no interval. Under either definition the average gains about 25% on cut photos and less than on uncut ones. The −4.2-point cut effect is like-for-like in the source. No verdict, gate or claim changes. Only the method description (and, if wanted, the .1 digit under the Table 1 definition) is affected.

## Files
- `check_tumref_average.py`, `check_tumref_average.out.txt`, `check_tumref_average.json`: both readings, U and K.
- `source_rerun.out.txt`: output of the unchanged source on the copied raw records, byte-identical to the stored output.
- `stage/results/`: links to the replicator's read-only iLab copies, used for the rerun.
