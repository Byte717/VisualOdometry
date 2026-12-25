# N8 diagnosis: DIFFERS rows of N8_tableS8_b (paper lines 756 and 758)

Diagnostician, 2026-12-25. The blind classes stay as they are. Every run below used the source's own code, imported in memory, on CPU
(`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`). Scripts and outputs are in this folder. Nothing was written elsewhere, and git was not used.

## Summary

| id | NUMBERS | printed | replicator | source (registered) | verified | cause | paper change |
|---|---|---|---|---|---|---|---|
| M756.2 | N985 | 32.5 | 29.5 | 32.5 (65/200) | 32.5; other plant seeds 30.2 ± 3.1 | REDRAW_NOISE | none |
| M756.5 | N985 | 27 | 28.35 | 27.0 (54/200) | 27.0; 28.1 ± 3.0 | REDRAW_NOISE | none |
| M756.6 | N985 | 69.5 | 70.8 | 69.5 (139/200) | 69.5; 69.6 ± 4.3 | REDRAW_NOISE | none |
| M756.7 | N985 | 70.5 | 73.9 | 70.5 (141/200) | 70.5; 71.9 ± 3.3 | REDRAW_NOISE | none |
| M756.9 | N985 | 84 | 80.8 | 84.0 (168/200) | 84.0; 80.5 ± 2.3 | REDRAW_NOISE | none |
| M756.14 | N990 | .004 | .0056 | .0035 (7/2000) | .0037 (1,000,000 permutations) | REDRAW_NOISE | none |
| M758.w4 | N989, N986 | 0.5 (a bound) | .372 | 5.1 and 13.7 | 5.1 < 6.85 holds | LIST_ERROR | none |
| M758.w7 | N988/N989 (CV1 run.out.txt) | 4 | 3 | 4 (UniDepthV2-L upper end +.005) | 4 at the registered seed; harm shown in 9 of 20 seeds | REDRAW_NOISE | mark the edge (D163) |
| M758.w8 | run.out.txt, "largest runs" | 1 | 0 | 1 (FoundationGeo-1.1 over MoGe-3 g, 6.71) | 1 in 20 of 20 seeds | AMBIGUOUS_TEXT | state the 6.85 threshold |

## M756.2, .5, .6, .7, .9: coverage of the PU1 positive control
- **Source.** `reasonedIdeas/other_directions_checks/place_units/RESULT.md:30,31,34,36,37` and `registered/control_{NYUv2,DDAD}.json`
  (covered 65, 54, 168 of 200; 139, 141 of 200). The paper copies them exactly.
- **Run** (`pu1_control_seeds.py 40`). This calls `pu_lib.control` on the mirror tree with the registered units, recalibrating at each seed.
  - Plant seed 7 reproduces every printed value exactly, and the shares .51/.473/.017 as well.
  - 40 other plant seeds give: NYUv2 blocks 30.2 ± 3.1 (24 to 37.5), rooms 28.1 ± 3.0, 6 blocks 80.5 ± 2.3 (76 to 86.5); DDAD scenes 69.6 ± 4.3, drives 71.9 ± 3.3.
  - The replicator's means over 10 sets (29.5, 28.35, 80.8, 70.8, 73.9) lie within about 1 point of these, or 2 points for drives.
- **Cause.** Each printed share comes from one set of 200 plants, so its Monte Carlo sd is about 3 points. The frozen list compared them at printed precision (±.055 or ±.55), and its rule 1 has no Monte Carlo allowance.
  - The replicator also chose a different calibration: least squares on a .01 grid, giving NYUv2 shares .54/.46/0. That is not the source's minimax rule with a .0005 refinement. The effect is small next to the noise.
- **Matters.** No. In 40 of 40 other seeds every unit stays below the 85% bar, except one seed for the 6-block unit, which is "too few units" anyway.
  - All the paper's wording holds: "only 32.5%", "little or no better", "came near (84%)".
  - The 84 sits at the 90th percentile of its own spread. "Came near" is still fair, at about 80.5 on average.

## M756.14: PU2 p, MoGe line, after type means are removed
- **Source.** `place_units/pu2/RESULT.md:11` (.004) and `pu2/result.json:25` (p = .0035, that is 7/2000).
  - The p comes from PU1's `pair_test`: the share of 2,000 permuted η² at or above the observed one, without +1.
  - One `default_rng(1)` serves the tests in sequence (raw MoGe, raw Uni, then (a) MoGe).
- **Runs.**
  - `pu2_seeds.py 200` reproduces .0035 in the registered sequence.
  - 200 fresh seeds give a mean of .0039 (sd .0013).
  - `pu2_bigperm.py 1000000` gives a long-run p of **.0037** (k = 3,740 of 1,000,000; se .00006). The Uni line gives 2 in 1,000,000.
  - `pu2_replicator_seeds.py` replays the replicator's seeds (1 and 2001 to 2009) and gets its k values exactly (11, 9, 9, 17, 13, 17, 4, 8, 6, 9; mean .0052). Another 300 seeds of the same scheme give a mean of .0038.
- **Cause.** Permutation noise: the replicator's 10 seeds happened to fall high. Its +1 convention (k+1)/2001, which is not in PU2's rule, adds .0005.
  - The observed η² (.6269) agrees exactly between source and replicator.
- **Matters.** No. The printed .004 equals the long-run value rounded, and p stays far below .05.

## M758.w4: 5.1 < half of 13.7
- **Source.** `audits/A3_claims/followups/CV1/run.out.txt:18` (+5.1 [−3.6, +12.5]) and `experiments/X15_benchmark_check/RESULT.md:37` (13.7%).
- **Cause: LIST_ERROR.** The paper states a bound ("less than half"). The list stored 0.5 as a point and compared it with the ratio .372.
  - The check is 5.1 < 6.85, or 5.09 < 6.85 as recomputed, and it is true.
- **Matters.** No.

## M758.w7: "for the other four nothing is shown"
- **Source.** `CV1/run.out.txt:28,81`: UniDepthV2-L own-constant gain −2.6 [−5.9, +0.0]. The upper end is **+0.005**, so it is not shown. The other three are clearly not shown.
- **Run** (`cv1_owngain_seeds.py 20`). This uses CV1's `table` gain at the 20 seeds of `edge.py` (20261223 + k), each with 10,000 draws.
  - The registered seed reproduces every interval in run.out.txt.
  - UniDepthV2-L's harm is shown in **9 of 20** seeds (upper end mean +.010, sd .034).
  - Every other model's class is the same in 20 of 20 seeds: MoGe-3, MoGe-2, Depth Pro and FoundationGeo-1.1 are shown, and Depth Pro 2 L, MetricAnything and UniK3D-L are not.
- **Cause: REDRAW_NOISE, a border case.** The replicator used 10 seeds of B = 1,000 and took the seed mean of the end (−.043, sd .109). At the paper's 10,000 draws the seed mean is +.010, so the paper's 4 is the registered value and also the seed-mean value.
  - Under D163 ("on the edge if fewer than 19 of 20 seeds") this count is **on the edge**.
- **Correction (suggested).** "for the other four nothing is shown" → "for the other four nothing is shown, for UniDepthV2-L only just (−2.6% [−5.9, .0]; harm shown in 9 of 20 sets of draws)".
- **Matters.** No claim changes. A harm for UniDepthV2-L would only strengthen "no general cure". The count needs the edge mark.

## M758.w8: largest sizes, "the one lead that falls so low is over MoGe-3"
- **Source.** `CV1/run.out.txt:65`: largest runs, basis "absorbed", MoGe-3 g 0.25 of 4, and no other baseline has an absorbed lead. CV1's "absorbed" means not shown over b + c and a remaining point of ≤ 6.85 (`CV1/RULES.md:21-22`).
- **Run** (`cv1_largest_seeds.py 20`, `cv1.table` on `LARGEST`). The absorbed lead is FoundationGeo-1.1 over MoGe-3 g + c, **6.71 [−6.75, 18.36]**.
  - Its raw lead is 12.87 [+.50, 23.48], and it is shown raw in 20 of 20 seeds (lower end mean .36, sd .19; the replicator's 7 of 10 came from B = 1,000).
  - The count is exactly 1 in 20 of 20 seeds.
  - No lead falls to ≤ 5.09 in any seed. Six leads are lost when "not shown" is the basis.
- **Cause: AMBIGUOUS_TEXT.** "That low" / "so low" leaves the threshold unstated. The paper means CV1's ≤ 6.85 ("less than half of the gap"). The replicator's primary reading was ≤ 5.09 (Depth Pro 2 L's lead), which gives 0; its stated alternative gives 1.
- **Correction (suggested).**
  - "the one lead that falls so low is over MoGe-3" → "the one lead that falls below half that gap (6.85 points) is FoundationGeo-1.1's over MoGe-3 (6.7% [−6.8, 18.4])".
  - Likewise, earlier in the paragraph, "none falls that low" → "none falls below 6.85 points".
- **Matters.** No verdict changes. The wording fixes a reading under which the count would be 0, or 5 to 6.

## Files
- `pu1_control_seeds.py` with `.out.txt` and `_out.json`
- `pu2_seeds.py`, `pu2_bigperm.py`, `pu2_replicator_seeds.py`, each with `.out.txt`
- `cv1_owngain_seeds.py` with `.out.txt` and `_out.json`
- `cv1_largest_seeds.py` with `.out.txt` and `_out.json`
