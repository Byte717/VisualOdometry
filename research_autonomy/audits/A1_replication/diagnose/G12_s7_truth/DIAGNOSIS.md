# A1 diagnosis: G12_s7_truth, Table S4, column "Misfit that matters, pixels"

Rows: L554.9 (NYUv2), L557.9 (KITTI), L558.9 (DDAD), L559.9 (RELLIS-3D), L560.9 (ETH3D), L563.9 (FIORD). All six were classed DIFFERS. Replicator task: G12_s7_truth__a.

## Summary

There is one cause for all six rows: the interpolation rule. The paper prints exactly what its source gives. The source and the replicator start from the same stored curve, the same shift grid, the same curve kind and the same target. They differ only in how they read the crossing between grid points, and the paper does not say which rule it used.

- **Source rule.** `size.py::cross` draws a straight line in log pixels (y linear, x logarithmic).
- **Replicator rule.** The replicator draws a straight line in pixels.

The stored curve doubles with every doubling of the shift. The ratio y(2p)/y(p) is 1.92 to 2.15 on all six sets from 1 to 16 px. In other words the scatter is proportional to the shift, and a straight line in log pixels does not fit a curve of that shape.

**Leave-one-out check.** I predicted each interior grid value from its two neighbours under each rule (all ten sets, n = 60):

| Rule | Median absolute error | Mean error |
|---|---:|---:|
| Source rule (straight line in log px) | 25% | +25% |
| Straight line in px | 1.2% | — |
| Straight line in log px and log scatter | 1.2% | — |

The source rule overshoots, so its crossings come out 2 to 6% too small. That holds on NYUv2, KITTI, DDAD, RELLIS-3D and FIORD, where every other reading agrees within about 1 to 2%: two-point linear, two-point log-log, and four smooth curves through all grid points (PCHIP and natural cubic spline, in log-log, linear and semi-log space).

ETH3D is the exception. Its curve bends in the bracket (ratio 1.615 from 32 to 64 px), so the readings spread more:

| Reading | Crossing, px |
|---|---:|
| Source rule | 36.3 |
| Smooth curves | 36.7 to 36.9 |
| Log-log | 37.3 |
| Replicator (linear) | 37.8 |

The source is a little low and the replicator is a little high.

Changing the rule changes no verdict or outcome of the paper.

## Source and its method

- **Values.** `experiments/X14_old_truth/units.json`, field `needed.turn`:
  - NYUv2 55.3 (line 116)
  - KITTI 5.9 (line 46)
  - DDAD 5.5 (line 81)
  - RELLIS-3D 8.5 (line 11)
  - ETH3D 36.3 (line 151)
  - FIORD 49.7 (line 326)

  The paper prints 55, 5.9, 5.5, 8.5, 36 and 50, which is these values rounded. So there is no transcription error. Table S4's HTML comment cites only `result/table.txt` and `SPEC.md`, and NUMBERS.md has no row for this column.
- **Code.** `size.py::units` (line 123) takes the stored curve `size.json[set]['turn push']['up_down']`. That curve is the scatter over 24 left-out photos of the photo's median-error shift ("push", models with 10% scatter inside a photo), with turn moves up and down by PX = 1, 2, 4, 8, 16, 32, 64, 96 px. The target is `matters`: .053, .046, .034, .039, .041 and .076, equal to Table 4. The code takes `need = cross(px, y, matters)`, and `size.py::cross` (lines 101-106) interpolates `np.exp(np.interp(want, [y0, y1], log [px0, px1]))`, a straight line in log px.
- **Data.** I recomputed with the source rule from the stored `size.json` and got 55.32, 5.913, 5.474, 8.480, 36.265 and 49.727. These are equal to `units.json`, so the data does not differ.
- **The replicator's other choices.** The grid g = 1…96 (which it inferred), the curve (turn, push, up_down) and the target (Table 4, also for the † set KITTI) all match the source. The "24 other photos" are photos outside the S7 sample (`sample.left_out`, one per place first). On ETH3D and FIORD they come from the same places, which agrees with "other photos" in the caption. None of this causes a difference.

## Per row

| Row | Set | Printed | Source (`units.json`) | Source rule, recomputed | Linear (replicator) | Log-log | Smooth curves | Cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| L554.9 | NYUv2 | 55 | 55.3 | 55.32 | 57.27 | 57.29 | 57.8–58.7 | SOURCE_ERROR |
| L557.9 | KITTI | 5.9 | 5.9 | 5.913 | 6.256 | 6.259 | 6.25–6.26 | SOURCE_ERROR |
| L558.9 | DDAD | 5.5 | 5.5 | 5.474 | 5.810 | 5.827 | 5.85–5.87 | SOURCE_ERROR |
| L559.9 | RELLIS-3D | 8.5 | 8.5 | 8.480 | 8.672 | 8.669 | 8.67–8.68 | SOURCE_ERROR |
| L560.9 | ETH3D | 36 | 36.3 | 36.265 | 37.78 | 37.26 | 36.7–36.9 | AMBIGUOUS_TEXT |
| L563.9 | FIORD | 50 | 49.7 | 49.727 | 52.35 | 52.45 | 52.6–53.1 | SOURCE_ERROR |

**Why SOURCE_ERROR for five rows.** The rule is a documented choice in the code ("straight line in log px"), not a coding slip. But the source's own stored grid values contradict it. Near the bracket of each of these five sets it mispredicts held-out grid points by +15 to +32%, while the linear and log-log rules miss by 0 to 9%, mostly by under 2%. So the printed crossings are biased low beyond the printed precision, by 2–3 px on NYUv2 and FIORD and by 0.2–0.4 px on the road sets. The replicator made no error: its primary reading is within about 1% of every reading that fits the curve.

**Why AMBIGUOUS_TEXT for ETH3D.** The curve is concave in the 32–64 px bracket, so there:

- the source rule overshoots at 32 px by +8.6% but is right at 64 px (+0.9%);
- the linear rule undershoots by 7 to 9%.

The best estimate from smooth curves is 36.7 to 36.9 px. The printed 36 (36.3) is about 0.5 px low, and the replicator's 37.8 is about 1 px high. The text does not fix the rule, and neither reading is clearly wrong. A stated rule (see below) gives 37.

What I could not check: the simulation itself was not re-run between grid points. The depth maps are on the cluster, not on this Mac. The verification rests on the shape of the stored curve.

## Corrections

1. **Add the method to the Table S4 caption.** After "worked out on 24 other photos per set", add: "with moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels; between them, by a straight line in log pixels and log scatter". This rule has the best leave-one-out fit, and for five of the six rows it rounds the same as linear interpolation.
2. **Replace the values in the "Misfit that matters" column.** Leave the "Size 1" column as it is, because those are the sizes that were planted.

   | Line | Set | Old | New |
   |---|---|---|---|
   | 554 | NYUv2 | `\| 9.6 \| 55 \| fits \|` | `\| 9.6 \| 57 \| fits \|` |
   | 557 | KITTI | `\| 5.9 \| 5.9 \| cannot be judged \|` | `\| 5.9 \| 6.3 \| cannot be judged \|` |
   | 558 | DDAD | `\| 5.5 \| 5.5 \| cannot be judged \|` | `\| 5.5 \| 5.8 \| cannot be judged \|` |
   | 559 | RELLIS-3D | `\| 8.5 \| 8.5 \| cannot be judged \|` | `\| 8.5 \| 8.7 \| cannot be judged \|` |
   | 560 | ETH3D | `\| 15.4 \| 36 \| cannot be judged \|` | `\| 15.4 \| 37 \| cannot be judged \|` |
   | 563 | FIORD | `\| 15.4 \| 50 \| cannot be judged \|` | `\| 15.4 \| 52 \| cannot be judged \|` |

3. **Follow-on changes outside these six rows.** The same rule is used in `count.py::weigher` ("as in size.py"), so these numbers move too:
   - Line 253: "only from 55 pixels on" → "only from 57 pixels on".
   - S7, "What it says": "There 8.5 pixels up or down would matter" → "There 8.7 pixels up or down would matter".
   - S7, "What it says": "a share of .31 of the place part" → "a share of .28 of the place part". With linear or log-log interpolation the second-count share is .275 or .276, and the first count is 1.69 instead of 1.86. I reproduced the source's 1.862 and .306 with the source rule.
   - Optionally add to the caption: on KITTI, DDAD and RELLIS-3D, size 1 was meant to equal the misfit that matters but was worked out with the coarser rule. By the corrected curve it gives .89, .89 and .96 of the place part (the source rule says 1.0).

## Does it matter?

No verdict or claim changes:

- The outcome words in Table S4 come from the readers' counts.
- The "fits" border at 4.8 px for NYUv2 comes from the 1.5%-of-width cap, which is untouched.
- The hypothetical "does not fit, by a size that matters" on RELLIS-3D still clears the .25 border (.28), so "would hold only just" stays.
- "About 6 pixels" for KITTI and DDAD at line 253 stays true (6.3 and 5.8).
- "55 pixels or more" becomes 57, which makes the conclusion that the check takes away little doubt slightly stronger.

## Files

All in this folder:

- `check.py`, `check.out.txt`, `check.json`: crossings under each rule, leave-one-out over all sets, per-doubling ratios, and the RELLIS-3D share under each rule.
- `smooth.py`, `smooth.out.txt`, `smooth.json`: per-set leave-one-out at the bracket ends, and crossings of smooth curves.

Both scripts ran on the CPU with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`.
