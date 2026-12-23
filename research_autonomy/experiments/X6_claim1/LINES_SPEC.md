# Where does averaging stop helping, counted in model LINES?
Written by the lead 2026-12-23 12:33 EST, before any number of this analysis was computed. Design help for the claim 1 plan (D42). **Exposed photos, public results, no mark, no claim.**

**Source.** `hljiang/DIMED` at `4e0fb8cb` (CC BY 4.0), `results/main/<run>/<set>.jsonl`, already on the Mac. e = -ln(metric_scale), positive = too far. Sets, grouping into places and the locked ETH3D scenes to drop: exactly as in `experiments/R1/r10_dimed.py` (`SETS`, `GROUPED`, `group`, `locked`). Only photos present for every model used.

**Lines (fixed now).** A line is a set of models that share weights, a training start, or a maker.
| Line | Models |
|---|---|
| MoGe | moge2, moge3, metricanything_pointmap, foundationgeo |
| Uni | unidepth_v2, unik3d |
| Depth Pro | depth_pro, depthpro2, metricanything_depthmap |
| Metric3D | metric3d_v2 (largest) |
| Depth Anything 3 | da3_metric |
| DepthVLM | depthvlm |
Exact run names are taken from the folder. If a source shows that a model belongs to another line, say so and give both results; the table above stays the main one.

**Two conditions.** K: true camera given (`_withK` runs), all lines that have one. U: no camera, all lines that have one.

**Quantities.** Each line's answer = mean of e over its members ("line average"). Also with one member per line: the first one named in the table, except Depth Pro 2 for the Depth Pro line.
1. For k = 1 up to the number of lines: mean |e| of the average over k lines, averaged over all subsets of size k. Photos equal in a place, places equal in a set, sets equal. 2,000 draws of places inside each set, 95% intervals.
2. The same after each line's set average is set to the mean over lines (place part only).
3. Shared share c/v: mean product of signed errors of two different lines over the mean square of one line, per set and over all sets.
4. Expected curve if errors were unrelated beyond the measured set averages: root of (c0 + (v - c0)/k), where c0 is the shared part that comes from set averages alone; and the curve with the measured c.
5. Gain of the k-th line over k - 1 lines, in %, with interval. "Flat" = upper end of that interval below 3%.
6. The same curve over MODELS in the frozen order metricanything_pointmap, foundationgeo, unidepth_v2, unik3d, moge2, so that the difference between lines and models is visible.

**What it can say.** Where the curve goes flat on seven well-known sets that several of these models have seen in some form. It cannot confirm anything about new places.
