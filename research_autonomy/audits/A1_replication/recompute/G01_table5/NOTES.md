# A1 blind replication, group G01_table5 (Table 5 and its notes), 81 rows

Results: `recomputed.json` (all rows; same content as the return value). Scripts: `compute.py` (all numbers, writes `raw_results.json`), `assemble.py` (maps numbers to row ids, writes `items.json`), `finalize.py` (writes `recomputed.json`). CPU only, about 45 s.

## Method (protocol P)
- Data: `results/dimed_errors/errors_44runs.npz`, per-photo e = median ln(pred/true) of 44 published runs of [1], 4,325 loader-cut photos, used as stored.
- E = mean over sets of (mean over places of (mean over photos in the place of |e|)).
- Places: NYUv2 = photo number // 8 (157); DDAD = frame number (from `val/<frame>/<camera>`) // 80 (50); DIODE = stored scan (20); iBims-1 = each photo (100); ETH3D, KITTI, HAMMER = stored scene or drive (10, 28, 7).
- Seven sets NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. "Without DIODE" = the other six, sets equal over six.
- Gain % = 100*(1 - E_model/E_ref). The constant = e + .0407 on every MoGe-2 photo (unknown or true camera as the column says).
- Intervals: 10 seeds (101 to 110) x B = 1000. Each draw redraws P_s places with replacement within each set (sets fixed). One draw is shared by every run in every comparison of that seed. Percentile 2.5/97.5 (numpy linear). lo/hi = mean over seeds; lo_sd/hi_sd = sd over seeds. These are not exact intervals, because the statistic pools seven sets.
- Harm rows (L16.6, L297.2, L353.1) are returned as -gain, with the interval [-hi, -lo].

## Readings (fixed before comparing with printed values)
- **Own constants (O).** k(model, held-out set) = minus the weighted median of e over the other six sets (five without DIODE). The weights are the paper's: photos equal within a place, places within a set, sets equal. So k minimises the paper's own weighted mean |e + k|. Each k is fitted once and held fixed in the redraws. MoGe-2, the reference, gets its own constants the same way. Two alternatives are reported per row: the constants refitted inside every draw, and k = minus the weighted mean of e (held fixed).
- **Run names (R).** These name mappings are my own reading; no file I read states them. Largest Depth Pro 2 (H+) = `depthpro2_h`. Depth Pro 2 L = `depthpro2`, because the s, b and h sizes carry suffixes and L has none. MetricAnything = `metricanything_pointmap`. UniK3D-L = `unik3d`. UniDepthV2-L = `unidepth_v2`. FoundationGeo-1.1 = `foundationgeo`. MoGe-2 = `moge2`. True camera = `*_withK`.
- **The 18 runs (S).** Every run other than MoGe-2 that exists both without and with the true camera. `metric3d_v2` and `metricanything_depthmap` exist only without it and are not counted. This gives 6 Table 5 rows, 4 large runs (`depth_pro`, `moge2_vitl_normal`, `moge3`, `moge3_vitg`) and 8 smaller sizes (`_s`, `_b`, `_vits`, `_vitb`). It is consistent with line 651: 23 true-camera runs = MoGe-2 + 18 + 4 that exist only with the true camera.
- **L285.w5.** "Worse" is read as a point gain below 0, which gives 8. The alternative, an interval wholly below 0, gives 7 (`unik3d_vitb` is not wholly below 0).
- **L287.w1.** I counted the intervals of columns 1 and 2 (the constant row in column 1, six model rows in columns 1 and 2) that exclude 0 on seven sets and include 0 on six. Four flip: UniK3D-L col 1, Depth Pro 2 L col 1, UniDepthV2-L col 1 and col 2. Two of the six-set lower ends sit near 0 (UniK3D-L -0.05, sd .66; Depth Pro 2 L -0.43, sd .37).
- **L291.4 to .7.** These are taken over the 18 runs whose column-1 lower end is > 0. That gives five runs: `depthpro2_h`, `metricanything_pointmap`, `unik3d`, `foundationgeo`, `depthpro2`. Values are returned unrounded.
- **L285.5 (.141).** Computed on the published MoGe-2 run.

## Place-count check (asked by the task)
The stored `pl` labels do not give Table 4's place counts on two sets: they give one place per photo on NYUv2 (654) and DDAD (1,000), against Table 4's 157 and 50. The paper's block rule reproduces 157 and 50 exactly. The other five sets match Table 4 from the stored labels.

## Ambiguities
- How the own constants are fitted is not stated: neither the criterion nor whether they are refitted inside the draws. See reading O.
- The mapping from run names to paper names is not stated in any file I read. See reading R.
- The 18 runs are not listed. See reading S.
- It is not clear whether "worse" in L285.w5 means the point or the interval.
- The L287.w1 count is sensitive to the draws.

## Files read
- `audits/A1_replication/recompute/TASKS.json`, key G01_table5 only.
- `audits/A1_replication/LIST.json`, rows of G01_table5 only.
- `audits/A1_replication/LIST.md`, lines 1-36.
- `reports/PAPER_DRAFT.md`, lines 1-125, 200-300, 349-355, 372-376, 455-463, 510-545 and 618-667.
- `results/dimed_errors/README.md`.
- `results/dimed_errors/errors_44runs.npz`.
- My own extract of the 81 rows, in the scratchpad.

I did not open NUMBERS.md, any code of the repository, any *.out.txt, any RESULT, RULING, judge or verdict file, or any other replicator's folder.
