# N8_tableS8_b: blind recomputation notes (50 rows, lines 743-758 of PAPER_d11b.md)

Scripts (all here): `common.py` (loaders, place maps), `s9_table.py` (Table S9 rows 743-751), `sim.py` (coverage and effective places, line 756),
`pu2_test.py` (room-type test, line 756), `cv1.py` (eight models as the older one, line 758), `x15gap_draws.py` (13.7 gap; 20 draw sets),
`assemble.py` -> `recomputed.json`. Run with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I <script>`; total CPU about 3 minutes.

## Data and checks
- Cut photos: `results/dimed_errors/errors_44runs.npz` (runs without suffix = unknown camera, `_withK` = true camera).
- Whole photos: `results/x22/records.jsonl.gz`, frame W, camera U/K, for six sets; DIODE from the npz (the loader changes nothing there; X22 SPEC).
- Paper places reproduce Table 4: NYUv2 157 (n//8), KITTI 28, ETH3D 10, iBims-1 100, DDAD 50 (frame//80), DIODE 20, HAMMER 7.
- Alternative units: NYUv2 215 rooms (room ids from PU1's private scratch file, read in place, not copied), n//32 = 46, n//256 = 6;
  DDAD 50 scenes (X20 `scene_list.json`; agrees with `ddad_val_scene_map.csv` except the duplicate), 23 drives (`scene_drives.json`), frame//320 = 13.
  Duplicate DDAD photo: in alternative maps it takes the unit of val/000148 (PU1 RULES; not in the paper); literal alternative reported.

## Method (paper section 3 unless noted)
- |e| averaged photos-in-place, places-in-set, sets equal; gain = 100(1 - M_a/M_b); constant = e + .0407.
- Intervals: places redrawn with replacement within each set, same draws for all models; 95% percentile; 10 seeds x B=1000; mean and sd over seeds.
- c, c_place, average-against-better-line: lines MoGe = (MoGe-2, MetricAnything), Uni = (UniDepthV2-L, UniK3D-L), line error at a place = mean of members;
  weighted moments with draw counts; better line chosen again in each draw.
- 6-place NYUv2 rows: primary = redraw; exact enumeration (462 multisets) as alternative (the paper does not say which).

## Readings taken from pre-run rules files (method only; flagged in 'ambiguity')
- Line 756 simulation and effective places: PU1 `place_units/RULES.md` (two-level plant, eta^2 calibration within .03 or closest, 90% interval from 10,000 redraws,
  200 plants, N_eff = n V_indep / V_true). Closest-pair criterion (least squares) and the .01 grid are my choices. Point = mean over 10 sets of 200 plants.
  NYUv2 calibration misses the measured eta^2 by more than .03 (plant .79/.55 vs .84/.52); DDAD within .03.
- Line 756 p values: PU2 `pu2/RULES.md` variant (a): room means minus type means, neighbour pairs by rank//2, eta^2, 2,000 permutations, p = (k+1)/2001.
- Line 758: A3 CV1 `RULES.md` (own constant = weighted median of -e over the other six sets, refitted in each draw) and X15 `RULES.md` part B
  (smallest visible gap = 100 H / max Q, t-based half range, median over 28 pairs).

## Ambiguities
- Which unit the "Rooms, scenes or drives" column uses per row (primary: rooms+scenes; rooms+drives for the "drives" row).
- "falls that low" / "so low" (primary: lead over b+c <= the recomputed Depth Pro 2 L lead 5.09; alternative: CV1 "absorbed", <= 6.85 and not shown;
  M758.w8 is 0 under the primary, 1 under the alternative: FoundationGeo-1.1 over MoGe-3 g, 6.71).
- M758.w7: UniDepthV2-L's own-constant harm is on the border (upper end -.04, sd .11; below 0 in 6 of 10 seeds): 3 by the seed-mean rule, 4 if counted not shown.
- M758.w4 is a bound: returned the ratio 5.1/13.7 = .372 (< .5).

## Files read
See the files_read list in the StructuredOutput / recomputed.json caller. No NUMBERS.md, no code/ files, no *.out.txt, no RESULT/LEDGER/verdict files were opened.
