# G04_table4: blind recomputation of Table 4 (paper draft 10)

All 90 rows were recomputed from raw per-photo stores, and none was impossible to compute. The scripts are `recompute_g04.py` (which writes `stats.json`; console output is in `run_log.txt`) and `build_output.py` (which writes the long-form rows, kept as `recomputed_verbose.json`). `compact_output.py` writes the returned `recomputed.json`, whose short per-row codes ([PL], [LN], [BS], [EX], [NAN], [BL], [S], [RC]) are defined in its `ambiguities`. Run the three in that order; together they take about 2 s on CPU.

## Data and lines
- Seven benchmarks: `results/dimed_errors/errors_44runs.npz` (per-photo e, published runs of [1], loader-cut photos). Members are the unknown-camera runs `moge2`, `metricanything_pointmap` (MoGe line) and `unidepth_v2`, `unik3d` (Uni line). I take these two to be the L sizes, since the other sizes are named `_vitb`/`_vits`.
- ZEDD, FIORD, RELLIS-3D: `experiments/R2/gate1_records/{zedd,fiord,rellis}.jsonl.gz`, using the arms `moge2/U`, `metricanything_pointmap/U`, `unidepth_v2/U` and `unik3d/U`, with `e_med` as e. All four arms have the same photo ids.
- RELLIS-3D: the primary file is `rellis.jsonl.gz`, because S7 (line 566) says the laser points were corrected for vehicle motion. 193 of 200 photos differ in `rellis_nocomp.jsonl.gz`; its values are given as alternatives.
- Places. NYUv2 uses floor(photo number/8) and DDAD uses floor(frame number/80), both parsed from the stored file names. Every other set uses the stored labels: iBims-1 photo, HAMMER scene, DIODE scan, ETH3D scene, KITTI drive, and the ZEDD/FIORD/RELLIS-3D field `scene`.
- The resulting place counts match Table 4 on all ten sets: iBims-1 100, DDAD 50, HAMMER 7, FIORD 4, ZEDD 46, NYUv2 157, DIODE 20, ETH3D 10, RELLIS-3D 20, KITTI 28.

## Readings (fixed before looking at closeness)
- Line error at a place: a = mean over the place's photos of (e_MoGe-2 + e_MetricAnything)/2, and b likewise for the Uni line. Photos count equally within a place.
- Average error columns: mean of a (or b) over places, signed, in ln units.
- c and c_place follow section 3.3, with means over places. For c_place, a and b are centred on the set averages of the drawn places.
- Truth scatter: s = sqrt(mean((a−ā)(b−b̄))), which equals sqrt(c_place·(var a + var b)/2). This follows from section 3.4 and line 249: a truth error that is unrelated to the models, added to two lines that share nothing.
- † means s exceeds min over the two lines of sqrt(mean((x−x̄)²)). This holds on iBims-1, FIORD and KITTI, so L229.w1 = 3.
- Against the better line: 100·(1 − RMS((a+b)/2)/min(RMS a, RMS b)), with RMS taken over places of the uncentred place errors.
  - Primary: the statistic, including the min, is recomputed in every redraw.
  - Alternative: the better line is fixed to the one that is better on the full set.
- Intervals: places are redrawn with replacement within the set.
  - Sets with more than ten places: bootstrap with 20 seeds × B = 1000, numpy linear percentile at 2.5/97.5. I report the mean and the SD over seeds.
  - HAMMER, ETH3D and FIORD: exact, over all n^n ordered draws, enumerated as multisets with multinomial weights (7^7, 10^10 and 4^4 draws). With this weighting the five numpy percentile methods give identical ends. The unweighted-multiset reading is given as an alternative.
  - Draws made of a single distinct place leave c_place undefined, and I leave them out: 7, 10 and 4 ordered draws respectively.
- L251.14 and L251.15 take the minimum and maximum of s over the sets whose own c_place interval includes 0: FIORD, DIODE, ETH3D and RELLIS-3D. The values are .0393 (RELLIS-3D) and .0757 (FIORD).

## Self-test
The weighted percentile function matches `np.percentile` on fully expanded draw lists for n = 4 and 5, for all five methods. The multiset enumeration matches brute force over all ordered draws for n = 4 and 5.

## Files read
- TASKS.json, and LIST.json (rows of G04_table4 only).
- LIST.md lines 1–60.
- PAPER_DRAFT.md lines 60–134, 200–309, 453, 505–574 and 649.
- results/dimed_errors/README.md and errors_44runs.npz.
- experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz.
- Directory listings only for the folders `results/dimed_errors/`, `experiments/R2/` and `experiments/R2/gate1_records/`.
- Not opened: NUMBERS.md, code/, *.py of the repository, RESULT/RULING/PANEL/PROTOCOL files, gate*.json and other replicators' folders.
