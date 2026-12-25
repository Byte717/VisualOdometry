# G08b_s8_whole_text__b: blind recomputation notes

60 rows (lines 578, 590, 594, 609, 615, 619, 621, 643, 645, 647, 649). All computed; none "cannot". Return value: `recomputed.json`.

## Data
- Whole photos: `results/x22/records.jsonl.gz` (frame W, cameras U and K; frame L = loader cut on 179 photos; frame R = KITTI whole photo made smaller, Uni models). All 3,554 photos have errors for all five models and both cameras.
- Cut photos: published errors `results/dimed_errors/errors_44runs.npz` (runs `<model>` and `<model>_withK`). DIODE whole = published (not run again).
- X17: `results/x17/records.jsonl` (40 KITTI photos, 28 drives).
- Places from file names: NYUv2 id//8 (157), KITTI drive (28), ETH3D scene (10), iBims-1 photo (100), DDAD frame//80 (50), DIODE stored scan (20), HAMMER scene (7). These are the Table 4 counts, and they give the same partition as the X22 `place` field. The npz stores NYUv2 and DDAD per photo, so I built the blocks myself.

## Method
- e per photo as stored. |e| is averaged with photos equal within a place, places equal within a set, and sets equal. gain = 100(1 − A_model/A_ref). Harm = −gain (printed positive).
- MoGe-2 plus a constant means e + c on every photo.
- c = 2·mean(ab)/(mean a² + mean b²) over places. The MoGe line is MoGe-2 + MetricAnything and the Uni line is UniDepthV2-L + UniK3D-L. A line's error at a place is the mean of its members' place-mean signed e. c_place uses the same formula after each line's mean over places is subtracted.
- Averages of four and five models: per photo, the mean of the signed e of the models.
- Intervals:
  - Places are redrawn within each set (multinomial counts) and the sets stay fixed. The same draws are used for every quantity and for both cut and whole (paired).
  - 10 seeds × B = 1000, numpy linear 2.5/97.5 percentiles. lo/hi are the means over seeds; sd is the spread over seeds.
  - Exact intervals (every n^n draw, enumerated as compositions with multinomial weights) for c_place and its change on HAMMER and ETH3D. These feed the counts L649.w1 and L649.w2. Draws of a single place are dropped because c_place is undefined there.
- Method details the paper leaves out came from pre-run files:
  - X22 SPEC.md: control C1 uses the median |difference| over the 179 photos.
  - X22 SHARED_RULES.md: unknown camera is the main reading, and the cut and whole comparisons use the same draws.
  - X6 PROTOCOL.md: the constant is added to e.

## Readings (primary; alternatives in recomputed.json)
- **L621.3 / L621.w1.** Median over the 179 pooled photos of |e_L − e_pub|, per model and camera. The maximum is .000515 (MetricAnything and FoundationGeo-1.1, unknown camera). Strictly ≤ .0005, that is 3 of 5 models; rounded to four decimals, it is 5 of 5.
- **L621.4 / L621.5.** Median |e_W − e_pub| over the 179 photos, both cameras: min .0180, max .0397.
- **L645.3.** Random draws (the paper does not call this interval exact). The exact interval is given as an alternative.
- **L645.12 / L645.13 / L645.w1.** NYUv2 shift = place-equal mean of signed e, whole minus published cut.
- **L647.1 / L647.2 / L647.15 / L647.17.** True camera. **L647.3.** Unknown camera.
- **L647.5.** Point = whole photos (.1124). Cut (.1122) is given as an alternative.
- **L647.11–L647.14.** The leave-one-set-out constant is the minimiser of the paper average |e + c| (a weighted median) on the other six sets, using whole photos and unknown camera. DIODE (published) is among both the fitting and the target sets. The rule is not stated; alternatives are the mean rule, the pooled median, six run sets only, and fitting without DIODE.
- **L647.19 / L647.20.** Median over the 652 KITTI photos of |e_R − e_W|, unknown camera.
- **L649.13–L649.16.** Unknown camera, seven sets, block places. Alternatives are the true camera and NYUv2/DDAD photos as places.
- **L594.3.** The raw file of the older 191-photo runs was not found without opening code. The count of 40 comes from the X17 records: each photo there carries the older run's error ("old").
- **L619.2 / L619.3.** Stored size taken from the `fed` field of frame-W records.
- **L619.w2–L619.w4.** Taken from the pre-run X22 SPEC.md and `results/x22/log.txt` (one job per model and stage).

## Files read
- PAPER_DRAFT.md, LIST.md, LIST.json, recompute/TASKS.json
- results/x22/{records.jsonl.gz, log.txt, SHA256.txt, .gitignore}
- results/dimed_errors/{errors_44runs.npz, README.md}
- results/x17/{records.jsonl, log.txt}
- experiments/X22_table5_uncut/{SPEC.md, SHARED_RULES.md}
- experiments/X6_claim1/odds_exposed_errors.json.gz (top-level keys only)
- grep for "constant" lines in experiments/X6_claim1/PROTOCOL.md and experiments/R4_final/PROTOCOL.md

No RESULT, judge, *.out.txt, NUMBERS.md, code, or other replicators' folders were opened.

## Scripts
load.py, counts.py, middle.py, stats.py, assemble.py. Outputs: counts.json, middle.json, stats.json, recomputed.json.
