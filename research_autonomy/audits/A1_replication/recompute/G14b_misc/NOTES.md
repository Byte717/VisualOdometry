# A1 blind replication, group G14b_misc (41 rows)

Files here: `recompute_g14b.py` (all computations, writes `values.json`), `build_return.py` (writes `recomputed.json`), `raw/` (two per-photo files copied read-only from iLab: K3's `dev.jsonl` and `per_image.jsonl`; sha256 65d8cfc5... and 553d9af1...).
Run: `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I recompute_g14b.py && ... build_return.py`. CPU, about 20 s.

## Method by row
- **Arithmetic (L75.2, L111.*, L113.*, L465.4/.5):** from the paper's own numbers, unrounded intermediates. L75.2: 100(1 − e^−.10) = 9.52% (first order 10% as alternative). L113.11 from unrounded c (2.41%; from rounded c = .90 it is 2.53%).
- **Counts:** L141.1 = rows of `results/dimed_errors/errors_44runs.npz` (4,325). L465.1 = NYUv2 rows (654). L354.w2 = sets among the 179 loader-cut photos (frame "L") in `results/x22/records.jsonl.gz` (6; no DIODE). L457.w1 = networks in `results/x8/K50` (4). L457.w2 = training sources of siglip2_B in its fit file (MetricScenes, PanoInfinigen = 2); the MoGe-2 filter for both is from the pre-run notes, not a raw file.
- **Place check:** stored labels in errors_44runs.npz match Table 4 for KITTI 28, ETH3D 10, iBims-1 100, DIODE 20, HAMMER 7. For NYUv2 and DDAD they are per photo (654, 1000); blocks of 8 photo numbers and 80 frame numbers (section 3.1) give 157 and 50, as in Table 4. Table 1 records: ZEDD 46, RELLIS-3D 20, FIORD 4 places, 338 photos.
- **L465.2/.3 (S2 bound):** NYUv2, 654 photos, photos equal; a = mean e of moge2 and metricanything_pointmap, b = mean e of unidepth_v2 and unik3d (`_withK` for the true camera); centred on the set mean; root of the mean product (÷n). .0675 and .0558. Alternatives: places as blocks of 8 (.0533, .0443); uncentred (.0648, .0379).
- **L457.1 (S1 share):** statistic from the K50 pre-run rule (`experiments/X8/K50/AMENDMENT_1.md`, `NOTES.md`): share = b/a from p = c_set + a·t + b·E inside sets. p = mean over 5 seeds of siglip2_B's ln depth; t, E = `ln_depth_true`, `e_ens` from K3's per_image.jsonl (330 photos, 198 places, 10 sets). Weights per section 3.1 (photos equal in a place, places in a set, sets equal). Interval: places redrawn within sets, percentile, 10 seeds × 1,000. Result .626 [.236 ± .017, .977 ± .013]. Alternatives: OLS .641 [.272, .992]; places equal over all sets .764 [.383, 1.094].
- **L524.3/.4 (S5, assumed spread):** n = (z.975 + z.80)² (sd/.05)², paired z-test. The assumed spreads .15 and .40 come from the key names of `experiments/R4_final/power.json` (structure only; its values are aggregates and were not read). 70.6 and 502.3 (unrounded).
- **L524.5/.6 (S5, measured spreads):** Table 1 records (`experiments/R2/gate1_records`, RELLIS-3D motion-corrected). For each set and comparison (average of four vs MetricAnything, vs UniK3D-L): per-place mean |e|, paired difference, SD (ddof 1) / reference mean, same formula. Six values; range 247.9 to 2,254.0. The grouping per set follows power.json's key structure. Alternatives: pooled over 70 places (1,109.6 and 2,420.8); denominator = mean of both arms (307.7 to 2,581.6); one-sided (195.2 to 1,775.5).

## Cannot (11)
- L97.1, L97.w1: the condition of the UniDepthV2 one-pixel fault is only in code and decision records (closed); no per-size record.
- L354.2, .3, .4, .6, .w1: per-photo results of the settings comparison were not kept (paper's own comment); nothing found by name locally or on iLab.
- L357.1, L357.w1: no record of the repeat of the trained network outside folders named "recount" and reports, all closed.
- L457.4, L457.5: the coverage comes from a simulation whose world generator is in code only.

## Ambiguities
See `recomputed.json` ("ambiguities" and per-row "ambiguity"). Main ones: the K50 weights, the S5 test and grouping, the S5 assumed spreads (from key names), 4,325 vs 4,406 photos with locked ETH3D scenes.

## Blindness log
Opened: paper; LIST.json/LIST.md/TASKS.json; dimed README and npz; gate1 records; x22 records; K50 pred/fit files; K50 AMENDMENT_1.md and NOTES.md (pre-run); power.json key structure only; first lines of r4_C1 panel files; K3 dev.jsonl and per_image.jsonl from iLab. Grep only: X6_claim1 PROTOCOL.md, REVIEW_code.md, RUNBOOK.md, BLOCKERS.md. A grep of PROTOCOL.md for "setting" printed its line 222, which states the settings averages; those rows are "cannot" and nothing from that line is used. The file names in `results/r4_C1/recount` were listed but no file was opened. Not opened: NUMBERS.md, code/, *.out.txt, repository *.py, RESULT/RULING/summary/recount/verdict/judge files, k50.json, score.txt, selftest.txt.
