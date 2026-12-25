# G12_s7_truth__a: blind recount of Table S4 (S7) and its caption

83 rows: L550.1, L550.w1, L550.w2 and the Table S4 rows on lines 554 to 563 (Photos, the four "No fault planted" counts, Planted size 1, Planted double, Misfit that matters). None of these rows has a bootstrap interval.

## Method
- **Counts (`count_s4.py` → `counts.json`).** Raw answers are in `experiments/X14_old_truth/answers/a1-a5.csv` (reader 1) and `b1-b5.csv` (reader 2). Each file covers 26 drawing numbers, and each reader covers all 130 drawings. The answers are joined to `result/key.json` through `r1` and `r2`. The pairing a↔r1, b↔r2 is confirmed by the sizes the two readers noted on planted photos, which are nearly identical.
  - Photos = drawings with role "real".
  - The four "No fault planted" counts come from the pair of verdicts on each real photo.
  - Found = verdict "wrong" and a side within 45 degrees of the planted direction, counted inclusively. In the key, 90 = down and 270 = up, in image coordinates. This was confirmed on the planted made-up pictures. Side words map to 0, 45, …, 315 degrees. outward, inward and mixed never match.
- **Misfit that matters (`misfit.py` → `misfit.json`).** Per-photo values are not stored, either locally or in the iLab copy. The only stored input is the per-set curve in `size.json`: the scatter, as RMS over 24 left-out photos, of e when each place's depth is moved by g px.
  - The grid g = 1, 2, 4, 8, 16, 32, 64, 96 is inferred, not stored. At small shifts the curve values double, the last step is ×1.5, and the paper says "over 96".
  - Primary reading, chosen before comparing: kind "turn" (all points alike), variant "push", column "up_down", target S from Table 4 as printed, linear interpolation in pixels.
  - If the curve stays below S up to 96 px, the result is "over 96", reported as 96 with the meaning "lower bound".
  - Alternatives: the other kinds and variants, the all-direction column, log-log interpolation, and the KITTI limit .041.
- **L550.1** is arithmetic: 2 photos × 2 readers = 4. The raw data agree: there are 2 planted photos per set and size, with 2 readings each.

## Results (primary)
| Set | Photos | No fault: R/R, C/C, W/W, W/C | Size 1 | Double | Misfit, px |
|---|---|---|---|---|---|
| NYUv2 | 5 | 5/0/0/0 | 4 | 4 | 57.27 |
| iBims-1 | 5 | 5/0/0/0 | 4 | 4 | over 96 |
| DIODE | 5 | 5/0/0/0 | 4 | 4 | over 96 |
| KITTI | 13 | 13/0/0/0 | 2 | 4 | 6.26 |
| DDAD | 13 | 13/0/0/0 | 2 | 3 | 5.81 |
| RELLIS-3D | 13 | 2/6/3/2 | 0 | 2 | 8.67 |
| ETH3D | 10 | 10/0/0/0 | 2 | 3 | 37.78 |
| HAMMER | 7 | 5/2/0/0 | 2 | 4 | over 96 |
| ZEDD | 5 | 4/1/0/0 | 2 | 3 | over 96 |
| FIORD | 4 | 3/0/1/0 | 2 | 4 | 52.35 |

No real photo got right/cannot or right/wrong on any set.

## Readings and ambiguities
- "Within 45 degrees" is read as inclusive. This matters only for FIORD at double size, where both answers were exactly 45° off: 4 counts inclusive, 0 strict.
- RELLIS-3D "wrong by both" uses the answers as stored and gives 3. The paper's slip reclassification would give 2, but the answer files do not mark the slips.
- Misfit rows depend on the following, none of which is stored or stated:
  - the inferred grid
  - the choice of kind, variant and column
  - the interpolation rule

  The recomputation checks only the inversion step and the target, not the simulation behind `size.json`. The alternatives are listed per row in `recomputed.json`.
- ETH3D, HAMMER and FIORD use all their places in S7, so the source of the "24 other photos" is not stated.

## Checks
- The two readers gave the same verdict on 123 of 130 drawings.
- Both readers got all 10 made-up pictures right.
- The real photos come from distinct places.
- ETH3D 10, HAMMER 7 and FIORD 4 equal all their places. Their planted photos come from places already among the real photos.
- The place counts of Table 4 match the place labels in `results/dimed_errors/errors_44runs.npz` for NYUv2 (157 blocks of 8), DDAD (50 blocks of 80), iBims-1 (100), DIODE (20), ETH3D (10), HAMMER (7) and KITTI (28). RELLIS-3D, ZEDD and FIORD are not in that file.

## Files read
See `files_read` in `recomputed.json`. Main inputs:
- the paper (§3, Table 4, lines 249-253, 352, S5 Intervals, S7)
- `LIST.json` (own rows) and `LIST.md` (Tolerances, Blindness)
- `TASKS.json`
- X14 `SPEC.md`, `READER.txt`, `answers/*.csv`, `result/key.json` and `size.json`
- `units.json`, `shift_test.json`, `inside.json`, `pilot.json` and `along.json`, structure only, not used
- the `errors_44runs.npz` place labels
- iLab directory listings only

Forbidden files (RESULT.md, table.txt, words*.json, try.txt, CHANGES.md, *.py of the repository) were not opened.
