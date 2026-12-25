# G12_s7_truth__b: blind recount of S7 (check made afterwards)

78 rows: 61 computed, 17 cannot. Values in `recomputed.json`, with the per-row method and ambiguity.

## Method
- `s7_counts.py`: joins the raw key `experiments/X14_old_truth/result/key.json` to the raw answers `answers/{a,b}1-5.csv`. Reader a's answer is at drawing number `r1` and reader b's at `r2`. It counts, per set: photos without a planted fault (right by both, cannot say by both, wrong by both, wrong by one with cannot say from the other), planted faults found per size and per reader, made-up pictures, agreement over 130 drawings, faults missed by both or by one reader, turn faults found, and the median of noted size over planted size.
- "Found" means the reader calls the photo wrong and names a side within 45 degrees of the planted direction (paper line 548). In the key, direction is in image coordinates: 90 is down, 270 is up. The data fix this: 63 of 63 answers that name a side on planted photos agree with it, and 0 agree with the opposite convention.
- `s7_outcome.py` applies the decision rule of paper line 548 to each set. The program rule ("can take fits away") comes from SPEC.md section 6: a common up-down move of half of size 1 or more takes "fits" away. The common move is the median of the per-photo vertical moves in `result/shift.json` 'photos', over the unplanted S7 photos. The script also tests whether the outcome survives the two slips: the memory-slip photo is the 19 px RELLIS-3D photo (paper line 566), and the second slip is not identified, so every other answer is tried. The result is 10 of 10 sets unchanged in all 522 combinations.
- Planted size-1 px come from paper Table S4. Reader sizes are given in % of a 392 px enlarged box. They are converted to photo px with box = photo width / 9, inferred from units.json `limit.px` (3% of a box) on all ten sets; the paper does not state the box size. A photo's size is the mean of the two notes (SPEC.md 5).
- `pilot.json` (raw trial answers of the maker) supplies the RELLIS-3D trial rows.
- `along_interp.py`: alternatives only. It interpolates the stored per-set curve, which is not raw data.
- `assemble.py` writes `items.json` and `recomputed.json`.

## Cannot (17)
- Misfit that matters (L253.5, L566.6), the sideways share (L544.8) and the RELLIS-3D share .31 (L566.8). The method uses 24 other photos per set, which are not identified anywhere. size.json holds only per-set curves and does not store their px grid. units.json holds the answers themselves.
- Camera off along the view (L568.3-5). along.json is a per-set curve, not raw data. Interpolated values are given only as alternatives.
- DDAD trial 2 of 9 (L546.1, L546.2). The other trial readers' answers are only in CHANGES.md (forbidden) or on iLab (not logged in). pilot.json has 3 size-1 DDAD readings by one reader, 0 found.
- L546.7 (2.5 px inside): only a per-set median in drawn px is stored (inside.json). The converted value is given as an alternative: 2.50.
- Simulation (L570.1, .3, .6): the reader model is unspecified, no per-run records are stored, and try.txt is forbidden.
- Record claims that no stored data can show: L544.w7 (no person looked), L574.w1 (memory loss), L574.w3 (brightened cut-outs), L574.w4 (no answer changed).

## Place counts
In the S7 key each set has one unplanted photo per distinct place. On ETH3D, HAMMER and FIORD the sample holds every place: 10, 7 and 4, which agrees with Table 4. The other seven sets are samples (13 or 5 places), so their Table 4 counts cannot be checked here. On the entries checked, NYUv2 place labels equal the photo number // 8 and DDAD labels equal the frame number // 80, as section 3.1 says.

## Readings and ambiguities
See `ambiguities` in `recomputed.json`. In short:
- L572.9 and L572.10: .98 and 1.00 are paired "respectively" with the readers who found 14 and 15 faults.
- L572.11 and L572.13: the median-of-photos reading of the program's common move (the paper does not say how per-photo moves are combined).
- L572.1: "same verdict" means the same category.
- L574.1: the second slip cannot be identified.

## Disclosure
During structure checks, these stored per-set answers were displayed: units.json (RELLIS-3D entry), along.json (NYUv2 entry), and the common moves in result/shift.json (KITTI, DDAD). None was used as a result.

## Files read
TASKS.json; LIST.json (my rows); LIST.md lines 1-60; PAPER_DRAFT.md lines 67-125, 226-264, 345-372, 515-578; X14 SPEC.md, READER.txt, answers/*.csv, result/key.json, result/shift.json, pilot.json, units.json, size.json (structure only), along.json, inside.json, shift_test.json (structure only). Not opened: NUMBERS.md, any .py of the repository, any *.out.txt, result/table.txt, result/words*.json, RESULT.md, try.txt, CHANGES.md, run.sh, count.py.
