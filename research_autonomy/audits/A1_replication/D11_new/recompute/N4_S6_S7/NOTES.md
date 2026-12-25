# N4_S6_S7: blind replication notes (audit D11_new)

There are 49 rows. 46 were computed and 3 could not be (M566.1, M604.w1, M604.w3). The return value is in `recomputed.json`. The scripts are `s6_diode.py`, `s7_count.py`, `gains.py` and `build_return.py`. Their outputs are `s6_out.json`, `s7_out.json` and `gains_out.json`. All runs were CPU only and took seconds.

## Method by block
- **S6 lens (M560.w1, M562.w2, M564.5-7).** M560.w1 uses the per-pair `rows` of X15 `lens_result.json`. Usable means n ≥ 50, n/matches ≥ .4 and cells ≥ 6, which gives 607 of 675 pairs. A pair counts if its best scale for the file lens L887 lies within 5%. The makers' focal lengths (M564.5-7) are X31b free-fit medians, sideways for width and tilt for height. "1,320 to 1,321" is read as the indoor and outdoor tilt medians.
- **M562.2.** The 771 MoGe-copy `meta.json` files were read on iLab, read-only. All of them give fx 1321.38 and fy 1321.74 px.
- **Axis-to-ray estimate (M564.3, M564.4).** Each value is the median of per-pair γ over the pairs that were kept. M564.3 uses the makers' indoor files (X31b). M564.4 uses the copy, loader reader, all 6 scenes (X31). The intervals come from whole scenes redrawn with their pairs, 10 seeds × B=1000. Exact enumeration of the scene draws is given as an alternative.
- **Left-out pixels (M564.8-11).** For each photo, share = only_npy / (common + only_npy). The tables give the median for indoor and outdoor, and the minimum and maximum for outdoor.
- **The 191 photos (S6 last paragraph, M568.1, M570.\*).** The photos come from `cohort_v1.json` joined to `research_reset/experiments/E020_camera_consistency`, the older uncut runs.
  - Uncut errors are `full_U.log_scale`. Cut errors are the published ones in `errors_44runs.npz`, with MoGe-2 = moge2_vitl_normal as the Table S6 note says.
  - Places: NYUv2 number//8, KITTI drives, ETH3D scenes, DIODE scans.
  - Intervals use places redrawn within each set, the same draws for every model, 10 seeds × B=1000.
  - M570.6 uses 101 runs of B=10,000. With B=1,000 the count is 67, not 90.
  - The verdict counts (M570.w1, M570.w3) are over 16 unknown-camera gains in and below Table S6.
- **Table S7 whole photos (M568.2, M568.3).** Data are x22 `records.jsonl.gz` (frame W, cam U), with DIODE taken from the published errors.
- **Table 4 dagger (M580.19, M580.20).** a' and b' are the place errors of each line, centred on the set average.
  - Truth scatter t² = mean(a'b') = V − mean(D²)/2.
  - The bound is the variance of the steadier line.
  - Daggers come out on iBims-1, KITTI and FIORD.
  - The share of redraws with t² ≤ bound is 21.07% for iBims-1, 29.86% for KITTI and 26.56% for FIORD (exact over its 256 draws).
- **S7 (M576.w1 to M604.w2).** The rule was written from the paper's S7 text and SPEC §5-6; count.py was not read.
  - The answers are joined to key.json through r1/r2. The planted direction is read as 90 = down and 270 = up (image coordinates).
  - The Table S4 counts are reproduced. Outcomes: 3 fits, 7 cannot be judged.
  - Photo pixels = the readers' % of the box × units.json limit.px / 3.
  - For M604.w2, the RELLIS-3D 19-px answer was recoded, together with every possible second single answer. All 10 outcomes stay unchanged in every case.
- **Widths and shift units (M580.2-9).** These are read from X14 `units.json`, the record of the sizing procedure.

## Readings and ambiguities (decided before comparing)
- **M562.w2.** "Two ways of measuring" is taken as X15 on the copy plus X31b on the makers' photos. The X15 best-scale estimate would make it 3.
- **M564.4.** The stored γ has 5 decimals, and the median .00075 sits on a rounding edge.
- **M570.2-4.** The normals MoGe-2 is used. Alternatives with the plain moge2 run are given.
- **M570.6.** The count depends strongly on B per run.
- **M580.19/20.** Redraws with covariance ≤ 0 count as "could give all of it". If only positive-covariance redraws count, FIORD is 0%.
- **M602.12.** The value is half of size 1 (SPEC §6). The paper does not define it.
- **Place labels.** The stored npz labels give NYUv2 654 and DDAD 1000 places, not Table 4's 157 and 50. The paper's own rules reproduce 157 and 50, and those are used here.

## Cannot
- **M566.1 (rho_A).** This needs UniK3D's scoring code, which the blindness rules put off-limits (no internet either), and the makers' masks, which were deleted from scratch.
- **M604.w1 and M604.w3 (slip and brightening counts).** These events are not in any allowed raw record.

## Files read
See `files_read` in recomputed.json. No forbidden file was opened. For lens_result.json, only the key names of its `judge` block were seen, not its values. iLab output was passed through a scrub filter, but one `ilab status` line was shown unscrubbed in the session; the login name was never written to any file.
