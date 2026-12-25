# X18 blind recount of P_whole (fresh agent, 2026-12-24 ~22:40 EST)

The agent read RULES.md (8e2940af…), BRIEF.md, X22's RESULT.md and SPEC.md, the x22 and e28 code, and the raw files: X22's committed `results/x22/records.jsonl.gz` (sha256 ea51f211…, checked by hand against X22's SHA256.txt), the npz and the X6 place file. It did not open out_cut.txt, out_whole.txt, RESULT.md, the builder's program, recount_cut/ or the builder's scratch. It wrote its own program (`recount_whole.py`, sha256 08c854f1defb42fd19f382beb0c74abea210145ba0c1fa5a4e794ec64de1ceb6) and ran it once on the real data (10.4 s), after one dry run on made-up errors; output `out_whole_recount.txt` (sha256 9a9f726d…), full-precision values `values.json`. Copied here from /private/tmp/x18_recount_whole/.

## Comparison with out_whole.txt (by the builder, after the recount returned)
- **Exact rungs and controls: all agree** to the printed precision: Gate W (−6.71, +14.91), the seven R4c-LOSO constants, Test A for all three runs (R4, R4c-LODO, R6(3), R6n(3), R7 mean |e|; G and D with intervals for R6(3) and R6n(3); R6(3) over R4 and over R4c-LOSO; R7 over R4c-LODO; by day group; gap 30), the plant shares (.000 / .075 / .655 / .995), the implementation share 1.000, the literal ratio .854 / .859, X = +.0040, the KITTI ladder, R4 over R2 and R5\* over R4 for all five models.
- **Drawn rungs.** The recount drew its label photos with `rng.integers` where the builder used floor(u x count), so its streams differ (R§3 fixes the generators' seeds, not their call order). All drawn values agree within the R§8 tolerances (±.0005 in mean |e|, ±0.5 point in a gain, ±.03 in a share) except one. The Test B primary agrees (shrunk over R4 −2.54 [−9.93, +3.35] against −2.7 [−10.1, +3.2]), as do the 28 leave-one-set-out values, the sets alone, the centred controls (.136 / .414 / .407 / .895 against .134 / .412 / .401 / .894), the leakage check, the literal KITTI controls, the other models, and R5(n) on the five sets of n = 10.
- **The one value outside the tolerance:** R5(1, shrunk) over R4 on the seven sets, −22.05 (recount) against −22.7 (builder), 0.65 points apart. This is draw noise at n = 1. The builder's own 2,000 draws, split in halves, give −22.28 and −23.05 (quarters −22.11 to −23.37), against halves within 0.1 point at n = 3 and 5 (`draw_noise_check.py`, run after the recount on the builder's program; it points at the scratch copy of the records). The R§8 tolerance was too tight for n = 1. It is a description line; no verdict or control rests on it.
- **DIODE with scenes as places** (description): −3.27 (recount) against −2.8 (builder), within the tolerance. The readings differ: the recount also redrew DIODE's labels per scene, while the builder kept the per-photo values of the main run and changed only the weighting.
- **Verdict lines: all three identical for both tests.** A: KILL / KILL / KILL, decisive. B: KILL / NO VERDICT / not shown (positive control fails).

## Points the recount raised (answered in RESULT.md)
1. Test B's positive control centres each set on its weighted median (R5\*), but labels estimate a place-weighted mean. On skewed sets the label mean cannot reach the centred zero. The control's failure (.136) is driven by HAMMER (share −1.05) and DIODE (−.07); the other five sets recover .27-.41 with the shrunk estimate. So the control partly measures skew.
2. The brief's literal KITTI null control fails on whole photos for the real reason the rules predict (KITTI's offset of about −.086).
3. The glob `*sha256*.txt` would not match `SHA256.txt` case-sensitively; the list also names uncommitted per-model files.
4. The place-file check passes only just (largest difference 4.9998e-7 against the bound 5e-7, the file stores 6 decimals).

---

## The recount agent's report, verbatim

## X18 recount on P_whole: all values below are [E, P_whole]

My program reproduces both Gate W values. My Test A verdict is a decisive KILL. Test B gives KILL on the brief's marks, NO VERDICT on the literal reading and "not shown (positive control fails)" on the qualified reading.

**1. Program and run**
- Program: `/private/tmp/x18_recount_whole/recount_whole.py`, sha256 `08c854f1defb42fd19f382beb0c74abea210145ba0c1fa5a4e794ec64de1ceb6`.
- Output: `/private/tmp/x18_recount_whole/out_whole_recount.txt` (sha256 `9a9f726d…`). Full-precision values: `/private/tmp/x18_recount_whole/values.json`.
- Runtime: 10.4 s wall, 7.5 s user CPU, about 0.67 GB. Git HEAD at run time was 80e734c.
- Before the real run I ran the program once in `dry` mode on made-up errors (`/private/tmp/x18_recount_whole/out_dry.txt`). That output contains no P_whole result; it does show the Gate L check on P_cut and the count of missing photos.
- After the real run, a separate copy (`/private/tmp/x18_recount_whole/diag_centred.py`) repeated the same computation once, only to print per-set shares of the Test B control. Its values are identical.
- I wrote nothing in the repo and opened nothing that was forbidden.

**Input checks**
- Hashes match: RULES.md is 8e2940…, the records file is ea51f211…, and it matches the `SHA256.txt` list. The npz starts with 3a4c1fb5. X22's RESULT.md is committed (6bd6ef9) and unchanged.
- Places match Table 4's place file on all seven sets. The largest error difference is 4.9998e-7, just under the 5e-7 bound.
- 35,540 W records; none matches no npz photo.
- Gate L on P_cut: .1458, .1412, 7.88 and −15.25. It holds.

**2. Values**

**A. Gate W, and missing photos**
- MoGe-2 + .0407 over MoGe-2, true camera: −6.71 [−9.71, −3.97] (X22 gives −6.7).
- MetricAnything over MoGe-2, camera unknown: 14.91 [9.52, 20.23] (X22 gives 14.9).
- Gate W holds. Photos missing: 0 in every one of the seven sets.

**B. R4c-LOSO constant k, moge2, true camera**

| Set | k |
|---|---|
| NYUv2 | −.0065 |
| KITTI | −.0200 |
| ETH3D | +.0022 |
| iBims-1 | −.0037 |
| DDAD | −.0004 |
| DIODE | +.0016 |
| HAMMER | +.0159 |

**C. Test A**
- 19 drives kept for every run. The 9 dropped are the ones RULES.md names in §2.4.
- Split by day: 13 drives of 2011_09_26 and 6 of other days. At gap 30, 25 drives are kept.

Mean |e|:

| Run | R4 | R4c-LODO | R6(3) | R6n(3) | R4c-LOSO | R7 |
|---|---|---|---|---|---|---|
| moge2 | .0838 | .0363 | .0395 | .0371 | .1026 | .0302 |
| unidepth_v2 | .0676 | .0256 | .0277 | .0260 | .0918 | .0213 |
| unik3d | .0410 | .0271 | .0262 | .0259 | .0548 | .0207 |

G is a gain in points, D a drop in ln. "Pass" means the brief's marks; "DNP" means decisive non-pass.

| Comparison | moge2 | unidepth_v2 | unik3d |
|---|---|---|---|
| R6(3) over R4c-LODO, G | −8.98 [−23.34, 4.20] | −8.03 [−19.06, 1.47] | 3.19 [−7.64, 14.10] |
| R6(3) over R4c-LODO, D | −.0033 [−.0082, .0016] | −.0021 [−.0047, .0004] | .0009 [−.0020, .0040] |
| R6n(3) over R4c-LODO, G | −2.41 [−16.63, 10.27] | −1.28 [−13.26, 8.83] | 4.22 [−7.11, 14.91] |
| R6n(3) over R4c-LODO, D | −.0009 [−.0056, .0040] | −.0003 [−.0032, .0024] | .0011 [−.0019, .0041] |
| R6(3) over R4 | 52.85 [41.45, 62.44]; .0443 [.0320, .0570]; passes marks | 59.03 [48.62, 67.29]; .0399 [.0305, .0488]; passes marks | 36.14 [21.21, 49.03]; .0148 [.0078, .0222]; passes marks |
| R6(3) over R4c-LOSO | 61.46 [52.35, 69.09]; .0630 [.0499, .0763]; passes marks | 69.84 [62.29, 75.80]; .0641 [.0537, .0736]; passes marks | 52.16 [40.29, 62.11]; .0286 [.0196, .0377]; passes marks |
| R7 over R4c-LODO | 16.87 [8.77, 25.38]; .0061 [.0029, .0100] | 17.13 [11.11, 23.80]; .0044 [.0026, .0064] | 23.58 [16.66, 31.30]; .0064 [.0043, .0090] |
| Brief's negative control: other-day anchors over R6(3) | −3.80 [−17.02, 7.06]; not failed | −7.20 [−18.01, 2.10]; not failed | −18.83 [−32.80, −8.06]; not failed |
| Day-group placebo over R4c-LODO | G −18.17 [−25.07, −12.87]; D −.0066; not raised | G −19.29 [−25.97, −14.27]; D −.0049; not raised | G −16.70 [−23.84, −11.30]; D −.0045; not raised |
| R6(3) pass / DNP | no / yes | no / yes | no / yes |
| R6n(3) pass / DNP | no / yes | no / yes | no / yes |

R6(3) over R4c-LODO by group (description), G and D:
- moge2: 2011_09_26 −15.59 [−31.32, .05], D −.0056; other days 4.69 [−20.89, 22.49], D .0018; gap 30 3.10 [−12.27, 18.87], D .0011.
- unidepth_v2: 2011_09_26 −11.86 [−25.88, −1.20]; other days .08; gap 30 −.44.
- unik3d: 2011_09_26 .31; other days 9.13 [−3.99, 26.44]; gap 30 3.26.

**D. Test A controls (moge2_withK) and verdicts**

| Plant d | Mean added error | Share of plants passing |
|---|---|---|
| .04 | .00408 | .000 |
| .06 | .00902 | .075 |
| .08 | .01492 | .655 |
| .10 | .02317 | .995 |

- At d = .10: implementation share 1.0000 (largest carried error 0); literal ratio .854 as the mean of per-plant ratios and .859 as a ratio of sums.
- No plant added 0.
- Verdicts:
  - (i) brief's marks: KILL (0 of 3 runs pass).
  - (ii) literal: KILL (the literal positive control .854 ≥ .80 holds; no negative control fails).
  - (iii) qualified: KILL, decisive (implementation check and power control hold).
- X = .0040 (the unik3d upper end of D, .00402).

**E. Test B (moge2_withK, n = 5, seven sets)**

Mean |e|: R4 .0980, R4c .1029, R5 shrunk .1005, R5 raw .1024, R5* .0851. The better baseline is R4.

| Gain | Value |
|---|---|
| Shrunk over R4 | −2.54 [−9.93, 3.35] |
| Raw over R4 | −4.44 [−13.28, 2.58] |
| Shrunk over R4c | 2.36 [−3.93, 7.52] |
| Raw over R4c | .56 [−7.20, 6.79] |

The 28 leave-one-set-out point gains:

| Set left out | Shrunk/R4 | Shrunk/R4c | Raw/R4 | Raw/R4c |
|---|---|---|---|---|
| NYUv2 | −2.56 | 2.55 | −4.00 | 1.18 |
| KITTI | −7.58 | −4.85 | −13.01 | −10.15 |
| ETH3D | −2.61 | 2.97 | −3.82 | 1.82 |
| iBims-1 | −2.42 | 3.04 | −3.15 | 2.35 |
| DDAD | −2.76 | 2.61 | −3.90 | 1.53 |
| DIODE | −1.33 | 4.60 | −2.15 | 3.82 |
| HAMMER | 2.27 | 6.14 | −.26 | 3.70 |

Each set alone (shrunk over R4, mean shrink weight):

| Set | Gain | Weight |
|---|---|---|
| NYUv2 | −2.36 [−3.73, −.97] | .006 |
| KITTI | 31.52 [27.74, 35.05] | .515 |
| ETH3D | −2.14 [−5.07, −.02] | .084 |
| iBims-1 | −3.49 [−5.76, −1.67] | .060 |
| DDAD | −.35 [−.58, −.13] | .013 |
| DIODE | −7.52 [−10.36, −5.24] | .249 |
| HAMMER | −16.20 [−91.49, 5.42] | .805 |

- Without DDAD and iBims-1, shrunk over R4: −2.65 [−12.31, 4.57], mark KILL (the same as seven sets, so it does not hang on them).
- Without HAMMER, shrunk over R4: 2.27 [1.18, 3.25], mark KILL; over R4c 6.14 [5.00, 7.19].
- The removal that lowers the gain most is KITTI: −7.58 [−17.19, −.19], KILL. The one that raises it most is HAMMER.
- Halves of the label draws: −2.42 and −2.66.
- DIODE with its 6 scenes as places, seven sets: shrunk over R4 −3.27 [−10.66, 2.69]; shrunk over R4c 1.59; raw over R4 −5.35; raw over R4c −.40. DIODE alone, shrunk over R4: −10.73 [−18.15, −5.84].
- Centred positive control at −.080, share recovered: seven sets .136 shrunk and .414 raw; KITTI .407 shrunk and .895 raw. It fails. Per set, shrunk: NYUv2 .35, KITTI .41, ETH3D .32, iBims-1 .27, DDAD .41, DIODE −.07, HAMMER −1.05.
- Leakage check at d = 0: seven sets −12.45 [−21.18, −5.43], which holds; KITTI −10.37 [−21.59, .38].
- The brief's literal KITTI controls (uncentred): recovery at −.080 is .909 (holds); gain at 0 is 31.52 (fails).
- Verdicts:
  - (i) brief's marks: KILL.
  - (ii) literal: NO VERDICT.
  - (iii) qualified: not shown (positive control fails). The KILL conditions over R4 hold for both estimators and every leave-one-set-out value.

**F. Description**
- MoGe-2 ladder, seven sets, mean |e|: R1 .1321, R2 .1218, R4 .0980, R4c .1029, R5* .0851, R7 .0610.
- R4 over R2: 19.54 [13.13, 26.51].
- R5(n, shrunk) over R4, seven sets: n = 1 −22.05 [−31.69, −13.93]; n = 3 −8.67 [−16.62, −2.27]; n = 5 −2.54.
- On the five sets that can give 10 labels (NYUv2, KITTI, iBims-1, DDAD, DIODE): n = 1 −15.26; n = 3 −2.96 [−4.03, −2.00]; n = 5 3.27 [2.05, 4.38]; n = 10 8.42 [6.56, 10.13].

| Model | R5(5, shrunk) over R4 | R5(5, shrunk) over R4c | R4 over R2 | R5* over R4 |
|---|---|---|---|---|
| moge2 | −2.54 [−9.93, 3.35] | 2.36 [−3.93, 7.52] | 19.54 [13.13, 26.51] | 13.14 [10.12, 16.49] |
| metricanything_pointmap | 4.63 [−2.78, 10.54] | 9.94 [3.55, 15.24] | 1.98 [−2.25, 6.42] | 21.35 [17.40, 25.72] |
| foundationgeo | −5.05 [−18.05, 4.02] | −4.39 [−17.06, 4.41] | 22.89 [13.86, 32.42] | 7.89 [−2.87, 15.89] |
| unidepth_v2 | −1.56 [−15.54, 8.06] | 6.23 [−5.50, 14.39] | 19.93 [14.95, 25.62] | 23.30 [15.28, 29.54] |
| unik3d | −2.04 [−22.07, 10.93] | 2.32 [−16.27, 14.45] | 23.59 [17.68, 30.68] | 14.38 [2.59, 22.90] |

**G. KITTI ladder (moge2_withK), drives kept and R6 mean |e|**

| n | Gap 100 | Gap 30 |
|---|---|---|
| 1 | 20 drives, .0455 | 26 drives, .0437 |
| 3 | 19 drives, .0395 | 25 drives, .0357 |
| 10 | 16 drives, .0384 | 23 drives, .0335 |

- Exact frames: g100 n = 1: 482 of 482; g100 n = 3: 457 of 457; g100 n = 10: 126 of 386; g30 n = 10: 43 of 552.

**Values within the §8 tolerance of a mark (the outcome does not change)**
- Without DDAD and iBims-1, the upper end 4.57 is 0.43 below the KILL mark of 5.
- moge2 R6n(3) G upper end 10.27 against 10. The decisive non-pass rests on D's upper end, .0040, which is far below .010.
- The Gate W values are by construction within 0.1 of X22's.

**3. Readings I chose where the rules were unclear**
1. **Draw streams.** The rules fix each generator's seed but not its call order, so drawn rungs can differ from the builder's within noise.
   - R5 labels, per place: `rng.random((2000, eligible)).argsort(1)[:, :min(10, eligible)]`, then `rng.integers(0, counts)` for one photo in each place.
   - R6 drawn subsets: `rng.random((2000, m)).argsort(1)[:, :n]`.
   - Other-day and placebo anchors: the same argsort over the pool drives (first 3), then `rng.integers` for one frame in each.
2. **Kept-subset intervals.** `default_rng([20261223, 1]).multinomial(P′, …)`, with P′ = 19, 13, 6 or 25, over the kept drives in sorted order.
3. **"Added" in Test A.** I read it as the rise in R4c-LODO's score on the 19 kept drives, for both the implementation share and the literal ratio. "Carried" is the rise in R6(3)'s score. R6(3) on planted errors was recomputed drive by drive. Power intervals use the same 19-drive draws.
4. **R4c-LODO.** Photos equal within a drive, drives equal, over all 27 other drives.
5. **Anchor frames.** Other-day and placebo frames are uniform over all stored frames of the anchor drive, kept or not.
6. **DIODE with scenes as places.** Only DIODE's scoring and labels change (generator [20261224, 1, 5, scene index]). c0 and s2 for every set stay those of the main run, built with scan places.
7. **Mean shrink weight.** The place-equal mean over the 2,000 draws of w = max(0, 1 − s2/(n(Y − c0)²)), with w = 0 when Y = c0.
8. **Placebo test.** The "half of R6(3)'s drop" rule compares point values.
9. **Qualified B reason order.** "Labels add nothing beyond a constant" comes first when the brief's mark is not KILL. When the brief's mark is KILL and the KILL conditions hold, a failed positive control gives "positive control fails", which is the case here.
10. **Centred control.** R5* on the planted data is refitted; its own constant comes out at −d.
11. **Fitting and places.** All constants, s2, k_s and k_p are fitted on P_whole errors. P_whole places come from the npz rule of §2.1; the records' own place field agrees outside NYUv2 and DDAD.
12. **R7.** On e_K, in both the ladder and Test A.

**4. Points in the rules that are wrong or need noting**
1. **Median centring against mean labels.** §5.4.3 centres each set on its weighted median (R5*), but labels estimate a place-weighted mean. On skewed sets the label mean never reaches the centred zero: at d = 0, HAMMER R5 is .2008 against R4 .1467. So the positive-control failure (.136) is driven by HAMMER (−1.05) and DIODE (−.07); the other five sets recover .27–.41 shrunk. The control partly measures skew rather than recovery.
2. **Literal KITTI null control.** On raw whole photos it fails for the real reason the rules predict (KITTI's offset of about −.086), so the literal line of Test B is NO VERDICT by design.
3. **Checksum list name.** §2.3's glob `*sha256*.txt` will not match the folder's `SHA256.txt` with a case-sensitive glob. That list also names the uncommitted per-model `*.jsonl` files. I checked `records.jsonl.gz` against the list by hand; it matches.
4. **Place-file bound.** The check against Table 4's place file passes only just (4.9998e-7 against 5e-7, because that file stores 6 decimals); a strict "<" or a tighter bound would fail.
5. Nothing else was impossible to follow. The drive counts and names in §2.4 (20/19/16 and 26/25/23) and DIODE's 15 eligible places are confirmed.
