# Diagnosis of the G05_sec53_text DIFFERS rows (audit A1)

Rows: L251.18, L251.19 (paper line 251) and L257.1 to L257.4 (paper line 257). The blind classes stay frozen. This file explains why the values differ.

Files in this folder. Each script was run from the stored raw records, on the CPU, with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`. All exited with status 0.
- `check_shares.py` and its `.out.txt`: replays `code/paper_numbers_3.py` part A with the same seed and draw order, then reruns the shares with many draws and FIORD exactly.
- `check_shares_big.py` and its `.out.txt`: 2,000,000 draws for iBims-1 and KITTI.
- `check_data_and_replicator.py` and its `.out.txt`: compares the replicator's place-line errors with the source file, then runs the replicator's own share code with 200 seeds.
- `check_rmse.py` and its `.out.txt`: runs `code/paper_numbers_2.py` part B6 unchanged, reading `results/dimed_errors/errors_44runs.npz` in memory, and computes both readings of the pooled root mean square error (RMSE).
- `check_rmse_loo.py` and its `.out.txt`: side check. It computes the lead with each set left out, under both readings.

The data agree. The replicator's place-line errors (from `errors_44runs.npz` and `gate1_records`) match the source's `experiments/X6_claim1/odds_exposed_errors.json.gz` on all ten sets. Place counts are equal, and the values differ by at most 4.4e-7, which is storage rounding. No difference below comes from the data.

---

## L251.18 (printed 21, recomputed 20.35) and L251.19 (printed 30, recomputed 28.72)

The paper text: "in 21 to 30% of redraws of the places a wrong truth could give all of it there". These are the lowest and highest of the shares on the three † sets.

**Source.** `reports/NUMBERS.md:600` (N436) gives "iBims-1, .56, 21%; FIORD, .22, 27%; KITTI, .56, 30%". The same values are in `code/paper_numbers_3.out.txt:4, 7, 13, 15`.

**Source method.** This is `truth()` in `code/paper_numbers_3.py` (lines 28 to 39). One generator, seeded 20261224, is shared by all sets. Each set gets 10,000 random redraws of its places with replacement. A redraw counts when `sqrt(max(mean(a'b'), 0)) <= min(std a, std b)`, with the set averages taken again inside the redraw. Draws with c_place ≤ 0 therefore count. So do draws of a single place, where both sides are 0. FIORD is drawn at random like the other sets, not enumerated.

**Verification.**
1. Replaying the source with its seed and its order of calls gives iBims-1 21.25%, FIORD 26.55% and KITTI 29.55%. These round to the printed 21, 27 and 30.
2. With 2,000,000 draws under the source criterion, iBims-1 converges to 20.61% (SE .03) and KITTI to 29.86% (SE .03).
3. FIORD, enumerated exactly over all 256 ordered draws, gives 26.56% (68/256) with single-place draws counted.
4. The replicator's own code (`lib.stats`, `cov <= smax2`) with 200 seeds × 1,000 draws gives KITTI 29.83% (SE .11) and iBims-1 20.45% (SE .09).

So the replicator's method is right. Its 10 × 1,000 = 10,000-draw estimates landed low by chance:
- KITTI: 28.72 is 2.5 standard errors below the converged value (the SE of a 10,000-draw share is .46 points).
- iBims-1: 20.35 is 0.65 SE below.

The frozen point tolerance of .55 is about one Monte Carlo SE of a 10,000-draw share, so noise alone can push such a point outside it. The converged values round to 21 and 30, the paper's printed values. Even with FIORD scored 25.40 (single-place draws left out, the replicator's reading), FIORD stays between the two ends, so the minimum and maximum are unchanged.

**Cause.** REDRAW_NOISE. The point is itself a share of random redraws, and the difference is the Monte Carlo error of 10,000 draws. Verified values: 20.61 (L251.18) and 29.86 (L251.19).

**Correction.** None needed for the numbers.

**Side finding (FIORD, not an end of the range).** Under the source's criterion, every one of FIORD's 68/256 qualifying draws has a place part ≤ 0: 4 are single-place draws and 64 have mean(a'b') ≤ 0. In no FIORD redraw with a positive place part can a wrong truth give all of it (share 0.00%). The source's truth-scatter interval for FIORD, [.000, .101], shows the same clipping at 0.

So for FIORD, "a wrong truth could give all of it" in 27% of redraws really means that in 27% of redraws there is no place part left to explain. On iBims-1 and KITTI every qualifying draw has a positive place part, so the statement means what it says there. The numbers 21 and 30 do not change.

Suggested optional wording: "in 21 to 30% of redraws of the places a wrong truth could give all of it there" → "in 21% (iBims-1) and 30% (KITTI) of redraws of the places a wrong truth could give all of it there; on FIORD the place part vanishes in 27% of redraws".

**Matters.** No. The printed 21 and 30 match the converged values. The sentence's message, that the † limits are uncertain, stands. Only the FIORD wording is loose.

---

## L257.1 (.131 vs .157), L257.2 (.145 vs .183), L257.3 (.163 vs .184)

The paper text: "Over the ten sets, camera unknown, the average had a lower root mean square error (.131) than either line (MoGe .145, Uni .163)."

**Source.**
- `reports/NUMBERS.md:482` (N317): ".145, .163, .131", described as "Root mean square error, mean over the ten exposed sets".
- `code/paper_numbers.out.txt:13`: "mean over the ten sets of the root mean square error: MoGe line .145, Uni line .163, average .131".
- `code/paper_numbers_2.out.txt:88` (B6) gives the same.

**Source method.** In `code/paper_numbers.py:68`, each set's RMSE over places is computed with `rms(X)`, using uncentred place-line errors with places counted equally. The ten per-set RMSEs are then averaged with equal weights. B6 in `code/paper_numbers_2.py:187-190` does the same: `R[s] = sqrt(W@X**2)`, then the mean over sets.

**Verification.** Rerunning B6 unchanged on `errors_44runs.npz` and `gate1_records` gives:
- Source reading (mean over sets of per-set RMSE): MoGe .145311, Uni .162569, average .131087. This exactly matches the paper and the replicator's alternative reading.
- Replicator's primary reading (root of the mean over sets of per-set mean squares): .183081, .183571, .156704.

The two readings differ by where the root is taken. The second gives sets with large errors much more weight; ZEDD's RMSE is .45 and .34.

**Cause.** AMBIGUOUS_TEXT. The text says neither "root of the pooled mean square" nor "mean of the set RMSEs". The general rule of section 3.1 (line 79: "data sets equally") fits both. The source reading is the closer analogue of the paper's gain, which also takes a per-set error and then averages it over sets. Neither the source nor the replicator is wrong.

**Correction.** "Over the ten sets, camera unknown, the average had a lower root mean square error (.131) than either line (MoGe .145, Uni .163)." → "Over the ten sets, camera unknown, the root mean square error of a set, averaged over the ten sets, was lower for the average (.131) than for either line (MoGe .145, Uni .163)."

**Matters.** No for these three numbers. Under either reading the average has the lowest error. Under the other reading, though, the two lines are nearly equal (.183 and .184). See L257.4 for the part that does depend on the reading.

---

## L257.4 (9.8 [2.0, 18.9] vs 14.4 [3.2, 23.9])

The paper text: "the lead over it, 9.8% [2.0, 18.9], includes 0 if KITTI, ZEDD or iBims-1 is left out".

**Source.** `reports/NUMBERS.md:512` (N348) and `code/paper_numbers_2.out.txt:89` give "lower than the MoGe line by 9.8 [2.0, 18.9]".

**Source method.** B6 in `code/paper_numbers_2.py:187-191`. The lead is 100·(1 − mean over sets of RMSE(avg) / mean over sets of RMSE(MoGe line)). That is a ratio of the set-averaged per-set RMSEs, not a mean of per-set leads. The interval comes from 10,000 draws, seed 20261223: each draw is multinomial over the places within each set, with the sets fixed, and the 2.5 and 97.5 percentiles are taken.

**Verification.**
- Rerunning B6 unchanged prints "9.8 [2.0, 18.9]". The point value is 9.7889.
- The replicator's alternative (mean of per-set RMSEs, ratio) gave 9.789 [1.98, 19.28], with an sd over seeds of .24 and .50. Within the replicator's own tolerance rule (4 sd), all three parts agree with the paper.
- The source's own earlier check line reads "check: 9.8 [2.1, 19.2]" (`code/paper_numbers_2.py:193`). So the upper end moves by about .3 between independent draw sets, which is ordinary redraw noise.

The replicator's primary 14.4 [3.2, 23.9] is the other aggregation reading. The upper end, 23.9 against 18.9, fails for the same reason; it is not noise.

**Cause.** AMBIGUOUS_TEXT. It is the same aggregation ambiguity as L257.1 to L257.3, and the lead inherits it.

**Correction.** "and the lead over it, 9.8% [2.0, 18.9], includes 0" → "and the lead over it in this set-averaged error, 9.8% [2.0, 18.9], includes 0". The method sentence added for L257.1 alone may be enough.

**Matters.** Yes for the leave-one-out clause, unless the method is stated.

Side check (`check_rmse_loo.py`, 5,000 draws, one seed, so ends are ±.3):
- Source reading: leaving out KITTI gives 4.8 [−4.4, 15.2], ZEDD 4.6 [−3.7, 16.4], iBims-1 7.6 [−1.7, 18.3]. All three include 0, so the paper's clause holds. This agrees with N349.
- Other reading: leaving out KITTI gives 12.4 [.1, 22.5], iBims-1 13.3 [.5, 23.7], ZEDD 4.9 [−6.1, 17.7]. Only ZEDD includes 0.

Under the reading a reader might pick, the clause "includes 0 if KITTI, ZEDD or iBims-1 is left out" would be wrong for KITTI and iBims-1. The headline claims survive either reading: the average is lower than either line, and the lead's interval is above 0 on all ten sets. The paper's numbers are right under its source's method, but the method has to be stated for the leave-one-out claim to be checkable.
