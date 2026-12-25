# A1 diagnosis, group G02_sec55_cut (13 DIFFERS rows)

Scope: the rows in `diagnose/inputs/G02_sec55_cut.json`. The blind classes are frozen and this note does not change them. It only explains each difference.

Checks run here, all on CPU, reading only `results/dimed_errors/errors_44runs.npz` through the source's own unchanged functions in `code/x12/`:
- `check_border.py` → `check_border.out.txt` (about 2 minutes). It covers the border cases without DIODE and with own constants, using 200,000 and 100,000 draws.
- `check_width.py` → `check_width.out.txt` (about 20 seconds). It reruns `last_checks.py` part A and `diode_width.py` with the source's seeds, then reads the same draws the way the replicator did.
- `check_ray_axis.py` → `check_ray_axis.out.txt`. It covers the ray/axis ratio at both lenses, on the source's grid and on all pixels.

All three reproduce the source's printed values exactly where they were run with the source's settings.

## Summary

| row | printed | blind | source | cause | change of verdict? |
|---|---|---|---|---|---|
| L291.w3 | 3 | 4 | 3 (e28_without_diode.out.txt:39) | REDRAW_NOISE | no |
| L374.w8 | 3 | 4 | 3 (same) | REDRAW_NOISE | no |
| L291.w6 | 2 | 3 | 2 of 18 at 4,000 draws (PN2:83); UniK3D-L [.11] at 40,000 (PN2:86) | AMBIGUOUS_TEXT | no |
| L374.w9 | 2 | 3 | as L291.w6 | AMBIGUOUS_TEXT | no |
| L351.7 | 3 (of "3 to 4%") | 3.57 | median 3.5%, mean 3.8% (N520) | AMBIGUOUS_TEXT | no |
| L536.7 | 9.6 | 9.69 | 9.63 (last_checks_A.out.txt:7) | AMBIGUOUS_TEXT | no |
| L536.8 | 10.1 | 10.01 | 10.10 | AMBIGUOUS_TEXT | no |
| L536.9 | .13 | .31 | .13 | AMBIGUOUS_TEXT | no |
| L536.10 | .73 | .61 | .73 | AMBIGUOUS_TEXT | no |
| L536.11 | −.05 | −.57 | −.05 | REDRAW_NOISE (plus the share reading) | no, but see "matters" |
| L536.12 | .96 | 1.38 | .96 | REDRAW_NOISE (plus the share reading) | no |
| L536.13 | −.02 | −.75 | −.02 (diode_width.out.txt:18) | REDRAW_NOISE | no |
| L536.14 | 1.17 | 1.38 | 1.17 | SOURCE_METHOD_DIFFERS_FROM_PAPER | no |

No paper transcription errors, source bugs or replicator bugs were found. Every printed value equals its source. Every difference comes from one of three things:
- an interval end lying at 0 within the noise of the draws;
- a method detail that the paper does not state: one share per model, the number of draws per run, or the grid of the first count;
- a loose verbal range ("3 to 4%").

## Rows L291.w3 and L374.w8: without DIODE the five become three

**Source.** The value is 3. It comes from `code/x12/e28_without_diode.out.txt:39`, which lists `['depthpro2_h', 'metricanything_pointmap', 'foundationgeo']`, and is restated in NUMBERS.md:557 (N393). In that one run UniK3D-L is 11.5 [−0.3, 22.0] (line 28) and Depth Pro 2 L is 8.0 [−0.4, 15.3] (line 30). N394 (NUMBERS.md:558, from E28_trace.md:184) adds that UniK3D-L's lower end lies between −.24 and +.14 in six more runs of 20,000 draws.

**Source method.** Counting P is used: NYUv2 blocks of 8, DDAD blocks of 80, places equal within a set, sets equal. Whole places are redrawn 10,000 times with seed 20261223, using the same draws with and without DIODE. The interval is the 2.5th to 97.5th percentile of the draws. A run is counted if its lower end is above 0.

**Replicator.** The replicator used the same definitions but its own draws: 10 seeds × 1,000 draws, counting with the mean of the per-seed lower ends. That gave UniK3D-L +0.14 (sd .69, above 0 in 5 of 10 seeds) and so a count of 4.

**Verification.** I ran the source's `means`/`gain` on 20 seeds × 10,000 draws.
- The source seed reproduces −0.33 and −0.43.
- With all 200,000 draws pooled, UniK3D-L is [−0.124, 21.93], and 2.61% of draws lie below 0. Depth Pro 2 L is [−0.426, 15.39].
- Per seed of 10,000 draws, UniK3D-L's lower end runs from −0.38 to +0.26 and is above 0 in 6 of 20 seeds.
- Taking the first 1,000 draws of each source seed, as the replicator's B does, gives a mean lower end of −0.10 (sd .58), above 0 in 9 of 20 seeds.
- None of the other 12 runs comes near 0 from above.

So the large-draw count is 3. The replicator's +0.14 is within about 1.2 standard errors of −0.12.

**Cause: REDRAW_NOISE.** The printed 3 is what many draws give. The paper itself says "with UniK3D-L right on the border".

**Correction:** none.

**Matters:** no.

## Rows L291.w6 and L374.w9: with own constants the same two lead clearly

**Source.**
- PN2 part B5 (`code/paper_numbers_2.out.txt:83`, 4,000 draws) prints "interval above 0: MetricAnything, Depth Pro 2 largest (2 of 18)", with UniK3D-L at 10.2 [−0.1, 19.0] (line 71).
- PN2 part B5b (line 86, 40,000 draws) prints UniK3D-L 10.23 [0.11, 19.03], with 2.39% of draws below 0. With 2,000 draws its lower end runs from −0.4 to 0.7.
- `code/x12/e28_without_diode_2.out.txt:21` gives [−0.3, 19.0] at 4,000 draws.
- The NUMBERS.md rows are N356–N358 (lines 520–522).

**Source method.** Each model, and MoGe-2, gets the constant k that minimises the mean |e + k| on the other six benchmarks: a weighted median of −e, with places equal and sets equal. The constant is fitted again in every draw. The gain is taken of model + own k over MoGe-2 + own k, and the interval comes from place redraws.

**Replicator.** The replicator used the same method (weighted median, refitted in every draw) with 10 × 1,000 draws. It got UniK3D-L [0.01, 18.77] and counted 3 mechanically. Its own alternative "border case not counted" gives 2.

**Verification.** I ran the source's `own_constant` on 10 seeds × 10,000 draws (100,000 in all). UniK3D-L's lower end is +0.001, with exactly 2.50% of draws below 0. Per seed it runs from −0.17 to +0.23. Within the first 4,000 draws of each seed it runs from −0.31 to +0.34 and is below 0 in 6 of 10 seeds. The other two are far above 0, at 10.66 and 10.90. The lower end therefore sits on 0, and the mechanical count is 2 or 3 depending on the draws.

**Cause: AMBIGUOUS_TEXT.** The paper's "two" counts clear leads and names UniK3D-L separately as "on the edge" (10.2% [.1, 19.0]). Elsewhere the paper uses "clear" to mean an interval that excludes 0, as in S6 "a clear lead of UniK3D-L and Depth Pro 2 L". Under that rule the paper's own printed [.1, 19.0] would count, giving three. Both readings are admitted, and neither number is wrong.

**Correction.** At L291 none is needed, because UniK3D-L is named there. At L374, to avoid the "only two" reading:
- old: "With a constant of its own for every model, the same two stayed clearly ahead."
- new: "With a constant of its own for every model, the same two stayed clearly ahead, and UniK3D-L (10.2% [.1, 19.0]) was on the edge."

**Matters:** no. The two clear leads are robust.

## Row L351.7: the lower end of "3 to 4%" (ray versus axis)

**Source.** N520 (NUMBERS.md:687) and `code/x12/ray_axis_made_up.out.txt:1` give a ray-to-axis ratio with a median over pixels of 1.035 and a mean of 1.038. The source computes sqrt(1 + (u/1336)² + (v/1321)²) on a 16-pixel grid over 1,024 × 768.

**Verification.** On the source grid and on all pixels, at 1336 × 1321 the median is 3.48–3.49% and the mean is 3.76%. At 1321 × 1321 the median is 3.52–3.53% and the mean is 3.81%. The replicator's other measures (mean ln, 1 − mean(1/ratio)) fall between 3.57 and 3.71%.

**Cause: AMBIGUOUS_TEXT.** "3 to 4%" is a rounded bracket that contains every measure, the source's 3.5% and 3.8% included. It is not a computed minimum. The replicator read the "3" as the smallest computed variant, 3.57.

**Correction (optional):**
- old: "which differ by 3 to 4% on average"
- new: "which differ by 3.5% in the middle pixel and 3.8% on average"

**Matters:** no.

## Rows L536.7 to L536.10: the gain and pooled lower end with a share of the width

**Source.** The values are in `code/x12/last_checks_A.out.txt:7` and N508 (NUMBERS.md:672): gain 9.63 to 10.10, lower end .13 to .73 over ten seeds pooled, and −.05 to .96 in single seeds of 10,000 draws.

**Source method.** In `code/x12/last_checks.py` part A, the DIODE errors are shifted by share × ln(1336.3/1321.38) = +.01123. MoGe-2 has share a and the other four members have mean share b, each in {0, .25, .5, .75, 1}. The average of five therefore moves by (a + 4b)/5, so MoGe-2 inside the average moves like MoGe-2 alone. The setup is counting F (photos equal within a set, S5 places), true camera and seven sets. There are ten seeds, 20261223 onward, of 10,000 draws, and results are taken over the whole 5 × 5 grid. In effect each model has its own share.

**Replicator.** The replicator's primary reading used one common share λ for all models, which is the diagonal a = b, with 10 × 1,000 draws. Its own alternative "one share per model" gives 9.629, 10.101, .154 and .797.

**Verification.** I reproduced the source exactly: 9.63–10.10, .13–.73, −.05–.96. The extremes lie at the corners:
- a = 0, b = 1 (MoGe-2 does not follow, the other four follow fully): 9.63 and .13;
- a = 1, b = 0: 10.10 and .73.

On the same draws the diagonal alone gives a gain of 9.70 to 10.01 and a pooled lower end of .27 to .55. This matches the replicator's 9.69, 10.01, .31 and .61; the remaining differences in the lower ends come from 1,000 versus 10,000 draws per run.

**Cause: AMBIGUOUS_TEXT.** "We let every model follow it by some share from 0 to 1, the same on all photos of DIODE" admits both one share per model, which is the source, and one common share, which is the replicator's primary reading.

**Correction.**
- old: "We let every model follow it by some share from 0 to 1, the same on all photos of DIODE (calculated)."
- new: "We let every model follow it by a share of its own from 0 to 1, the same on all photos of DIODE (calculated; MoGe-2 and the mean of the other four each at 0, .25, .5, .75 and 1; ten runs of 10,000 draws)."

**Matters:** no for the printed values. The wording below matters for the S6 verdict.

## Rows L536.11 and L536.12: single runs

**Source.** The values are −.05 to .96 in single seeds of 10,000 draws (same line and code as above). The minimum is at a = 0, b = 1 and the maximum at a = 1, b = 0.

**Replicator.** The replicator got −.57 to 1.38 from single runs of 1,000 draws with a common share.

**Verification.** On the source's draws, with the source's grid, I cut each run to its first 1,000 draws. The range then widens to −.46 to 1.13. With a common share and 1,000 draws per run it is −.32 to .98, and with a common share and 10,000 draws per run it is .13 to .76. The number of draws per run is the main driver. The share reading also moves the values, and only the source's combination (one share per model and 10,000 draws per run) gives −.05 and .96.

**Cause: REDRAW_NOISE.** The paper does not state the draws per run, and the range over single runs widens as B shrinks. The share reading of L536.7 is a secondary factor.

**Correction:**
- old: "but −.05 to .96% in single runs"
- new: "but −.05 to .96% in single runs of 10,000 draws"

**Matters:** no change of a printed verdict. Note, however, that the S6 verdict "on the edge" rests only on the single runs with one share per model. With one common share, every single run of 10,000 draws keeps its lower end above 0 (.13 to .76). The pooled lower end is above 0 under both readings. This is a further reason to state "a share of its own".

## Row L536.13: lower end of the first count

**Source.** `code/x12/diode_width.out.txt:18` (N509) prints a lower end over grid and seeds of −0.02 to 1.17.

**Source method.** In `code/x12/diode_width.py`, the share a of MoGe-2 alone and the share b of the whole average (which contains MoGe-2) are scanned independently, each in {0, .25, .5, .75, 1}. There are five seeds (20261223, 1, 2, 3, 4) of 10,000 draws, and results are taken over the whole grid.

**Verification.** I reproduced −0.02 to 1.17. The minimum is at seed 4 with a = 0 and b = 1: MoGe-2 stands still and the average moves fully, which is the case the paper describes. The replicator's reading, row a = 0, gives the same −0.02 on the source's draws. Its −.75 comes from runs of 1,000 draws, and from 10 runs instead of 5.

**Cause: REDRAW_NOISE.**

**Correction:** add "of 10,000 draws" (see L536.14).

**Matters:** no. This count is superseded.

## Row L536.14: upper end of the first count

**Verification.** The 1.17 comes from seed 1 with a = 1 and b = 0: MoGe-2 moved fully while the average stood still. That is the opposite mismatch, which the paper does not describe. Restricted to what the paper describes (MoGe-2 held still, the average scanned from 0 to 1), the source's own draws give at most 0.93 (seed 1, a = 0, b = 0). The replicator's 1.38 is noise from runs of 1,000 draws on top of that.

**Cause: SOURCE_METHOD_DIFFERS_FROM_PAPER.** The text describes the first count only by the corner that produced its lower end.

**Correction:**
- old: "had said the same (−.02 to 1.17% in single runs), but it had let MoGe-2 stand still while the average that contains it moved fully, which cannot be."
- new: "had said the same (−.02 to 1.17% in single runs of 10,000 draws), but it had let MoGe-2 and the average that contains it follow by unrelated shares, down to MoGe-2 standing still while the average moved fully, which cannot be."

**Matters:** no. This count is superseded, and its verdict ("on the edge") equals the new one.
