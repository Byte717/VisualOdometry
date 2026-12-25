# Benchmark check: the exact rules, written before any score or photo is opened
Dataset session, 2026-12-24. The owner's yes: "Yes, start". Parent plan: `../PLAN_benchmark_check.md`; its marks stay as they are, and this file only makes them exact. Where this file adds a condition, it can only turn a clear answer into "open" or "in between", never the other way. One exception: EVEN (A1) is a third answer that the plan did not have; it has the same consequences as "open". Reviewed by three agents before the freeze; what they changed is in `REVIEW.md`.
Known before writing: file names, counts, picture size, the one stored lens value, field names of the score file, and published statements. Also known: earlier results from the same scores (smallest visible gap about 5 to 10%; some ranges in `E28_trace.md`) and hints on the lens from model scores. So a good result is weak evidence. No photo of DIODE and no score was opened for this check. All data are exposed (used before), so nothing here is a claim about new data.
Never opened or named in a result: the ETH3D scenes delivery_area, pipes, terrace. They are not in the score file; the program stops if it finds one.

# Part A. Which DIODE lens is right? (step 3 of the plan, done first)

## A1. The question
Photos: MoGe's copy of the 771 DIODE validation photos, 1024 x 768, 6 scenes, 20 scans. Every photo is a view cut from the round picture of one scan. So two photos of one scan differ by a turn of the camera only, and near and far things move alike. Three ways of cutting are compared:

| Name | What it says | Numbers |
|---|---|---|
| L887 | straight-line (pinhole) lens of the makers' file | fx 886.81, fy 927.06 px, centre 512, 384 |
| L1321 | straight-line lens stored in MoGe's copy | fx 1321.38, fy 1321.74 px, centre 512, 384 |
| EVEN | a flat rectangle cut out of the round picture: x is the turn angle, y the tilt angle, 60 x 45 degrees; two photos then differ by a pure shift, and no lens value is right | 17.067 px per degree both ways |

## A2. The pairs
A name ends in two numbers, for example `_290_020`: turn and tilt code in degrees. The paper gives turns in steps of 10 degrees and six tilts from -20 to +30; the codes run from 0 to 50, so a code is not the tilt itself.
- **Sideways pair:** same scan, same tilt code, turns 20 degrees apart (also across 360): 425 pairs.
- **Tilt pair:** same scan, same turn, tilt codes 20 apart: 250 pairs.
Only these 675 pairs decide. Pairs are formed from the 771 names; a pair with a missing or unreadable photo is not usable, reason "photo missing". Usable and dropped pairs must add up to 675. Photo 1 is the one from which the turn grows by 20 (modulo 360), or the one with the smaller tilt code.

## A3. Matching points
Grey photo; SIFT with at most 8,000 points; nearest neighbour both ways; ratio test 0.75. Then one free 8-number plane map (homography) by RANSAC, 3 px, at most 10,000 tries, confidence 0.99999, seed 20261224. All three ways of cutting give exactly such a map, so this filter favours none.
**Usable pair:** at least 50 points survive, they are at least 40% of the matches, and they lie in at least 6 of the 48 cells (128 x 128 px) of the first photo. Every pair that is not usable is counted with its reason.

## A4. What is measured for each usable pair
**Geometry.** Elevation = tilt sign x (code - level code). The camera is first tilted about its own x axis, then turned about the vertical axis. A lens sends the ray ((x - 512)/(s fx), (y - 384)/(s fy), 1) of photo 1 through the relative rotation into photo 2 and back to pixels. EVEN shifts every point by s x 17.067 px per degree of turn (sideways) and of tilt (up or down).
With the turn known from the names, each way of cutting predicts where a point of photo 1 lands in photo 2. The **miss** is the distance to where it really lands, in px; a pair's miss is the median over its points.
- **Factor s.** Both lens numbers (for EVEN: the px per degree) are multiplied by s, and s is chosen between 0.4 and 2.5 to make the pair's miss smallest. s = 1 means: exactly the stated number.
- **Miss as stated:** the miss at s = 1.
- **Free fit, no use of the names:** lens f (fx = fy) and any turn of the camera are fitted together to the points (least squares with the soft_l1 loss, scale 1 px; starts at f = 700, 900, 1,100, 1,300 and 1,600, each with the turn nearest to the free map; the lowest cost counts). It gives f and the size of the turn in degrees.
- **Signs.** Whether turns count to the left or right, whether tilt codes count up or down, and which code (0, 10, ... 50) is level is not documented. For each way of cutting separately, the one choice out of 2 x 2 x 6 is taken that gives the smallest sum of two medians: the miss at best s over the usable sideways pairs, and the same over the usable tilt pairs. Only the 675 pairs choose; the choice is then used for the other pairs too. So each candidate gets its best chance.

## A5. Marks
A way of cutting **wins** if all of this is true:
1. at least 100 usable pairs, among them at least 30 sideways and 30 tilt pairs, from at least 4 of the 6 scenes;
2. at least 90% of the usable pairs have s between 0.95 and 1.05, and at least 80% within each of the two kinds;
3. it explains the photos: the median miss at each pair's best s is at most 3 px in each of the two kinds; and as stated (s = 1) it misses by less than both rivals in at least 90% of the pairs;
4. for a lens (not EVEN): the free fit gives a median f within 10% of fx for the sideways pairs and of fy for the tilt pairs, and a median turn within 1 degree of 20 in each kind.
The scenes of mark 1 count over both kinds together. The plan's marks are 100 usable pairs and 90% within 5%; everything else is added here. Marks 3 and 4 guard against a wrong turn angle in the names, which could make one lens look like the other: 887 px with a true turn of 28.5 degrees moves the middle as far as 1321 px with 20 degrees.
**A win is "exact"** if the median miss as stated (s = 1) is at most 3 px in each kind; that allows about 0.7 to 1% of error in the lens. Otherwise the answer reads "<lens>, within 5%; the photos themselves give fx .. and fy ..", because the plan calls 5% good enough. This word changes no consequence.
**Without a winner the lens stays open.** The best values are then the median f of the free fit: of the sideways pairs for fx, of the tilt pairs for fy. They are printed whenever both kinds have usable pairs, and decide nothing.
Printed beside it, without a vote: the median s and f with a 95% range (scenes redrawn, 10,000 draws; with 6 scenes this is rough); medians only by scene, by kind and by tilt code; medians only, too, for pairs 30 degrees apart and for pairs moved by 10 and 10 degrees.

## A6. What follows
| Result | Meaning |
|---|---|
| L1321 wins | Our newer runs used the right lens. The paper's "average of five beats MoGe-2 by 10.0% with the camera known" may stay, with the words that it rests on DIODE. Step 2 uses 4% for DIODE. |
| L887 wins | Known-camera numbers on DIODE made with 1321 are wrong and leave the paper. Step 2 uses 8%. |
| EVEN wins, or open | DIODE leaves the paper's known-camera averages. Step 2 uses 8%. |
Whichever lens loses, every known-camera number that used it, and every average that contains it, is wrong (both lenses, if EVEN wins). That includes the older archive's scores made with 886.81 if L1321 wins. Without a clear L1321 the paper prints 5.9% [-5.8, 14.7], gain not shown, and nobody asks for the 2.77 GB download. X12's rules for N3 and Fix B say themselves what follows for them. For the makers' own files all this counts only if they show the same pictures as MoGe's copy, which is not checked here.
This part tests the photos. It does not show whether the depth is measured along the ray or the camera axis, nor whether the depth map was cut in the same way as the photo.

# Part B. Is a gap between two models more than chance? (step 1)

## B1. Input
`results/dimed_errors/errors_44runs.npz`, sha256 starting 3a4c1fb53e95c176. e = ln(predicted / true) for the whole photo; **size error = |e|**. Raw, camera unknown.
**Eight models**, one run each, the run without a suffix: `depth_pro`, `depthpro2`, `foundationgeo`, `metricanything_pointmap`, `moge2`, `moge3`, `unidepth_v2`, `unik3d`. 28 pairs. `metric3d_v2` needs a lens and is left out; smaller or larger sisters are left out.
A photo whose value is missing or not finite for one of the eight is left out for all eight, counted and named.

## B2. Places
| Set | A place is | Places |
|---|---|---:|
| KITTI | one drive | 28 |
| NYUv2 | photo number // 8 (neighbouring photos; true rooms unknown) | 157 |
| DDAD | frame number // 80 (a stand-in: the true clips are unknown, so the range may be a little too narrow) | 50 |
| iBims-1 | one photo (rooms unknown, so the range is a little too narrow) | 100 |
| ETH3D | one site | 10 |
| HAMMER | one scene | 7 |
| DIODE | one scene, all its scans together | 6 |
The table is checked on all 4,325 names. S_h below is the number of places that remain after photos are left out.

## B3. The numbers
A_h(m) = mean size error of model m over the photos of set h. Q(m) = mean of A_h(m) over the sets, all sets equal. D = Q(a) - Q(b).
**Range:** rule 5 of X12 (`experiments/X12_reasoned_ideas/SPEC.md`): for each set alone, its places are redrawn 10,000 times (seed 20261223, the same draws for all models), v_h = variance of D; u_h = v_h S_h/(S_h-1); half range H = t x sqrt(sum u_h), 95%, degrees of freedom (sum u_h)^2 / sum(u_h^2/(S_h-1)).
- **Smallest visible gap** of a pair = H / larger of Q(a), Q(b), in %.
- **Gap** of a pair = |D| / larger of Q(a), Q(b), in %.
- A gap **survives** if |D| > H. With 28 pairs about one or two would survive by chance alone; this is said beside the table.
- A gap **survives 28 looks** if |D| is also larger than the half range at 1 - 0.05/28 (t at 1 - 0.025/28, same degrees of freedom).
All of it twice: seven sets, and KITTI + NYUv2 + DDAD.
Per set, KITTI, NYUv2, DDAD and iBims-1 are also shown alone. ETH3D, HAMMER and DIODE (10 places or fewer) get no verdict of their own.

# Part C. Could wrong metres change the order? (step 2)
If all true metres of set h have to be multiplied by k, every e of the set becomes e - ln k. How wrong a factor is = max(k, 1/k) - 1, in %; D = 0 counts as a flip. For each surviving gap:
1. **One set at a time:** the smallest wrong factor at which D reaches 0, in each direction; the smaller of the two counts (searched to a factor of 2; beyond that "none up to 2").
2. **All known doubts together:** every set with a figure is moved by the worst factor within its doubt, at the same time. Does D reach 0?
3. **Sets without a figure:** the smallest doubt x such that D can reach 0 if each of them may be wrong by up to x, each in its worst direction. The sets with a figure stay unmoved here. Searched to a factor of 2. Printed as a number; the word is "cannot be judged", and it stands beside every verdict.

| Set | Known doubt |
|---|---|
| KITTI | 1% (our own reading; nothing larger found) |
| NYUv2 | 3.5% (published for other sensors of this type) |
| DIODE | 4% if L1321 wins, else 8% (our arithmetic, if depth is measured along the slanted ray; one outside test disagrees) |
| DDAD, iBims-1, ETH3D, HAMMER | no figure |
A doubt of d allows every k from 1/(1+d) to 1+d.
**A gap flips within a known doubt** if it does so under 1 for a set with a figure, or under 2.

# Part D. The verdict on the gaps
- **HOLD, for known doubts only:** in at least 14 of the 28 pairs the smallest visible gap is under 5%, at least one gap survives, and no surviving gap flips within a known doubt. Added after the review, because one lucky pair among 28 would be enough otherwise: at least one and the same pair, with the same model ahead, survives 28 looks in both runs below. The sentence names these pairs.
- **NOT SUPPORTED:** in fewer than 14 pairs the smallest visible gap is under 10%. The sentence is: "gaps of 5 to 10% between these models are mostly too small for these test sets; of the larger gaps, <n> survive: <names>", counting the pairs that survive in both runs with the same model ahead.
- Each must be true for all seven sets AND for KITTI + NYUv2 + DDAD. Everything else: **IN BETWEEN**.

# Part E. Checks
1. Before the real run the programs must pass on made-up data. **Lens:** made-up round pictures cut (i) with L887, (ii) with L1321, (iii) EVEN, (iv) with a lens of 1,100 px, (v) with L887 and true turns of 28.5 degrees while the names say 20, (vi) with 886.81 px both ways, (vii) with 1,345 px both ways. Right answers: L887, L1321, EVEN, open, open, "L887, within 5%" with fy near 887, "L1321, within 5%" with f near 1,345. **Gaps:** hand-made numbers with known answers; a made-up file with the real names and one missing iBims-1 value through the whole program; and made-up models without any true difference, 2,000 sets: a gap may survive in 2 to 8% of pairs.
2. Another agent reviews these rules and the programs. Then the files are frozen (sha256 in `FROZEN.txt`) and each program runs once on the real data.
3. A second agent writes its own programs from this file alone, without seeing my results. Point values of B and C must agree within 1e-6, range ends within 5% of the range's width, median s and median f within 1%, median turn within 0.2 degrees, median miss within 0.5 px, shares of pairs within 5 points. If the two verdicts differ, the lens is open and the gaps are IN BETWEEN. If a number misses its tolerance, the cause is found and written down before any verdict is given.
4. A fault found after the run is written down with both numbers. No mark changes after the run.
