# K1 notes, written before any scoring (2026-12-23)

Test: `context/driver/X1_ideas.md`, sections 3.1, 3.6 and 4 (K1). Marks unchanged. Script: `code/x1_swap.py`. Data on ilab1: `/freespace/local/$USER/x1/K1/out`.
Nothing has been scored. Only the **pilot hosts** (ranks 80 to 87 of each family, not among the 400 to be scored) were matched, built and looked at.

## Main finding of the build: the main arm is empty

Arm 5 asks for a border that agrees within 5% (90th percentile, loosened once to 8%) and an inside that differs by at least 15% (median). In these photos such swaps hardly exist.

| Pilot, 40 hosts x 2 tile sizes = 80 cases | Share with 2 arm-5 donors |
|---|---:|
| Border limit .05 (spec) | **0%** (no single candidate in any case) |
| Border limit .08 (spec, loosened once) | **0%** (no single candidate in any case) |
| .08, but up to 240 places per host in place of 12 | 1% |
| Needed for a valid test | 60% |

With none in 40 hosts, the true share is very likely below 8%. So the scored run, done exactly as written, will fail its own validity rule. Q1, Q2, Q3, travel and the seam probe all rest on arm 5 and would have no data.

**Why.** Surfaces are continuous. If 90% of the outline agrees, the inside is nearly always the same wall or floor: among candidates that pass the border at .05 the median inside gap is about .01 to .02 and the 99th percentile is under .05. Only a thing that hangs free inside the tile would pass.
**It is not a matcher fault.** In made-up rooms with boxes hanging in front of a wall, the same code finds them: two donors in 20% of cases at .05 and 47% at .08. The depth of the built pictures agrees with the matcher's number (median difference .0003).

**What would fill the arm** (matching only, no model output, pilot hosts; share of cases with 2 donors at inside gap >= .15):

| Rule for the border | 12 places | up to 240 places |
|---|---:|---:|
| 90% within .08, colour rule (spec) | 0% | 1% |
| 90% within .08, no colour limit | 0% | 7% |
| 75% within .08, colour rule | 0% | 9% |
| 75% within .08, no colour limit | 16% | 53% |
| 50% within .08, colour rule | 19% | 53% |
| 50% within .05, no colour limit | 59% | 82% |
| colour rule only, no depth rule | 85% | - |

If the colour limit is dropped, arm 3 gets strong colour steps too and becomes a heavy disturbance in itself (seen by eye), so arm 5 would be judged strictly.

I changed nothing. Any change of the arm is a new version of the test and is for the lead and the driver to write down before scoring.

## Open choices (simplest reading, fixed before scoring)

**Photos**
1. A frame's filter (al < .25, |e| < 1) and its site role come from its full native view (v0) in `train_c1.load` over all eight target dirs. The script asserts that every host and donor site has role `train`. A site is C1's site (`scene`), so two rooms of one made-up house, or two volumes of one Hypersim scene, count as two sites.
2. Hosts: frames in sha256 order of `x1:<id>`, one per site (TartanAir two), kept only if the crop is at least the canvas size (no enlarging) and 12 valid places exist at **both** tile sizes. This favours frames with dense depth: MetricScenes needed 258 tries for 88 hosts, TartanAir 428.
3. Donors: sites in sha order, one frame per site per round, until 600. Donors must also be at least canvas size. **TartanAir has only 345 such frames** (46 sites), so it has 345 donors, not 600.
4. PanoInfinigen indoor = ids that start with `indoor`.

**Canvas and geometry**
5. Canvas = one of the 12 C1 shapes (about 1,200 tokens), so tiles are 3% and 12% of the picture. The crop is cut on whole pixels (stretch under 0.3%, included in the camera matrix). Shrinking is by area averaging.
6. Donors are used, and predicted, inside the same kind of crop. The donor photo's own error is therefore read under the same setting as the host's.
7. The yaw turns about the camera's own vertical axis (no gravity is known). The result is exact in any case.
8. "Never enlarged" is tested at the tile's four corners and centre: one canvas pixel must cover at least one donor pixel in every direction. For arm 9 the 1.41 times larger content must pass too; otherwise the second arm-5 tile is tried, otherwise arm 9 is left out.
9. Depth is read by nearest sample; unknown depth stays unknown. Truth and predictions are compared at every second pixel.

**Matching**
10. Depth must be known on 80% of the tile in the host and in the donor. The inside gap uses points 7 px apart, without the outer token row, where both are known.
11. "2 donors" = two different donor frames. For each donor frame the best candidate is kept, then the best 20 frames, then 2 at random.
12. Share of hosts with 2 donors = share over host-and-size cases, all families together. The one loosening to .08 is applied to arms 4 to 7 of all families at once. Arm 2 stays at .05.
13. Colour gains and the colour gap come from the 48 border points. Arm 8 gets no gain (plain CutMix).
14. Own output (arms 6, 7): candidates come from the same pool (36 of 48 points measured, tile known in 80%), because the test must know their true depth. They are ranked by the 90th percentile of the Bhattacharyya distance along the border; as many are accepted as in the measured arm. The inside rules and the "best 20" score use the mean ln depth of the five models.
15. Arm 2: closest look = smallest mean colour difference over the tile after the gain. Pool = the 600 donors, same site allowed, the host frame itself not.
16. Arm 1 sits at the place of the first arm-5 tile (first place if there is none). Arm 3 uses the two arm-5 places.
17. Arm 3: the difference (arm-5 tile minus host) on the tile's outermost pixels is added to the host's own tile, straight inward, and falls to zero over 21 px.

**Models**
18. No intrinsics are given to any model. MoGe-2: `num_tokens = h x w`, full precision, no mask. The other four: `models.py` as in the ensemble.

**Statistics**
19. Band = 3 tokens around the tile, cut at the picture edge. A median needs 30 known samples.
20. X is computed per picture, then averaged. For arm 4 the seam control is the arm-3 picture with the same number (first with first), at another place.
21. Q1 "in 3 of 5 families" = X >= .03 with interval above 0 in each of them.
22. Q2: large tiles, arm 5 minus arm 3 at the same place; rank correlation within each family, mean over three model pairs and five families.
23. Q3 target: the same quantity (arm 5 minus arm 3), MoGe-2, both sizes. The one-variable model is the same boosted trees on the true step alone. True step = median ln truth inside minus in the band.
24. Travel: arm 5, MoGe-2, both sizes, one constant per family. Host error = median outside the tile in the untouched host.
25. "Labels from own output hide x% of |G|": the error is read again with the five-model mean as truth on both sides of the border.
26. X1.7: arm 8, tile error in the swap against the untouched host's error outside the tile, both sizes.
27. Seam probe: each token of the tile's outer ring is one sample; MoGe-2 encoder output; first arm-5 picture against arm 1.
28. Poisson repair (only if arm 3 has the larger |G|): every paste except arm 1, arm 3 included, gets the smooth field that closes its colour step.
29. With fewer than 30 arm-5 pictures the script does not compute the marks that rest on it and prints the verdict as open.

## Checks
- **Geometry** (12 made-up scenes, drawn again directly from the turned or mirrored camera, off-centre cameras, coarse depth): colour difference .2 of 255, offset .03 px (median), depth exact except at edges. Three wrong versions are caught: half a pixel off (.6 px), turned the wrong way, depth not corrected for the turn (3%).
- **Whole path** on a made-up tree with stand-in models: errors put in come back within .0001; travel weights .5 and .3 come back as .50 and .30.
- **Marks:** a made-up effect passes all marks; the empty one is killed with a valid test; an empty main arm leaves the verdict open.
- **Pilot, MoGe-2:** arm 1 median host shift .0008 (mark .003). Arm 2 .0094 on 30 pictures (mark .010), so **arm 2 is close to its limit**.
- **Pilot, other models:** arm 1 median host shift .0007 to .0014.
- Re-paste on real photos: offset .02 px (median), .09 (worst), signed mean .002; depth the same on 99.9% of pixels.
- Arm 9 (100 pilot tiles): equal to the normal tile enlarged afterwards (offset .02 px, label .0008).
- **By eye:** 88 real pilot swaps (arms 2, 4, 6, 7, 8) with their true depth. Depth runs on across the border in arms 2 and 4; content is upright, not enlarged, not doubled. Arms 3, 5 and 9 and the Poisson repair were seen in made-up rooms or drawn on 8 real pilot photos from other arms' recipes, since arm 5 is empty.

## Pilot numbers (40 hosts, 80 cases, limit .08)
| Arm | Pictures | Cases with at least one |
|---|---:|---:|
| 1 re-paste | 80 | 80 |
| 2 near-identical | 30 | 30 |
| 3, 5, 9 | 0 | 0 |
| 4 full match, measured | 70 | 38 |
| 6 full match, own output | 68 | 38 |
| 7 border only, own output | 7 | 4 |
| 8 no match | 80 | 80 |

- Median candidates per case (small / large tile): ARKitScenes 91,978 / 80,919; Hypersim 99,780 / 93,312; MetricScenes 74,922 / 62,145; PanoInfinigen 46,552 / 30,186; TartanAir 29,317 / 19,532. The spec expected about 130,000.
- Large tiles are matched rarely even in arm 4 (0 to 0.75 pictures per case, 2 wanted).
- Own output: the seven arm-7 pictures have a **measured** border gap (90th percentile) of .16 to .69, median .46. They are not border matches at all. Arm 6: median .16.
- Seconds per picture on an A4500: MoGe-2 .12, UniDepthV2 .12, UniK3D .12, MetricAnything .48, FoundationGeo .33. Matching: about 1 s per case with 16 processes. All 2,745 donors are already predicted by all five models.
- Scored run as written: about 3,400 pictures (not 11,200), about 30 GPU minutes, 15 to 25 minutes of matching.

## How to run (stage 3, only after the lead has ruled on the empty arm)
`O=/freespace/local/$USER/x1/K1/out`. CPU: `python x1_swap.py pick /freespace/local/$USER/train $O main 0 80`. GPU: `base $O <model> main` for the five models. CPU: `match $O main`, `build $O main`. GPU: `run $O main <model>` for the five. CPU: `rows $O main`, then once `score $O main <json>`.

## Stage 3 changes, 2026-12-23 12:32 EST (nothing scored)
Ruling 2 (`RULING_2.md`) closes K1 as "not valid", so the scoring run was not started and the 400 hosts to be scored were never picked. The code faults found by the reviewer are fixed for the successor K1b. Everything below ran on made-up data only.

| Reviewer's point | Confirmed by | Change in `code/x1_swap.py` | Check after the change |
|---|---|---|---|
| 1. Main arm empty | pilot counts read again: 0 of 80 cases with any arm-5 candidate, at .05 and at .08 | none possible | - |
| 2. Amendment 1 not built | steps flattened by 20% plus private noise .08: the old script says Q2 pass (.485) | Q2 now needs both conditions: raw >= .30, and >= .15 after a cubic fit on the true step, both with intervals above 0. If only the raw one passes, it prints "models flatten depth steps" | after the fit .013 [-.026, .056]: Q2 fails. A real shared effect still passes: .546 [.492, .588] |
| 3. Invalid test still prints verdicts | 40% of cases with two donors: the reviewer's finding, seen in the code | if the validity rule fails, every verdict reads "not valid", every pass or kill field is empty, and the failed rules are listed. Missing match counts, or a missing arm 3, also count as not valid | five invalid cases, all "not valid" |
| 4. Seam control wrong in the repair | 40 made-up tiles: inner part of arm 3 moved by a median of 7.2/255 (worst 11.9) | arm 3 now copies the step that is left in the *repaired* arm-5 tile | inner part moves by 0; outermost pixels equal arm 5's. All other arms, and all plain pictures, are unchanged to the last bit |

**Choices made for point 2:**
- The fit is ordinary least squares over all families together, on G of arm 5 minus arm 3, once per model. Only the large tiles are used, because the other models run only at that size.
- The fit is done once, not again in each bootstrap draw. My own separate calculation repeats it in each draw and gives the same intervals within .004.

**One small extra change:** X1.7 now reads "open" when arm 8 was not measured. Before, a missing number read "alive".

**Self test, new version** (md5 062064751178071bc8af950a816eb9ad)
- Geometry and whole path: passed on the Mac.
- Marks: passed on the Mac, but with a quadratic fit in place of the boosted trees, since the Mac has no scikit-learn. The trees code is unchanged.
- With the real trees, the flattened case and the real effect ran on the cluster and gave the expected Q2. The iLab login then ran out, so **the full self test on the cluster has not been read.** Its log should be in `/freespace/local/$USER/x1/K1/t/selftest4.log` on ilab1.
- **The copy in `code/ra` on the cluster is still the old script.** Replace it before any reuse.

**Left for K1b, not changed:** the reviewer's other minor points. These are: donor errors that vary over the picture in the self test; the object's mask for the inside median; the seam probe on cases that have both arms; arm 2 close to its limit.
