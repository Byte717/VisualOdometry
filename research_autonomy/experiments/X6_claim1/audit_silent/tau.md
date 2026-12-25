# Audit: do parts (a), (b), (c) bound the error of the laser truth?
2026-12-23. Made-up scenes only. No fresh photo, laser file, mask or table was opened; no code, plan or list was changed.

## Answer
**No. On foot, a misfit like the one in the dry run would have passed.** Only (b) looks at the photo, and it is right only up to a shift of about 15 cm. With the cloud 25 cm too low, the truth at 2 to 4 m was 10% off, (b) said 1.8%, no band from 1 to 16 m was cut and the run was allowed. On trucks the near bands were cut if both cameras were wrong, but not if only one was.

**(b) cannot say "badly wrong".** With the photo of another place, the truth was off by .29 in ln depth, (b) said .007 and τ_total was .014.

`x6_tau.py` itself does its sums right. The fault lies in the number that `fit()` in `x6_truth.py` hands to it.

## Test on foot
My own scenes: floor, walls, 9 to 14 boxes, posts and balls, true depth known. The project's own `cells`, `fit`, `change`, `look` and `tau` were called on them. 25 cm is 149 pixels at 2 m, 75 at 4 m and 30 at 10 m in a cut 1,520 wide, as in the dry run.

All numbers are root mean squares over places, in ln depth. A band is cut if τ_place is above .03.

| Cloud (places) | True, 2-4 m | (b), 2-4 m | τ_place, 2-4 m | True, after the cut | τ_total, after the cut | .025 rule |
|---|---:|---:|---:|---:|---:|---|
| right place (27) | .001 | .001 | .007 | .000 | .004 | run |
| 25 cm down (26) | **.101** | .018 | .026, kept | .005 | .007 | **run** |
| 25 cm ahead (26) | **.067** | .028 | .029, kept | **.024** | .019 | **run** |
| 25 cm to the side (26) | **.072** | .011 | .015, kept | **.019** | .011 | **run** |

Before the cut, "25 cm ahead" had a true error of .033 and a τ_total of .021; for down and side it was .004 and .005, inside τ_total. The score reads the median of a whole photo, and far things decide it. So a shift down or to the side mostly spoils the near truth, a shift ahead also the score.

**Where (b) stops working** (2 to 4 m, true / (b); 12 places at 10 cm, 10 at 15 and 20 cm, 26 at 25 cm):

| Shift | 10 cm | 15 cm | 20 cm | 25 cm |
|---|---|---|---|---|
| down | .044 / .045 | .058 / .046 | .079 / .017 | .101 / .018 |
| ahead | .026 / .028 | .043 / .046 | .059 / .045 | .067 / .028 |

## Why
1. **The fit has a box that the plan does not name:** 15 cm, .6 degrees, 30 ms. The plan says "to fit photo edges best". The box stands only in the code and in `NOTES_truth.md`. In a box four times wider, (b) said .085 of .099 (down) and .074 of .083 (ahead; 9 places). So the photo holds the answer and the search misses it.
2. **A fit at its limit is no warning sign,** although `NOTES_truth.md` says so. At 25 cm only 0, 1 and 5 of 26 fits (side, down, ahead) ended at a limit. The others stopped at a wrong spot inside the box.
3. **Nobody asks if the fit is good.** `x6_tau.py` files its place and number of outlines under `notes` and never reads them. A photo with under 50 outlines has no (b); the scene's other photos then speak for it, and such photos are not counted.
4. **The project's test shares the fault:** `t_shift` moves the cloud by 2 to 8 cm and at most .3 degrees, always inside the box.
5. (a) compares the cloud with itself, so it stayed at .003 to .004 in every case. (c) sends roof and side laser through the same camera pose, lens, photo time and truck path. It stayed at .001 for every common fault.

## Which wrong placements pass
| Kind (places) | What the parts say | Harm |
|---|---|---|
| Scale of cloud and path, 3% (8, foot) | (b) .001 | true .029, τ_total .006. Known, section 11 |
| Every range 3 cm too long (8, foot) | (b) .003 at 1-2 m | true .014 there. **New:** the plan names only scale. Any error along the line of sight is unseen |
| All lasers shifted alike, 25 cm down (13, trucks) | (c) .001, (b) .018 | **Caught:** 2 to 20 m are cut, the rest is right. With 26 places 10 to 20 m may stay (true .031, (b) .009) |
| **The same in one camera of two** (26, trucks; each of 13 wrong photos paired with two right ones, so not independent) | τ_place .016 at 2-5 m, .018 at 5-10 m; τ_total .018 | **No band cut, run allowed.** True .045 and .055 as scene mean, .092 and .111 in the wrong camera. With 13 places no band is cut either, but τ_total is .027: no run |
| All lasers turned 1 degree (6, trucks) | (b) .004, (c) .001 | true .015, τ_total .010 |
| Photo 30 ms off at 14 m/s (13, trucks) | (b) .041 at 2-5 m, (c) .002 | seen: that band is cut (true .050). Whole range .0002 |
| Photo 60 ms off (6, trucks) | (b) .022 at 2-5 m | true .41 there. Cut with 6 places; with 26 it may stay. Whole range .0003 |
| Motion taken out twice, 14 m/s (6, trucks) | (b) .009 at 2-5 m | true .016 there. Whole range .0004 |
| Focal length 3% too long (8, foot) | (b) .010 | true .016, τ_total .014 after the cut |
| Side laser alone 3% too long (6, trucks) | (c) .031 | **Caught:** no run. Here (c) does its job |

**The sum:** the root of the squares assumes that the parts do not pull the same way. If (b) and (c) are equal and of one sign everywhere, the true error is .027 and τ_total .025; with all three parts .034 and .025. For two parts this is small.

## Cheapest tests (no depth model, no scored photo)
1. **Run the dry run's outline check on all ruler photos and print the share of "yes".** It covers the gap of (b). On foot it said yes for 26 of 26 right clouds, for 0, 1 and 7 of 26 at 25 cm (side, down, ahead) and for 0 of 8 foreign photos. On trucks: 10 of 13 right, 0 of 13 down, 11 of 13 ahead (there the harm was only .003).
2. **After the repair, look wide on the dry-run photos.** Take the outline score at common shifts from -40 to 40 cm in steps of 10. Summed over 6 scenes, the best shift was 0 for the right cloud and exactly the opposite shift for 20 cm to the side, down or ahead. Each scene alone was within 10 cm of that. With a mixed shift and a 1-degree turn (4 photos) the best spot was not 0, but also not the right one. It shows that something is wrong, not what. It does not see scale.
3. **Move a real cloud that fits** (truck scene 23160c4b) by 25 cm and see what (b) says. The lead must say if the rules allow this.

## For the owner (I changed no rule)
- **Section 5, dry run, and runbook step 2:** "if only a check says no and no fault is found, this is written down and nothing is changed". The outline check is the only automatic alarm for this misfit, and it stops nothing. In the dry run it said no for 8 of 9 photos.
- **Section 5 (b):** should the box be in the plan, or go? This is a choice of rule, not a repair of a crash.
- **Section 11** says "On foot τ_total shows a shifted or turned camera". This holds only up to about 15 cm. I did not test turns on foot.

## Limits of this audit
- Real photos have more outlines and more clutter. The size of the gap there is not known.
- With under 20 places the plan stops the run anyway. In those rows I asked only the .025 and .03 rules. With 26 or 31 places the factor on τ_place is smaller (1.33 and 1.30, against 1.58 at 13), so bands are cut less easily, not more.
- Checked and right in `x6_tau.py`: factors 1.30, 1.33, 1.27, 1.30; bands, metres and signs; nan counts as changed in (a); squares inside a place before places.
- Scripts (not kept in the repo): `/private/tmp/claude-501/s/926784174036/scratchpad/tau`.
