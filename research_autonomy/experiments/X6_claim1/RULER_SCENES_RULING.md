# Which scenes measure the ruler error, and how: ruling
Filed by the lead 2026-12-23 13:31 EST. No ruler error has been measured, no photo or laser file was opened for this. The ruling's text stands in `PROTOCOL.md`, section 5.

# 1. The judge
## Choice
Option (a) for trucks, the lead's proposal, with a new bound.

- **Scenes, trucks:** all 125 unpicked non-motorway scenes. Motorway may not stand in.
- **Unit, trucks:** the place. Squares are averaged inside a place, and the 26 places count equally. Whole places are redrawn, never scenes.
- **Bound, both sets:** the larger of (1) the formula now in `code/x6_truth.py`, with places redrawn, and (2) the bell-shaped bound. For 26 places, (2) is 1.30 x the measured value for tau_total and 1.33 x for tau_place.
- **Too few places:** if any part has values in fewer than 20 places, there is no run. A distance band with fewer than 10 is cut. Nothing may fill the gap.
- **Roof lasers:** part (c) is read up to 40 m only. For 40 to 80 m the value of 20 to 40 m is used, and the paper says that no second laser checks the truth there.
- **Wanderland:** the unit is the sixty-minute group (40 scenes in 26 groups), with the same formula and the same minimum.
- **Part (a) of section 5:** the slot takes the version the code calls `a2`, because the version as written is blind.

None of this depends on a measured ruler error. None exists yet.

## Why
**The report's decisive numbers hold.** I rebuilt them with my own code: 2,000 made-up worlds per kind, the 75 places left after D57, 55 map cells. The marks (M1, M3) used 800 worlds per case.

Each cell: share of worlds where the tau_total bound covers the true value, then mean bound / true value.

| World | (a) places | (b) one scene per place | (c) with 34 motorway | 125 scenes redrawn one by one |
|---|---|---|---|---|
| Each scene on its own | .97, 1.32 | .95, 1.36 | .93, 1.21 | .89, 1.14 |
| Scenes of a place alike | .97, 1.33 | .97, 1.34 | .94, 1.20 | .55, 1.07 |
| Error half from speed | .93, 1.30 | .92, 1.31 | .99, 1.40 | .24, .91 |
| Error all from speed | .88, 1.34 | .89, 1.37 | 1.00, 1.62 | .02, .70 |
| All areas but rural 2x worse | .98, 1.41 | .94, 1.47 | .63, 1.08 | 1.00, 1.50 |
| Residential 2.5x worse | .63, 1.10 | .60, 1.12 | .29, .93 | .21, .89 |
| 8% bad places (4x) | .83, 1.70 | .82, 1.76 | .83, 1.51 | .50, 1.15 |

**Scenes and unit**
- **Speed fits.** With places equal, the root mean square speed is 13.2 m/s, against 14.3 at the 75 scored places. Motorway has 21.5.
- **Scenes cannot be the unit.** 71 of the 125 lie at one spot.
- **Motorway can fail both ways.** It makes the bound up to 1.6 times too large, or covers only .29 to .63.

**Bound**
- **Two formulas, because each fails somewhere.** The bell-shaped one alone covers .81 when all error comes from speed and .77 with bad places. The larger of the two gives .88 and .83.
- **Minimum of 20 places.** If the six fastest places have no value, the bound still covers .89 with half the error from speed, but only .72 with all of it. With 16 places left it is .84 and .48. So lost places are printed with their speed.

**Part (a) as written measures nothing.** It is the median change over cells, so it stays 0 until half the cells change. The code's own log on a made-up doorway shows it (points 50 mm apart): real size error -.034, part (a) as written .000, `a2` -.034. The code prints both versions. Leaving that open would allow a choice after seeing the numbers.

**Roof lasers**
- The dataset paper rates them 35 m at 10% reflectivity and the side lasers 200 m. If range grows with the root of reflectivity, 80 m needs surfaces of about 52%, so beyond 40 m they mostly see bright things.
- I keep the band because the side laser is well inside its rating there, and (a) and (b) still test it.
- The risk is small unless far cells are many. An unseen far error of .05 moves a photo's median by .010 if 20% of its cells are far, and by .025 if half are. On a flat road, 40 to 80 m fills only about 1 of 36 rows.

**Wanderland.** The group is also the scored unit. In made-up data the bound covers .98 to .99, so it is on the safe side.

**Effect.** Harder than the old text: the factor rises from 1.18 (60 separate scenes) to 1.30, and part (a) now counts.

**Effect: harder to pass.**

## Other points
- **(e7), letting tau vary in every redraw: not adopted.** My check agrees with the report. At a true error of .02 and sharing .5, M1 rises from .17 to .33, and one set passes falsely in at most .024 of worlds. But it eases marks that were just confirmed. The margin it removes is the only guard against bad residential places and against errors this check cannot see. If the lead wants it, the last judge must rule before the first ruler number exists; after that it is closed.
- **Speed guard (e) and area weights (d): not adopted.** (d) rests on two residential places. I did not re-simulate either.
- **Fault in `code/x6_truth.py`, line 287:** a band whose bound cannot be read (`None`) is treated as 0 and is **not** cut. A band with no data is not cut either. Both must be cut.
- **Other changes needed in `code/x6_truth.py`** (I changed nothing): (1) read a list scene -> place or group; (2) average squares inside a place, weigh places equally, redraw places; (3) take the larger of the two bounds, with n = the smallest number of places behind any part; (4) stop if n is under 20, cut bands under 10 places, counting places and not scenes; (5) read (c) up to 40 m and give the 40 to 80 m band the 20 to 40 m value; (6) fill the slots from `tau_with_a2` only and print `tau_as_written` beside it; (7) drop `pick`, use the committed lists. Then a new review, with a made-up case for each rule.
- **The new part (a) can stop the run by itself.** By its formula, about 13% changed cells already give .019. How many cells the strict filter changes on real scenes is unknown. If it stops the run, that counts. Do not switch back to the old version afterwards.
- **Add to section 11 before measuring:** (1) tau is about 1.3 times the measured value, so the .025 rule needs a measured value of about .019 or less. At a true error of .02 the run would be allowed in only about 35 to 45% of made-up worlds, at .015 in about 95% (64% with a few bad places). (2) The bound covers only about .8 if a few places are bad and about .63 if residential scenes are much worse. M2 is the guard against a few bad rulers. (3) Part (a) was changed because the old form was blind. This is harder.
- **Add to section 9:** trucks without 40 to 80 m, and say so if this changes a mark. Reported motorway rows use the motorway ruler value, printed apart.
- **The order must be fixed:** commit this text, the code and the scene lists first, then measure. The .025 rule is applied to tau after the bands are cut. There is no second round of cutting.
- **Small corrections to the report:** after D57, 24 of the 26 ruler places lie within 1 km of a scored place; all 26 lie within 1 km of some picked scene. Two of the 26 places have scenes only 526 m apart, so chaining neighbours gives 25. The 26 places fill 23 map cells. With 23 units the factor would be 1.33 instead of 1.30. I keep 26.
- **Same calibration everywhere:** the small table holds one calibration per sensor for all 495 scenes. An error in it is common to all places, so it shows in tau_total and hardly in tau_place. M3 is the mark that uses tau_total.
- **31 of the 75 scored places** have no ruler scene within 5 km. Residential is thin: 3 ruler scenes in 2 places, against 13 scored places.
- **Not checked:** any real ruler error, the share of far cells, how many scenes have enough edges for part (b), M2, the chance of passing the whole test, and worlds with three equal parts (the report says they are milder). I read the selftest log of `x6_truth.py` but did not run it. I took the roof laser rating from a search summary of the dataset paper (arXiv 2407.07462), not from the paper itself. The same search showed an older OS0 sheet with 15 m at 10%, so please check the sensor version.
- **Limits kept:** public tables and made-up data only. I opened no photo and no laser file, ran no depth model, did not use the cluster, and changed no repo file or git state.
- **My scripts:** /private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/facts.py , /private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/own.py , /private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/marks_far.py , /private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/far.py . The folder is temporary.

# 2. The simulation it rests on
## Options
**No option covers the true value in 95% of worlds of every kind.** (a) comes close in calm worlds. All options fail when a few places are bad.

Set-up:
- Made-up errors on the real places, areas, speeds and months of the 165 candidates and the 78 scored places.
- 15 kinds of world, 1,000 worlds each.
- "True" = root mean square over the 78 scored key frames of that world.
- Bound = the larger of two: the formula now in `code/x6_truth.py` with each option's own units redrawn, and the bell-shaped bound (1.30 x the value for 26 places).

Each cell: share of worlds covered, then mean bound / true value, for tau_total. tau_place covers the same within .03 and is up to .07 larger relative to the true value.

| Option | Each scene on its own | Scenes of a place alike | Error half from speed | Error all from speed | All areas but rural 2x worse | Residential 2.5x worse | 8% bad places (4x) | 4% bad places (5x) |
|---|---|---|---|---|---|---|---|---|
| (a) 125 scenes, 26 places equal | .96, 1.32 | .97, 1.32 | .93, 1.31 | .89, 1.34 | .97, 1.38 | .63, 1.11 | .82, 1.65 | .78, 1.68 |
| (b) one scene per place | .95, 1.35 | .97, 1.34 | .93, 1.33 | .90, 1.37 | .95, 1.48 | .61, 1.14 | .81, 1.69 | .78, 1.75 |
| (c) 26 + 34 motorway | .94, 1.21 | .92, 1.20 | .99, 1.41 | 1.00, 1.62 | **.66**, 1.08 | **.30**, .93 | .83, 1.47 | .79, 1.57 |
| (d) weighted to the areas of the 78 | .97, 1.38 | .98, 1.39 | .94, 1.33 | .89, 1.32 | .96, 1.46 | .86, 1.69 | .83, 1.71 | .79, 1.74 |
| (d2) rural 64%, all else 36% | .96, 1.33 | .97, 1.33 | .92, 1.29 | .86, 1.30 | .98, 1.36 | .62, 1.10 | .81, 1.66 | .79, 1.68 |
| (e) as (a), plus a guard for speed | 1.00, 1.51 | 1.00, 1.50 | .99, 1.46 | .95, 1.42 | 1.00, 1.54 | .84, 1.23 | .90, 1.72 | .86, 1.76 |
| Wrong: 125 scenes redrawn one by one | .87, 1.13 | .54, 1.08 | .22, .90 | .02, .71 | 1.00, 1.47 | .23, .89 | .51, 1.14 | .50, 1.15 |
| Withdrawn: 60 by hash | .91, 1.21 | .62, 1.14 | .26, .92 | .09, .69 | 1.00, 1.59 | .40, .98 | .53, 1.21 | .55, 1.24 |

**What the table says**
- **The unit matters more than the choice of scenes.** `x6_truth.py` still redraws scenes. On the 125 scenes that covers only .02 to .54 when scenes of a place are alike or the error grows with speed.
- **The code's earlier formula was too tight.** With 26 places redrawn it covered .84 to .89 in calm worlds and about .75 with speed. The new formula with places redrawn covers .94 to .96 in calm worlds and .89 with speed.
- **(c) fails in a third world too.** If motorway scenes are half as bad at the same speed, it covers .61.
- **(d) hangs on one place.** Ruler scenes hold only 3 residential scenes in 2 places, but 14 of the 78 scored places are residential. The weights leave about 19 places that count instead of 26.
- **Bad places cannot be bounded from 26.** If 4% of places are bad, 26 places miss all of them in about 35% of cases.

**Effect on M1 and M3** (M3 in its new three-part form, commit 4693c06). Line spread .10, 78 places redrawn by 57 map cells, each scene on its own. Cells: share of worlds where M1 / M3 holds.

| Option | Sharing .5, tau .02 | Sharing .5, tau .03 | Sharing .6, tau .02 | Sharing .6, tau .03 |
|---|---|---|---|---|
| Ruler error known exactly | .42 / .91 | .12 / .88 | .83 / 1.00 | .43 / .98 |
| (a) | .18 / .84 | .02 / .64 | .52 / .98 | .10 / .87 |
| (b) | .17 / .82 | .02 / .61 | .48 / .98 | .10 / .85 |
| (c) | .26 / .87 | .03 / .75 | .63 / .99 | .19 / .93 |
| (c), error half from speed | .13 / .82 | .01 / .58 | .42 / .97 | .06 / .85 |
| (d) | .14 / .83 | .01 / .60 | .44 / .98 | .07 / .84 |
| (e) speed guard | .09 / .78 | .00 / .47 | .31 / .97 | .02 / .75 |
| (e7) as (a), tau varied inside each redraw | .33 / .89 | .07 / .80 | .69 / .99 | .23 / .95 |

**The new rule "no run if tau_total is above .025" (D56) bites first.** Share of worlds where the run is allowed, by true ruler error:

| Option | .015 | .0175 | .02 | .03 |
|---|---|---|---|---|
| (a) | .95 | .71 | .40 | .00 |
| (b) | .91 | .65 | .35 | .01 |
| (c) | 1.00 | .93 | .65 | .01 |
| (c), error half from speed | .90 | .54 | .23 | .00 |
| (d) | .90 | .62 | .29 | .00 |
| (e) speed guard | .76 | .39 | .09 | .00 |

With (a) the measured value must be about .019 or less, because .025 / 1.30 = .0192.

**False passes stay rare.** With a true sharing of .15, M1 and M3 together pass falsely in at most .009 of worlds with (a) and .017 with (e7). This holds even when the ruler error is fully tied to the models' shared error.

## Speed
Speed of the truck at the key frame, from a straight-line fit to the pose table over .5 s:

| Group | Scenes | Median, m/s | Middle half, m/s | Root mean square, m/s | Ground covered in 12.6 ms |
|---|---|---|---|---|---|
| Not motorway, all scenes equal | 125 | 2.7 | .1 to 7.1 | 7.6 | .10 m |
| Not motorway, 26 places equal | 125 | 13.0 (place means) | 5.9 to 17.3 | 13.2 | .17 m |
| Motorway candidates | 40 | 23.4 | 21.7 to 24.3 | 21.5 | .27 m |
| The 78 scored places | 78 | 14.7 | 7.1 to 17.7 | 14.2 | .18 m |

- **Motorway is a different speed range.** 31 of the 40 motorway scenes are above 20 m/s. None of the 125 others is, and only 2 of the 78 scored are. Six motorway scenes are slow, under 12 m/s.
- **26 places with equal weight nearly match the scored places:** 13.2 against 14.2 m/s. 26 plus 34 motorway places give 18.2, which is 1.28 times too fast.
- **Scenes with equal weight are far too slow.** 71 of the 125 lie at one spot, the truck terminal, with a mean of 1.6 m/s. 35 of the 125 stand still (under .5 m/s).
- **By area:** the median is 17.0 m/s in rural scenes, 5.5 in the city, 5.9 in residential streets (3 scenes) and 1.5 at the terminal.
- **Time gap between laser and camera:** left -12.7 ms, right +12.5 ms (medians, range 11.4 to 14.4). It is the same at every speed, so any time error that is left over grows with speed. The two sides have opposite signs. An error of the whole gap would partly cancel over the two photos; a wrong camera time stamp would not.

**Two facts from the positions**
- Each of the 26 ruler places lies within 1 km of a scored key frame. So the scenes are never scored, but the places are the same ones. That makes them good stand-ins for those places.
- 31 of the 78 scored places have no ruler scene within 5 km.

## Advice of the simulating agent
**Take (a), the lead's proposal, but change how the bound is computed.** Motorway places may not stand in. They are measured and printed apart, in no bound.

**Why (a)**
- Its places match the scored ones in speed (13.2 against 14.2 m/s) and roughly in area (16 of 26 places are mainly rural, against 50 of 78).
- It covers .96 to .98 in the calm worlds, .93 when half the error comes from speed, and .89 when all of it does.
- (b) covers the same, but its bound is slightly larger. It is a fair fallback if only 26 scenes can be processed.
- (c) looks better only if motorway behaves like the rest. If it does not, the bound is up to 1.6 times too large, or it covers only .30 to .66.
- (d) rests on two residential places.

**Text for section 5, trucks**
> All 125 unpicked non-motorway scenes. Squares are averaged inside a place, and the 26 places count equally. For tau_place, the average that is removed is also taken with places equal. Places are redrawn, never scenes. tau is the larger of (1) the bound in `x6_truth.py` with places redrawn and (2) the measured value times 1.30 (tau_total) or 1.33 (tau_place, with the average removed by dividing by 26). The 40 motorway places and each area are printed apart, in no bound.

**Changes needed in `code/x6_truth.py`** (I changed nothing)
1. `tau()` must know the place of each scene, weight scenes by 1 / (26 x scenes in that place), and redraw places.
2. "Bands with a part under 10 scenes" should count places.

**Say in section 11, before measuring**
- The bound is about 1.3 times the measured value, so the .025 rule needs a measured value of about .019 or less. At a true error of .02 the run would be allowed in only about 40% of cases.
- The bound does not protect against a few bad places (cover about .8) or against bad residential scenes (cover .63). M2 is the guard against a few bad rulers.
- "Never scored" is true of the scenes, not of the places.

**Something better, for a judge to rule on: (e7).** Today the ruler's uncertainty counts twice, once in tau's upper bound and once in M1's lower bound. Instead, let tau vary in every redraw: measured value x root of (26 / a chi-square draw), with 26 degrees of freedom for tau_total and 25 for tau_place.
- At tau .02, M1 rises from .18 to .33 (sharing .5) and from .52 to .69 (sharing .6).
- False passes were at most .017 in the 12 cases I tried, under the 2.5% limit.
- This eases the plan, so it must be decided before any measurement and named in section 11. The .025 rule should still use the bound from (a).

**I do not recommend the speed guard (e).** It covers .95 even when all error comes from speed, but at a true error of .02 it allows the run in only .09 of calm worlds.

**No choice of scenes rescues a ruler error of .03.** Even if it were known exactly, M1 would hold in only .12 (sharing .5) to .43 (sharing .6) of worlds, and the .025 rule would stop the run anyway.

## Limits
**Not measured:** no real ruler error exists yet. Every share above comes from made-up worlds. Which kind of world is the real one is unknown, so the table shows how each option can fail, not how likely that is.

**Assumptions**
- "True value" means what the same ruler check would give on the 78 scored key frames. If the check itself misses part of the laser's error, no option sees it.
- Each scene has one error, as if one of the parts (a) to (c) in section 5 dominated. This is the hard case. In a side test with three equal parts, option (a) with the 1.30 factor covered 1.00 in the calm worlds, .96 with speed and .91 with bad places.
- The two model lines are bell-shaped, with a spread of .10 and a sharing of .5 or .6. I also ran a spread of .15 with sharing .5: with (a), M1 / M3 hold in .47 / .90 at tau .02 and .17 / .84 at .03. Trucks that behave like KITTI are not modelled.
- The size of the bad places, the area factors and the month drift are my choices.

**Precision:** 1,000 worlds per cell, so shares are good to about .01 to .03. I used 2,000 redraws for the bounds and 500 for the marks.

**Not simulated**
- M2, and the chance of passing the whole test.
- Cutting distance bands with tau_place above .03, and the bias from cutting and measuring on the same scenes.
- Places where the roof lasers give no value.
- Using fewer of the 71 terminal scenes.

**Speed:** the .5 s and .2 s windows differ by at most 2.1 m/s in any scene. I also read poses, positions and area tags of the 330 picked scenes from the same public table, to compare speeds and distances. I opened no photo and no laser file, ran no depth model and did not use the cluster.

**Files that changed while I worked**
- `code/x6_truth.py` got a new bound formula. I rebuilt it in my own script and did not run the file itself. If it changes again, that row must be redone.
- `PROTOCOL.md` got a harder M3 and the .025 rule (commit 4693c06). The M1 and M3 tables use that version.

**Checks:** with 78 separate places and a known tau of .02, my M1 gives .44. `NOTES_score.md` reports .38 to .41 and the judge .50, so my M1 shares may be a little high. Nobody else has checked my code.

**Files** (I changed no repo file):
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/final.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/final.txt (main tables)
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/simr.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/sim2.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/marks.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/extra3.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/joint.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/newbound.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/speed.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/speed2.py
- /private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/units.py
