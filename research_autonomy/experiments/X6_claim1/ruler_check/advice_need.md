# Advice from the end: which misplacement changes the verdict?
2026-12-23. One adviser, alone; nobody has checked this. Only made-up data. No photo, laser file, mask, table, drawing or model error of the fresh sets was opened, no rule or code changed. Everything is **measured** on made-up data unless marked quoted, estimated or guessed. Changes of a rule are proposals to the owner.

## Answer
1. **An error that the ruler step does not see changes the verdict from about .025 (ln depth, the same everywhere) or .04 (different from place to place).** In my scenes that is a cloud 12 to 18 cm off on foot, by direction (sideways: over 50 cm). On trucks it is about 7 cm down, 14 cm in mixed directions or a turn under 1 degree; ahead or sideways even 50 cm does no harm there.
2. **Trucks: in my scenes the present rules stop what is harmful, if both cameras are wrong. Foot: they do not.** A cloud 50 cm too far ahead passed every rule (tau_total .019), and a false claim then held all marks on foot in half of the runs. The usual effect is another one: a refutation disappears.
3. **New fault: part (b) is too small even with a perfect fit.** It takes the plain median over cells, which stays at 0 until half of the cells are wrong. The score moves long before that: 25 cm down on foot, a perfect fit reads .001 over the whole range and the score moves by .043 (root mean square). The plan repaired this in (a) for the same reason, but not in (b) and (c).

## How I counted
- 24 scenes on foot (room, street, square) and 24 on trucks, with posts, boards in the air, tiles, posters and stripes. `cells`, `front`, `fit`, `change`, `rule`, `stats` and `verdict` are the project's own.
- "Score moves": the median error of a photo when a model's own cells scatter by 10%, the number the plan uses for (a). Mean / spread are over places.
- False claims, one set, spread of the lines .10: **H1** = half 1 false (c_place .15). **H2** = half 2 false (c .15, c_place .5, averages of opposite sign, ruler error in the worse direction). **None** = nothing shared. A right ruler gives a false pass in .00 to .01 and refutes None in .76 (foot) and .58 (trucks).

**Unseen error at which a false claim passes in 5% of runs** (same everywhere: H2; place to place: H1; 100 runs per point on foot, 250 on trucks; spread of the lines .06 / .10 / .15)
| The ruler step says | same everywhere, foot | trucks | place to place, foot | trucks |
|---|---|---|---|---|
| .010 | .015 / .017 / .026 | .015 / .019 / .024 | .031 / .045 / .060 | .029 / .043 / .060 |
| .015 | .025 / .025 / .028 | .023 / .026 / .032 | .038 / .049 / .063 | .037 / .048 / .062 |
| .020 | over .08 / .028 / .036 | over .08 / .030 / .034 | .046 / .060 / .072 | .046 / .058 / .066 |

## From centimetres to c and to the verdict (nothing cut, the ruler step says .015)
| Cloud | Foot: score moves | c_place .15 / c .15 become | false pass H1 / H2 | None refuted | Trucks: score moves | c_place / c | H1 / H2 | None refuted |
|---|---|---|---|---|---|---|---|---|
| 10 cm down | -.004 / .019 | .18 / .18 | .00 / .02 | .67 | -.024 / .003 | .15 / .27 | .00 / **.07** | .56 |
| 25 cm down | -.015 / .041 | .27 / .29 | .03 / **.14** | .28 | -.062 / .007 | .15 / .45 | .00 / **.51** | .55 |
| 25 cm ahead | -.023 / .020 | .18 / .28 | .00 / **.09** | .60 | .000 / .002 | .15 / .15 | .00 / .01 | .58 |
| 50 cm ahead | -.045 / .039 | .26 / .41 | .01 / **.60** | .23 | .001 / .005 | .15 / .16 | .00 / .01 | .58 |
| 50 cm to the side | .013 / .019 | .18 / .23 | .00 / .03 | .66 | .012 / .008 | .16 / .21 | .00 / .02 | .55 |
| 10 cm, other direction at each place | .014 / .016 | .17 / .23 | .00 / .02 | .69 | .007 / .015 | .17 / .19 | .00 / .02 | .52 |
| 25 cm, other direction at each place | .030 / .041 | .27 / .35 | .03 / **.30** | .22 | .016 / .040 | .27 / .29 | .02 / **.12** | .21 |

A common shift mostly raises c (M3). A shift that differs raises c_place too (M1, M2). A turn of 1 degree is harmful on trucks (H2 .11), not on foot (.02).

**By band, 25 cm: how far the score moves (root mean square) / what (b) says / what a c_place of .15 becomes**
| | 2-4 m | 4-8 m | 8-16 m | 16-30 m | | 5-10 m | 10-20 m | 20-40 m |
|---|---|---|---|---|---|---|---|---|
| Foot, down | .084 / .042 / .50 | .078 / .045 / .27 | .099 / .064 / .42 | .022 / .001 / .16 | Trucks, down | .093 / .046 / .19 | .082 / .056 / .17 | .037 / .032 / .15 |
| Foot, ahead | .039 / .030 / .22 | .023 / .014 / .17 | .009 / .005 / .16 | .012 / .006 / .15 | Trucks, mixed | .064 / .041 / .38 | .052 / .042 / .32 | .029 / .030 / .20 |

## Which present rule stops it?
Left word: (a) as in my scenes. Right word: (a) set to 0, as in tidy scenes.
| Cloud | Foot | Trucks |
|---|---|---|
| right | run / run | run / run |
| 10, 25, 50 cm down | stop / stop, by "20 places" and "half of the cells". tau_total said .010 or less at 25 cm (true, after the cut: .022) | stop / stop: at 10 cm by .025, at 25 cm no band is left |
| 25 cm ahead | **run / run**: H2 .01, but a right refutation of H2 falls from .32 to .04 | run / run, harmless |
| 50 cm ahead | **run / run: H2 .52 / .51**, tau_total .019, true .06 | run / run, harmless |
| 50 cm to the side | **run / run**: H2 .02, the refutation falls to .08 / .12 | run / run, true .016 |
| 10, 25, 50 cm mixed; turn 1 and 3 degrees | stop / stop | stop / stop |

- **Do not lean on the stops on foot.** They come from cut bands, not from the .025 rule. In the auditor's scenes 25 cm down, ahead and sideways were all allowed on foot, and on trucks 25 cm down in one camera of two (quoted, `tau.md`). The limit .03 for a band sees differences between places only: the common part is subtracted first.
- **Both sets are the best guard:** with 50 cm ahead on foot and right trucks, both pass falsely in about .5 x .01 = .005 (estimated, sets independent).

## Recommendations, one per question
**1. Misplacement. Read (b) and (c) of a photo as the larger of two numbers: the plain median, and how far the median moves when the other cells scatter by 10%, as in (a).** It can only raise a photo's value. With the fit as it is, it stopped all three bold cases of the table (25 and 50 cm ahead, 50 cm sideways), with and without (a). Right trucks and tidy right walks still ran. It also stopped 10 cm sideways on foot, which is harmless.
*Strongest reason against:* it does not cure the box of `fit()`; at 25 cm ahead it stopped only just (.026 and .029 against .025). In my cluttered walks it also stopped a right cloud: the share of truth cells left fell from .53 to .43.

**2. Passers-by on foot.**
| Trail in the photos of so many of 104 groups | nobody | at 3 m: 2 | 5 | 10 | at 6 m: 20 | all 104 | walks ahead: all 104 |
|---|---|---|---|---|---|---|---|
| score moves there | 0 | +.22 | +.22 | +.22 | +.024 | +.024 | +.011 |
| H1 / H2 pass | .00 / .00 | .00 / .01 | .01 / **.11** | **.18** / **.49** | .00 / .00 | .00 / .06 | .00 / .00 |
| None refuted | .79 | .35 | .05 | .00 | .73 | .65 | .76 |

**The two readers look, apart, at the drawings of all 150 ruler photos (never scored), whatever the dry run shows. Question: do person-high laser points cover over a tenth of the photo where the photo shows nobody? One such group of 31, or one such dry-run photo: no run, and question 4 applies. No filter is invented afterwards. None: run, and the paper says that up to 9% of the groups may still hold one.** One of 31 means about 3 of 104 groups (at most 15), and 2 to 5 already matter. This changes "only step 2 shows drawings", so it needs the owner. Smaller trails are counted and printed.
*Strongest reason against:* none in 31 does not prove enough. 9% is 9 or 10 groups, where H2 passes in up to half of the runs; 59 clean groups would be needed for 5%. And a post that a reader takes for a person stops a good test.

**3. Mirrored points on trucks.** Road silent beyond 10 m: the score moves by -.039 (.060 at most), beyond 20 m by -.010. (a) says .005, as on a dry road.
| Such places of 75 (from 10 m) | 0 | 7 | 15 | 25 | 40 | 75 |
|---|---|---|---|---|---|---|
| H2 passes, spread .10 / .06 | .01 / .00 | .01 / .00 | .03 / .02 | .05 / .05 | .09 / .13 | .21 / .20 |
| H2 rightly refuted | .18 / .22 | .14 / .09 | .08 / .03 | .05 / .01 | .03 / .00 | .01 / .00 |

By the tags in our committed lists, 17 of 125 ruler scenes in 6 of 26 places are rain, none tagged dark. 45 of the 75 scored places share a recording with a scene of our ruler list (judged by the scene name): 8 of them one with rain only, 5 one with some rain. For the other 30 our lists say nothing.
**Measure without a score: count the truth cells whose laser point lies over .3 m under the road, by code, in all ruler and scored truck photos; print counts for rain and dry apart. In (a), and only there, count them as changed cells. If they are found, nothing else changes: tau rises, and the .025 rule decides.** In my wet streets this finds .91 of the wrong cells (.86 from 20 m), none on a dry road, and (a) then says .040 where the score moves by .039. (a) is already read from scored photos and can only raise tau. If all 6 rain places mirror from 10 m, they alone bring tau_total to about .025 (estimated).
*Strongest reason against:* my road is flat. On a real one the height of the road must be known; a dip or a kerb gives false alarms that can stop a good run, and things lower than .3 m are missed. It is also new code after the dry run, so it needs a review.

**4. A fault in the data of one set that cannot be repaired.** A test on the other set alone is **not** the claim: the claim names two sets, a pass needs both (sections 1, 7), and section 5 says no run if either fails. Running anyway would be an easier rule.
**Keep "no run". The good set stays closed. The lost set is replaced before registration, by a date the owner sets now, with its own trial drawings and ruler and the same minimums; else the test ends.** SYNS (56 places) cannot replace the walk. Then we may say only: "The test was not run. In __ of __ trial scenes of __ the laser points did not lie on the photographed things, and we could not repair this. No depth model saw a fresh photo." Nothing about shared errors at new places, and nothing about how good the other set looked.
If the owner ever registers a one-set test as a **new and smaller** question: "on this set" or "refuted", never the claim. A refuted half 1 is then safe, because independent ruler errors only raise c_place. A refuted half 2 is not: a common ruler error of +.05 refuted a true claim in .13 (foot) and .11 (trucks) of runs, against .01 and .00.
*Strongest reason against:* no open set can replace the walk today (quoted, `oneset.md`), so this may end the test for good, although the trucks alone could refute the general claim honestly.

## Weak points
- 24 made-up scenes per set, boxes only, level camera, no noise on foot, one photo per place, 24 places instead of 31 and 26. Real numbers can differ by a factor I do not know.
- The 10% scatter of a model's cells is the plan's number, not measured here. With less scatter the score moves less.
- Shares from 100 to 250 runs: good to about .02 to .05. The centimetres in the answer are read between 0, 10, 25 and 50 cm, good to about 5 cm. H2 takes the worse sign of the ruler error; with the other sign false refutations rise instead.
- A trail is taken to fill all photos of a group. If it fills one of three photos, its weight is a third.
- Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/need_end` (geo.py, pool.py, chain.py, final.py, mix.py, trail.py, wetflag.py, ref.py).
