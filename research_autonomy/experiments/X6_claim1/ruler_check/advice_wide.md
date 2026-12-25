# Advice: a wider search for part (b)
2026-12-23. Made-up scenes only. No fresh photo, laser file, mask or table was opened; no code, plan or list was changed. "Measured" means: measured on made-up scenes.

## Answer
1. **A wide search finds the lost cloud.** On foot, cloud 25 cm off: today's search ends within 5 cm of the right place in 0 of 66 photos, a wide one in 89%.
2. **But its value should not go straight into τ.** With a right cloud it jumps to a wrong far place in 4 of 106 photos on foot (0 of 46 on trucks). In my made-up sets on foot that alone cut a good distance band in 43% of the cases.
3. **It does not replace a gate.** With the laser of another place it reports .095 where the truth is off by .224.
4. **Advice: both, as an alarm.** The value of (b) stays the near search, and the plan names its box. The wide search and the outline check raise an alarm per photo. A scene is in alarm if all its photos are. Then the larger value counts, and too many such scenes stop the run. This can only make today's rule stricter.

## The search I tested
Box four times wider (60 cm, 2.4 degrees, 120 ms). Pull to zero 16 times weaker. Starts: the given place, and the six best of 124 coarse places (26 and 52 cm along each axis). The best end place counts.
- **The pull must become weaker.** With today's pull a cloud 40 cm off was found in 12% of 26 photos, with the weak pull in 54%, with several starts in 77%.
- **Not wider than four times.** Twice is too small (40 cm off: found in 0 of 46). Eight times is too noisy (next table).

## Right cloud: what a wider box adds by chance (measured, root mean square, ln depth)
| Box | Foot, whole photo | Foot, 4 to 8 m | Photos with a band over .03 | Moved over 10 cm | Trucks, whole / 5 to 10 m | Seconds per photo |
|---|---|---|---|---|---|---|
| today | .002 | .004 | 0 of 106 | 0 | .002 / .002 | .3 |
| twice | .002 | .007 | 1 | 1 | not run on all | .4 |
| four times, several starts | .007 | .026 | 6 | 4 | .002 / .004 | 1.5 |
| eight times, several starts | .028 | .048 | 10 | 6 | not run on all | 2.2 |

All four far jumps happened on open ground with few outlines (89 to 202 outline points). In 47 crowded scenes there was none. One single photo carries much of it: without it .026 becomes .013.

## Moved cloud: true error / (b) today / (b) wide (measured, root mean square)
| Cloud | Foot 2 to 4 m | Foot whole photo | Trucks 2 to 5 m | Trucks whole photo | Found within 5 cm on foot, today / wide |
|---|---|---|---|---|---|
| 10 cm off | .024 / .020 / .028 | .010 / .011 / .011 | .024 / .022 / .024 | .003 / .004 / .004 | .91 / .93 |
| 15 cm | .035 / .026 / .038 | .015 / .015 / .017 | .038 / .032 / .039 | .003 / .005 / .005 | .78 / .91 |
| 25 cm | .069 / **.021** / .063 | .028 / **.014** / .028 | .069 / **.024** / .062 | .005 / .007 / .008 | .00 / .89 |
| 40 cm | .121 / **.019** / .101 | .046 / **.015** / .044 | .105 / **.012** / .087 | .009 / .009 / .018 | .00 / .78 |
| of another place | .343 / .028 / .127 | .224 / .014 / .095 | .379 / .017 / .052 | .152 / .007 / .053 | does not apply |

- Up to 10 cm both searches are mostly right. From 25 cm on, today's stays at .01 to .02 near the camera, however large the error is. The wide one reports 83 to 91% of it there.
- Farther out the wide value can be too large: foot, 8 to 16 m, 25 cm off: true .043, wide .104. That is the safe side, but it is noise.
- Photos per row: foot 46 (66 at 25 cm), trucks 16. Directions: up, down, ahead, back, left, right in turn. Size plays no role: 380 and 1,516 pixels gave the same picture (12 and 8 photos).

## Alarm: share of photos (measured)
| Cloud | Outline check says no (foot / trucks) | Wide search moves over 10 cm or 1 degree | Either |
|---|---|---|---|
| right | .02 / .04 | .03 / .00 | **.04 / .04** |
| 10 cm off | .63 / .56 | .52 / .50 | .80 / .81 |
| 15 cm | .72 / .50 | .98 / 1.00 | **1.00 / 1.00** |
| 25 cm | .89 / .69 | 1.00 / 1.00 | **1.00 / 1.00** |
| of another place | .98 / .94 | .98 / .94 | **1.00 / 1.00** |
| turned 1.5 degrees (12 photos, foot) | .67 | 1.00 | 1.00 |

- **They cover each other's gap.** 25 cm ahead or back: the outline check says no in 74% on foot and in 1 of 6 on trucks; the wide search sees all.
- **The outline check must be asked before the fit.** Asked at the place the wide search found, a foreign cloud passes in 74% (foot): the search finds some place that looks good.
- Why 10 cm: up to there the near value is mostly right (91% within 5 cm). Why 1 degree: right clouds gave up to 1.2, 95% under .7; at 1.5 the near search found only .4.

## What it does to the run (measured with the formulas of `x6_tau.py`, 100 made-up sets per row)
31 places on foot with 3 photos, 26 on trucks with 2; (a) set to .004, no (c). Each cell: share of sets with **all distances kept / some bands cut / no run** (no band left, τ_total over .025, or alarm).
| Wrong clouds | Today | Wide value straight into τ | Alarm rule | Today: true error left / τ_total |
|---|---|---|---|---|
| none, foot | 1.00 / 0 / 0 | .57 / **.43** / 0 | .99 / .01 / 0 | .001 / .006 |
| none, trucks | 1.00 / 0 / 0 | 1.00 / 0 / 0 | 1.00 / 0 / 0 | .001 / .006 |
| foot, 25 cm, 3 of 31 | .81 / .19 / 0 | .05 / .70 / .25 | 0 / 0 / 1.00 | .003 / .006 |
| foot, 25 cm, all | .30 / .70 / **0** | 0 / .01 / .99 | 0 / 0 / 1.00 | .011 / .011 |
| foot, foreign, 1 of 31 | .94 / .06 / 0 | .04 / .61 / .35 | .05 / **.78** / .17 | .015 / .006 |
| foot, foreign, 3 of 31 | .88 / .12 / **0** | 0 / .21 / .79 | 0 / 0 / 1.00 | **.039 / .006** |
| trucks, 25 cm, all | .88 / .12 / 0 | 0 / 1.00 / 0 | 0 / 0 / 1.00 | .004 / .008 |
| trucks, foreign, 3 of 26 | .95 / .05 / 0 | 0 / .66 / .34 | 0 / 0 / 1.00 | .013 / .006 |

- **Gap that stays:** one foreign cloud in 31 places is under the 5% limit. In most sets bands are cut, but the run is not stopped; the true error left is then .030 at a τ_total of .006. A limit of "no scene at all" closes this. By chance it would stop a right set in about 3% (foot, 50 scenes) and 17% (trucks, 125 scenes) of cases (calculated from .0005 and .0015 false alarms per scene).

## What the plan must say (proposal; the owner decides, before the ruler step)
- **Section 5 (b), add:** "This is searched near the given place: soft limits 15 cm, .6 degrees, 30 ms, and a very small pull to zero."
- **Section 5, new paragraph "Alarm":** "Two more questions are asked of every ruler photo, from laser and photo alone. (1) The outline check of the dry run, at the given place and before any fit. (2) A wide search: limits 60 cm, 2.4 degrees, 120 ms, the pull 16 times weaker, started at the given place and at the six best of 124 coarse places. A photo is in alarm if (1) says no or cannot be asked, or if (2) ends over 10 cm or over 1 degree from the given place; on trucks a time counts as the way driven in it. A scene is in alarm if all its photos are. τ is computed twice: with the near values, and with the larger of near and wide value for the photos of scenes in alarm. The larger τ counts, for the bands too. Scenes in alarm are named and printed."
- **"No run", add:** "over 5% of a set's ruler scenes are in alarm (over 2 of 50, over 6 of 125)". These are the limits the plan already has for missing scenes. Stricter choice for foot: none at all.
- **Dry run, add a yes/no line:** "the wide search ends within 10 cm and 1 degree". So a wrong cloud shows before the ruler step. Section 8 and ending E need the new reason for "no run".
- **Section 11:** "On foot τ_total shows a shifted or turned camera" becomes "(b) measures shifts up to about 10 cm. Larger ones raise the alarm; their size is then known only roughly. Neither sees a wrong scale."
- **Code:** `fit`, `parts` and `dry` in `x6_truth.py`; the double τ and the stop in `x6_tau.py`; tests with 10, 25 and 40 cm and a foreign cloud (today's test moves the cloud 2 to 8 cm). Then a review. Cost of the run: about 2 s more per photo, under half an hour for all ruler photos on one core (estimated).

## Limits
- **How often real photos raise a false alarm is not known.** It hangs on how many show few outlines. Too many false alarms stop the run; they never let a bad ruler pass.
- Not counted in the last table: τ_total where the farthest band is cut (shown as "some bands cut"), and the rule that half of the truth cells must be left.
- **Trucks, time:** 5 ms at 20 m/s is 10 cm. If the photo's true moment lies a few ms beside its stamp, all fast scenes are in alarm, though this hardly moves a whole photo's median. The dry-run line would show it first.
- 10 cm off in every scene also stops the run, though (b) is right there: stricter than needed. Scale and errors along the line of sight stay unseen. The ruler alarm says nothing about a misplaced cloud at a scored place; the same two questions could be asked there too (not tested).
- The three photos of a made-up scene came from different worlds of one kind, so their shifts partly cancel. A shift common to a scene does more harm than the last table shows. Real photos of one scene are more alike, so false alarms of whole scenes may be more frequent.
- My copy of the fit gave the same result as `x6_truth.py` on 6 photos, and the judge's 4 scenes came out as in D110 (14, 8, 2, 2 cm; wide 25, 23, 24, 25).
- Slips: some scripts took up to about 90 seconds on the busy Mac, and short evaluations ran beside two scene runs. Scripts, not in the repo: `/private/tmp/claude-501/s/926784174036/scratchpad/ruler_wide`.
