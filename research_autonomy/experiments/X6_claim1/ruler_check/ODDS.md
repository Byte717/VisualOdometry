# Odds of the main test, repaired (faults 6 and 7 of the audit)
2026-12-23. For the owner's orientation only. No mark, rule, seed or scoring function was changed. No photo, laser file, mask or table of the fresh sets was opened: the odds use the stored errors of the ten exposed sets. Program: `code/x6_odds.py`. All odds below are measured in simulation unless marked otherwise.

## Answer
- **Both sets pass, no place lost: .13 at a tau of .020** (old program: .18). Over tau .010 to .025 it goes from .20 to .07 (old: .27 to .10).
- **At least one set refuted: .68, about two thirds** (old: .53, about half). This does not depend on tau.
- **If a third of the places is lost:** both pass .08 at tau .020.
- **Tau** is the upper bound of the ruler error. It is not measured yet. All odds assume that the run is allowed.

## What was wrong and what was changed
1. **FIORD was counted as a truck set.** Its photos are 70 degree cuts from a fisheye camera at four spots of one campus: kitchen, building, hall, and a bridge outdoors (`experiments/R2/PANEL.md`). The camera stood on a tripod (quoted from the audit), not on a vehicle. It is out of the trucks.
   - **Why it now stands on foot:** the walking set is also made of cuts from fisheye photos, taken indoors and outdoors by people on foot. Camera and places decided this, not the odds.
   - **What speaks against it:** four spots on one campus are few, and they get the same weight as NYUv2 with its 157 places. So the program always prints both: FIORD on foot, and FIORD nowhere.
2. **The numbers of places were built in.** The program now takes them from the slots file of step 7 (`counts=`) or from the command line (`trucks=`, `foot=`). Without either it uses the old numbers and says "BUILT IN, from before the truth rules" in its first lines. If file and command line differ, it stops. If a set falls under the minimum of the plan, it says so.
3. **New, for comparison only:** the 75 truck places drawn as 28 whole recordings instead of 55 map cells. The plan draws map cells; 28 units would be under its minimum of 30.

## Old and new odds
"Old" = FIORD among the trucks. The old program could not take new counts: whatever was lost, it would have printed the "none" rows. Its values in the lower rows are the old sorting with the new counts.
"28 recordings" = FIORD on foot, trucks drawn as whole recordings (27 left at 10%, 24 at 33%).

| Places lost | Tau | Both pass: old | FIORD on foot | FIORD nowhere | 28 recordings | One or both pass: old | FIORD on foot | FIORD nowhere | 28 recordings |
|---|---|---|---|---|---|---|---|---|---|
| none | .010 | .27 | .20 | .18 | .20 | .77 | .75 | .71 | .75 |
| none | .015 | .24 | .18 | .16 | .18 | .74 | .72 | .68 | .72 |
| none | .020 | .18 | .13 | .12 | .13 | .68 | .66 | .63 | .66 |
| none | .025 | .10 | .07 | .07 | .07 | .58 | .54 | .55 | .54 |
| 10% | .010 | .26 | .20 | .18 | .20 | .77 | .74 | .70 | .74 |
| 10% | .015 | .22 | .17 | .15 | .17 | .73 | .71 | .67 | .71 |
| 10% | .020 | .16 | .12 | .11 | .12 | .67 | .64 | .62 | .64 |
| 10% | .025 | .09 | .06 | .06 | .06 | .56 | .52 | .53 | .52 |
| 33% | .010 | .22 | .17 | .15 | .17 | .72 | .70 | .66 | .70 |
| 33% | .015 | .18 | .14 | .13 | .14 | .68 | .66 | .62 | .65 |
| 33% | .020 | .12 | .08 | .08 | .08 | .60 | .56 | .55 | .56 |
| 33% | .025 | .06 | .04 | .04 | .04 | .49 | .44 | .46 | .45 |

**At least one set refuted, at every tau:**
| Places lost | Old | FIORD on foot | FIORD nowhere | 28 recordings |
|---|---|---|---|---|
| none | .53 | .68 | .68 | .68 |
| 10% | .53 | .68 | .68 | .68 |
| 33% | .52 | .67 | .68 | .67 |

**Simulation error (one standard error):**
| Places lost | Runs per exposed set | Both pass | One or both pass | Refuted |
|---|---|---|---|---|
| none | 1000 | .003 or less | .004 or less | .001 |
| 10% and 33% | 400 | .005 or less | .007 or less | .002 or less |

**Counts used:**
| Places lost | Truck places / map cells | Groups on foot / with quarter-size photos only |
|---|---|---|
| none | 75 / 55 | 104 / 29 |
| 10% | 68 / 51 | 94 / 26 |
| 33% | 50 / 41 | 69 / 19 |

## Where the numbers come from
Chance per exposed set at tau .020, no place lost:
| Trucks | Passes | Refuted | | On foot | Passes | Refuted |
|---|---|---|---|---|---|---|
| DDAD | .72 | 0 | | ZEDD | 1.00 | 0 |
| KITTI | 0 | 1.00 | | HAMMER | .98 | 0 |
| RELLIS-3D | 0 | 1.00 | | iBims-1 | .90 | 0 |
| (FIORD, old) | (.66) | (0) | | FIORD | .78 | 0 |
| | | | | NYUv2 | .23 | .00 |
| | | | | DIODE | .00 | .13 |
| | | | | ETH3D | .00 | .20 |

- **The whole truck chance now rests on one set, DDAD.** The simulation error does not show this. If other exposed sets of the same sort had been at hand, "both pass" at tau .020 could lie anywhere from 0 to .40 (sets drawn again, middle 95%; old sorting: 0 to .44).
- **Whole recordings change almost nothing here** (.01 at most). This does not show that recordings do not matter. The program draws every made-up place on its own, so places of one recording are no more alike than others. If real ones are alike, the effect is probably larger (my guess, not tested).
- **Spread of places over the cells:** the slots file gives only two numbers (for example 50 places, 41 cells), so the program spreads them as evenly as it can. Against cells thinned at random, a truck set's pass chance moved by .02 or less.

## Tests
| Test | Result |
|---|---|
| Old settings (`fiord=trucks`), 200 runs, all four taus | output equal to the old program, byte for byte |
| Same with four different taus (20 runs), and with the old counts typed in (20 runs) | equal, byte for byte |
| The long runs were made in 40 parts; the first 50 runs compared with one call of the program, with no loss and with 33% | same text, 180 of 180 lines |
| Wrong input (more cells than places, file against command line, unknown option) | the program stops |

The audit had .14 and .20 for "both pass" with FIORD on foot at .020 and .010, and .68 for "refuted somewhere". Same picture.

## What the odds do not know
- **Which places are lost.** Losses are by chance here. The audit (quoted) found 0 to .33 for "both pass" at tau .020 if the lost third were the places with the largest or the smallest shared errors.
- **Whether fresh photos behave like exposed ones.** Quoted from the audit, with the old sorting: errors three quarters as large give .07 instead of .18.
- **Errors of the ruler itself,** and the chance that the ruler step stops the run.
- **RELLIS-3D** stays among the trucks, but it is also one campus: 20 blocks of 5 drives.

## For the lead (not done here: plan and runbook were off limits)
1. **Runbook, step 7:** `python x6_odds.py counts=<slots.json> <the four taus>`. Without `counts=` the built-in numbers are used.
2. **If truck places are lost:** count the places per recording and add `recordings=`, for example `8,7,5,6x4,3x3,6x2,10x1` (6x4 = six recordings of 4). Otherwise the comparison is left out, and the program says so.
3. **Plan, section 11, still has the old odds.** Proposed: "Chance of a pass, both sets: about .13 at tau .02, .07 at .025, .20 at .01. At least one set is refuted in about two thirds of the runs. Exposed sets: 3 road-like, 7 on foot." The line "at least one of the two passes" becomes .66 at .02 and .54 at .025. The values there for tau .03 and for half as large lens errors were not computed again.
4. **Time:** 1000 runs at all four taus took about 18 minutes with two processes on the busy Mac (measured, old sorting included). `X6_JOBS=2` limits the processes.

Scripts and parts: `/private/tmp/claude-501/s/926784174036/scratchpad/odds_repair` (not in the repo). Three single runs of 95 to 122 seconds were over the limit of about a minute; the parts took 11 to 63 seconds.
