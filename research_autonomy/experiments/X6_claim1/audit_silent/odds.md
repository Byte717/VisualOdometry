# Audit of the odds (`x6_odds.py`) and the stop rules
**This text changes no rule, limit or mark. It is orientation for the owner.** "Tau" is the upper bound of the ruler error. All numbers come from exposed photos.

## Answer
1. **The arithmetic is right.** My own code, written apart from the project's, gives the same odds. Given the same 132 redrawn sets at two taus, the two agree in 261 of 264 verdicts; the other three are probably due to the random draws. The odds printed in PROTOCOL section 11 come from an older script; the present rules give nearly the same.
2. **Fault 1: FIORD is counted as a truck set. It is not one.** Its photos are 70 degree cuts from a tripod fisheye camera: three indoor scenes and a bridge on one campus. It supplies almost half of the trucks' chance. Counted on foot instead, "both pass" falls from .18 to .14 at tau .020, and "refuted somewhere" rises from .53 to .68. So "about half of the runs" should read "about two thirds".
3. **Fault 2: the script cannot take new counts.** 75 places, 55 map cells, 104 groups and 29 quarter-size groups are built in, and step 7 of the runbook hands over only tau. If the truth rules remove places, the owner hears the odds of the full sets.
4. **Only one set usable:** plan and code allow no run, so the chance of a pass is 0.
5. **A third of the places lost in each set:** "both pass" is .13 instead of .18 at tau .020 (.09 instead of .14 with FIORD on foot).
6. **The odds assume that a run is allowed.** With the .025 rule counted in, a pass has a chance of about .22 at a true ruler error of .015, but only .03 at .020.

## The odds, recomputed
Per set of rows: exposed sets as in the script / with FIORD on foot. 200 runs per exposed set, simulation error about .01.

| Tau (total and place) | .010 | .015 | .020 | .025 |
|---|---|---|---|---|
| Plan, section 11 | .28 | - | .20 | .10 |
| Both pass | .27 / .20 | .24 / .19 | .18 / .14 | .10 / .07 |
| At least one passes | .77 / .75 | .75 / .72 | .68 / .67 | .58 / .55 |
| Refuted somewhere | .53 / .68 | .53 / .68 | .53 / .68 | .53 / .68 |
| Both pass, a third lost | - | .19 / .14 | .13 / .09 | .07 / .05 |

`x6_odds.py` itself, 20 runs at tau .020: both pass .18, refuted somewhere .52. Its own functions with FIORD on foot (40 runs): FIORD holds in .85; mine give .82.

**Refuted** does not depend on tau, and hardly on the number of places. It is a count of sets: KITTI and RELLIS-3D are refuted in every run, because their two line averages have opposite signs; DDAD and FIORD never are.

## One set only (tau .020)
Section 5 stops the run if one set fails ("in either set"), section 3 stops it below a minimum, and `x6_score.py` stops unless both sets are there. A test on one set would need a new plan by the owner before registration. For orientation, what that set alone would do:

| | Holds | Refuted | Open | Holds, a third lost |
|---|---|---|---|---|
| Trucks, as in the script | .35 | .50 | .15 | .28 |
| Trucks, without FIORD | .25 | .67 | .08 | .19 |
| On foot, as in the script | .51 | .05 | .44 | .45 |
| On foot, with FIORD | .55 | .05 | .40 | .47 |

## A third lost: what the stop rules do
- **Scored places:** 69 groups and about 41 map cells (37 to 44) stay, above the minimum of 60 and 30. Nothing stops. The 5% rule counts missing files only (section 8, runbook step 6). The words "lost this way" in section 3 could also be read as any loss; then nothing would be registered. The owner or lead should fix the reading.
- **Ruler places:** if they lose a third too, trucks have 17 of 26 left. Under 20 means **no run**. On foot 21 of 31 stay; tau is then 1.35 instead of 1.27 times the measured value.
- **Which places are lost matters more than how many.** If the lost third were the places with the largest errors common to both lines: pass 0, refuted somewhere .88. If the smallest: .33 and .48. These are extremes; the truth rules see only the laser. The odds treat every loss as random.

## The .025 rule counted in
Made-up ruler errors, the same spread at every place, no common part, exposed sets as in the script. Only the second bound of section 5 is used, so the run is allowed a little too often here.

| True ruler error | Both sets allowed to run | Pass, stop rule included | Same, a third of scored places lost |
|---|---|---|---|
| .010 | 1.00 | .25 | - |
| .015 | .97 | .22 (FIORD on foot .18) | .14 |
| .020 | .22 | .03 (.02) | .02 |

## What the odds assume about errors
| Assumption | If it is wrong ("both pass" at tau .020, .18 as in the script) | Remark |
|---|---|---|
| **Size:** fresh errors are as large as exposed ones | three quarters as large .07 (tau .025: .005); half as large 0; 1.5 times .25 | Not tested. The driver once reckoned with half the error, because a 65 degree view is ordinary (X7) |
| **Set averages** go with their own place pattern; only 4 and 6 such pairs exist | averages of one set with the pattern of another: .09 | Not tested |
| **Each exposed set is exactly known,** also with 4, 7 or 10 places | its places drawn again first: .14, refuted somewhere .59 | Named in section 11, no number |
| **All exposed sets are equally likely** | 95% range over the choice of sets: 0 to .45 | The script lists each set, but its bracket behind "both pass" is simulation error only |
| **Trucks and walking are independent** | between 0 and .35 if they are tied | Not tested |
| **Places in one map cell are unrelated** | all places of a cell copy one place: trucks .33 instead of .35 | Small effect |
| **Groups of one recording day are unrelated** | all groups of a day alike: on foot .49 instead of .51 | Small effect |
| **Photos of a place** are random ones; the real ones are taken together | one photo per place: .23 | Small effect |

- On foot the chance comes from sets with large errors (HAMMER .97, ZEDD 1.00, iBims-1 .89). ETH3D and DIODE hold in 0 at tau .020 and in .03 at .010. If the walking data behave like these two: no pass. Section 11 says this for KITTI only.
- RELLIS-3D's 20 "places" are time blocks of 5 drives on one campus (`experiments/R2/PANEL.md`).

## Cheapest tests and repairs (for the lead)
1. Move FIORD in the list `KINDS`, or print the odds both ways. No photo is needed.
2. Let the script read places per cell, groups and quarter-size groups from the photo table, in step 7.
3. Print "both pass" also for errors three quarters as large, and the range over the choice of exposed sets.

## Checked and found right
Order of the models in the error file; order of the four taus in runbook and script; the c / c_place pairs of section 11 (one differs in the last digit: DDAD c_place .49, not .50); the four sets that hold and the two that refute without a ruler correction; draw of whole map cells; levelling; factors 1.30 and 1.27; "over 3 of 75, over 5 of 104, over 6 of 125, over 2 of 50".

## Not checked
"Lens errors half as large: .12" (the file holds no errors with the true camera); cut bands; missing scenes; part (a) at scored places; whether the exposed errors themselves are right. The variants used 12 to 150 runs per exposed set, so they are good to about .02 to .03. Two of my runs took about 35 seconds each on the busy Mac, over the 30 second limit.
FIORD's makers: https://arxiv.org/abs/2504.01732 (5 indoor and 5 outdoor scenes, camera on a tripod, Faro laser; read as a search summary). The four scenes used here: `experiments/R2/PANEL.md`.
