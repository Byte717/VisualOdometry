# Repair trial, part "foot": one lens shift per scanner from photos and poses alone
2026-12-24, one adviser, alone; nobody has checked this. Opened: the one walk marked as seen, made-up data, committed lists. No depth model.
**[M]** measured by me, **[Q]** quoted, **[E]** estimated, **[G]** guessed. Shifts in mm: right / down / ahead. ln = change of a scene's truth (mean of 3 photos).

## 1. Answer
1. **The measurement works, better than expected.** With a pose error per photo inside the fit, the open walk gives (23, -54, -15). Its halves differ by 6 mm, not 26. After 120 photos about .003 ln is left [M].
2. **There is an honest mark for "right" and "ahead", none for "down".** The laser check covers part of that gap.
3. **Even a perfect repair would probably not allow a run.** Condition 3 of `review_fairness.md` puts the size of the repair into tau. In the open walk that is .025 to .031 rms [M, Q]; times 1.27 it is .031 to .039, over the limit of .025. If other scenes look like this one, at most 40 to 60% of the groups may have the fault [E].
4. **The only scanner on which the fault was seen (lens set 1191.72) gets no repair:** it has one ruler scene, and condition 2 asks for two capture groups.

**Chance that my marks M1 to M3 all pass: 20% (5 to 40%) [G].** With point 3 and the two readers: about 2% (under 1 to 6%) [G].

## 2. Made-up walks against the open walk [M]
Turning, tilt, speed and matches per pair follow the open walk. Added: pixel errors, false pairs, jumping and drifting pose errors, late stamps, read-out. Middle error of windows against the own whole walk, mm:

| Way of fitting | photos in a row | open walk | made-up, small pose errors | made-up, double |
|---|---|---|---|---|
| earlier (`selfcal`) | 60 / 40 / 27 / 18 | 14 / 17 / 21 / 31 | 9 / 14 / 22 / 20 | 20 / 26 / 35 / 44 |
| | halves apart | 29 | 12 | 34 |
| new | 60 / 40 / 27 / 18 | 8 / 10 / 10 / 14 | 5 / 10 / 10 / 12 | 8 / 15 / 22 / 22 |
| | halves apart | 6 | 6 | 15 |

The open walk lies between the two worlds. **All limits use the worse one.**
- 39 settings of the new fit agree within 5 mm. It agrees with the cloud (25, -60, -20) and the hand-read pairs (7.8 px; 38.8 as filed).
- **Photo size hardly matters:** the open photos blurred to quarter size give (25, -54, -15).

## 3. Which photos
Error of the shift (rms) and what it leaves in the truth of the open walk, whose photos are near (.9 m) [M]:

| Left photos per scene, from the start | GB, 50 scenes [E] | right / down / ahead | left in ln | worst case: only floor, 1.2 m below |
|---|---|---|---|---|
| 27 | 1.3 | 4 / 23 / 5 | .007 | .019 |
| 60 | 2.9 | 3 / 17 / 3 | .004 | .014 |
| **120** | **5.5** | **2 / 10 / 2** | **.003** | **.008** |
| all | 17.5 | 1 / 8 / 1 | .002 | .006 |

- 10 mm "ahead" costs .010, "right" .005, "down" .002. So the weakest direction does the least harm, except on floors.
- **Choice: the first 120.** An archive can only be read from its start; blocks spread over the walk help little and need nearly all of it.
- Not repaired: the late photo (about .005 rms) [Q].

## 4. Procedure to freeze (`foot_proto.py`)
1. Fetch the first 120 left photos of the straightened archive of the 50 ruler scenes (4 scenes have only 66 to 93).
2. **Rule on the pose file alone:** `turning()`, weakest direction, must be at least **.20** over these photos. Else the scene gives no answer and is counted. In made-up walks this number ranks the errors well (.87 to .92); "down" is off by 10 mm above the limit, 20 below. Open walk: .31.
3. `measure()`: matches with the next 12 photos, 40 per pair, one fit.
4. Shift of a scanner = weighted mean of its capture groups. Under two answering groups: no repair, counted.
5. Shift under 10 / 20 / 10 mm: the filed place stands [G].
6. Marks of section 5. One miss ends everything.

## 5. Marks
| Mark | Limit | Passes if the repair is right | Passes if not |
|---|---|---|---|
| **M0** hidden shifts put into the poses by somebody else | back within 3 mm | about 1.0; 8 of 8 within 1 mm [M] | **1.0: tests the program, not the truth** |
| **M1** each capture group against the scanner's other groups, 7 scanners together | 15 / 40 / 15 mm | .96 if the real shift varies by 3 mm; **.42 at 5 mm; 0 at 8 mm** [M] | one group 30 mm off: right or ahead caught always, **down .07 to .25**, along the known fault .16 to .42 [M] |
| **M2** laser outlines lie better at the repaired place than at the filed one | in 2/3 of 20 photos per scene | 1.00 [M] | filed place right: .00 (rooms); repair 30 mm off: .91 to 1.00 |
| **M3** laser score at the repaired place against six places 30 mm beside it | at least .94 of the best | .98 [M] | 30 mm off: .11 (right, ahead), .27 (up, down); rooms .00 to .55 |

- **The 10 mm of `ways.md` would stop right repairs.** Even with all photos, a mark that right repairs pass misses many 30 mm differences in "down".
- **M2 and M3 need no fit.** The shift comes from the scanner's *other* groups. Needed: both in 9 of 10 scenes, and no scanner with over half of its scenes failing. A right repair passes in .995 if a scene passes in .98, but only in .44 if it is .90 [M].
- Open walk: single photos prefer the repaired place in .93. 40 made-up rooms: always. With the plan's three photos alone M3 does not work.
- **M3's .94 was chosen on the open walk.** Where things are farther away it catches less.

**Which way the choices push.** Harder: turning rule, laser marks. Easier: 40 mm for "down", 120 photos instead of all, and the worse made-up world, because it widens M1.

## 6. Scored groups with a repair [M]
| | groups of 104 | scenes of 166 |
|---|---|---|
| two or more ruler groups (7 of 11 lens sets, 49 ruler scenes) | **97** | 157 |
| no repair: one ruler group (1191.72) | 3 | 5 |
| no repair: no ruler scene | 4 | 4 |

If scanner 1190.8 loses one of its two groups to the turning rule, 12 more groups lose the repair in whole or part. "One lens set = one scanner" is a guess. **If the 7 groups had to leave for a wrong truth, that alone is over the plan's limit of 5.**

## 7. Weak points
1. **Whether a scanner has one shift is unknown.** All real numbers come from one walk. This decides M1.
2. **The lead must say which tau goes with the makers' truth:** with the fault it is about .033 [Q], also over .025.
3. **Two readers, 24 photos:** all "right" in .09 of cases if each answer is right in 95%, .62 at 99% [M]. One place in photo 3 stays about 50 px off after every repair [Q].
4. The fit was improved on the walk on which it is judged. I built the made-up walks too, and the rooms are tidier than real ones.
5. A wrong size of the whole scan stays invisible.

**Not checked:** right cameras; versions of the makers' program; whether left photos come first in every archive.
**My slip:** for about a minute up to 16 of my processes ran on ilab3 instead of 8.

Programs, logs: ilab3 `claim1/repair/foot/`, `/private/tmp/claude-501/s/926784174036/scratchpad/repair_foot/`.
