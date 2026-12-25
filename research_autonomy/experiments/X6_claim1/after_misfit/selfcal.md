# Can the fault be measured per scene, without a depth model? (2026-12-23, one adviser, alone)

**[M]** measured by me tonight on the four open scenes, **[Q]** quoted from a committed file, **[E]** estimated, **[G]** guessed. No other scene was opened, nothing downloaded, no depth model run, no file of the plan changed.
Shift = true lens place minus filed one, in mm right / down / ahead. Late = photo taken after its stamp. "Truth moves by .02" = median over the plan's cells of ln depth, mean over a scene's photos.

## 1. Answer
1. **Testing a scene: yes, for both sets, with the files already on disk.** Walking: the 3 photos and the cloud. Trucks: the 2 front photos and the side lasers. Seconds to a few minutes per scene. A part of the scenes ends as "cannot tell".
2. **Correcting a walking scene from its own three scored photos: I advise against it.** It leaves .015 of the .031 and is fitted on the test photos.
3. **Better: one shift per scanner, measured only on the 50 ruler scenes, which are never scored.** Inside the open scene a shift found on *other* photos leaves .005. That one shift holds for all scenes of a scanner is **not shown**; one scene cannot show it.
4. **Trucks: a correction gains almost nothing.** The full lateness moves the truth of the three open scenes by .005, .004 and .000. The test (late or not) is useful, the repair hardly.
5. **A test alone may end the main test.** If the walking fault sits in most scenes, or two in three truck scenes are late, the sets fall under their minimum (60 groups, 30 map cells).

## 2. Walking set
**What is there [Q].** 166 scored and 50 ruler scenes, each with 3 raw and 3 straightened left photos, the cloud, and the poses of all photos. More photos exist (median 330 left ones per scored scene; 2 scenes have under 54, 14 under 90) but would have to be downloaded: about 1.1 MB each, always from the start of the archive.

### 2a. Photos and poses alone, no laser [M]
Windows of photos in a row, 185 photos, matches of the judge (`walk_judge`). Error = length of the difference to the answer of the whole walk (25, -48, -16).

| photos in a row | MB per scene [E] | windows | error, middle | error, worst |
|---|---|---|---|---|
| 12 | 13 | 30 | 38 mm | 338 mm |
| 18 (a tenth) | 20 | 20 | 31 | 268 |
| 27 (first 30 MB) | 30 | 12 | 22 | 100 |
| 40 | 44 | 8 | 17 | 31 |
| 60 | 66 | 6 | 13 | 24 |
| halves of the walk | - | 2 | (27, -42, -16) and (21, -67, -22) | |

- **Three photos on disk: not usable this way.** The real dry-run trio has only 8 to 19 agreeing points per pair (against about 130 between near photos).
- **Why it fails:** the shift shows only when the scanner is turned between photos. Up and down shows only when it is tilted. The weakest direction was "down" (weight .93 of 1). A scanner held upright all the way hides it. The pose file alone tells this beforehand.
- **Is a failure noticed?** Not by the fit's own error, which is 5 to 15 times too small. Leaving out fifths of the window is honest on average, but one window of 27 photos claimed under 25 mm and was 100 mm off. From 40 photos on the worst was 31 mm (18 windows, overlapping).

### 2b. Three photos and the cloud, nothing to download [M]
One shift and one time common to the three photos lay the laser's outlines (the plan's own `edge_points`) on photo edges. Written once, not tuned. 33 trios from the walk, spaced like the scored ones (photo 1, 14, 27 of a run); clean world = the found fault taken out of all poses.

| world | error of the shift: middle / 90% / worst | called wrong | cannot tell | called fine |
|---|---|---|---|---|
| as filed (55 to 68 mm off) | 18 / 27 / 62 mm | .64 | .36 | .00 |
| as filed, photos blurred to quarter size | 18 / 42 / 62 | .67 | .33 | .00 |
| fault taken out | 14 / 34 / 108 | .06 | .39 | .55 |
| 36 mm left in (30 right, 20 down) | 19 / 35 / 84 | .48 | .48 | .03 |
| 20 mm left in (ahead) | 19 / 30 / 86 | .15 | .39 | .45 |

- Rule used: leave one photo out in turn; if the answers scatter by over 40 mm or outlines are missing: cannot tell. Else wrong if the shift is over 30 mm. **Both limits were chosen on this scene** and must be fixed anew on ruler scenes.
- The real dry-run trio gives (37, -50, -13) by itself, 13 mm from the reference. By single axis: 12 / 11 / 16 mm rms. One photo alone: middle error 29 mm, 90% 73 mm, so fits per photo, as in part (b), are too weak.
- **It is a coarse test.** "Fine" means under about 35 mm. In a scene as near as this one (middle depth 1.1 m) 20 mm can still move the truth by about .02.
- Three ways agree within 3 / 14 / 3 mm: photos alone (25, -46, -17), outlines (23, -51, -18), matches on the cloud (25, -60, -20).

### 2c. What a correction leaves in the truth [M]
33 trios as "scenes", against the answer of the whole walk.

| truth made with | mean | rms per scene | largest |
|---|---|---|---|
| the filed places | -.027 (too near) | .031 | .063 |
| shift from the scene's own three photos | -.003 | **.015** | .040 |
| shift from other photos of the walk (blocks of 27) | -.003 | **.005** | .014 |
| laser maker's step, nothing fitted | -.004 | .007 | .016 |

The filed truth is too near, so a perfect model would look .027 too far here, **both lines alike**. This is the kind of error that fakes a shared mistake. (Another 55 photos of the walk, read the other way round: .016 too near on average, .032 rms per photo.)

**One shift per scanner.** The lens tables hold 11 different lenses among the scored scenes, taken here as 11 scanners [G]; 8 also have ruler scenes (1 to 14 each), and only 4 scored scenes have none [Q]. The median of 5 trios scatters by 4 / 4 / 8 mm, of 10 by 2 / 2 / 6 [M, inside one scene; between scenes it may be worse]. Three scanners have only 1 to 3 ruler scenes; they need more photos per scene or a proof that all scanners share one shift.

## 3. Trucks [M]
**On disk [Q]:** one key frame per scene (4 cameras, 6 lasers). Method of `trucks_judge`: groups of upright laser edges against photo edges, one time per scene. Stamps falsified so that the lateness is known (-30 to +30 ms, 7 steps, 100 draws each).

| edge groups used | 2.1 m/s, turning (0044384a) | 16 m/s (30b0fa9f) | 9.1 m/s (23160c4b) | off by over 10 ms |
|---|---|---|---|---|
| all of both photos (321 / 176 / 165) | 0 ms | 1.5 | 2.9 | never (21 cases) |
| 80 | 7 | 3 | 5 | .01 to .06 |
| 40 | 18 | 13 | 12 | .09 to .23 |
| 20 | 28 | 24 | 23 | .22 to .39 |

(rms ms against the full answer; the full answer's own error is not in it. A turn of .1 degree fakes 5 to 14 ms.)

- **Test:** with all edges it said late / in time rightly in 21 of 21 cases. With 40 groups it finds a lateness of 20 to 30 ms in only .26 to .81 of the draws, with 20 groups in under .42; the rest is nearly all "cannot tell". False alarms: .04 or less.
- **Noticed by:** left and right camera must agree (they did within 8 ms in 21 of 21), and the second best time must be clearly worse.
- **A warning from photos not used to build it:** of the 6 back photos 3 confirm the front (within 9 ms), 2 say "cannot tell", and **1 is sure of -16 ms where the front says 0** (23160c4b, right). Unexplained.
- **Slow is less bad than it looks:** 7 ms at 2 m/s is 1.5 cm. 35 of the 125 ruler scenes stand still [Q]; there no time can be read and none is needed.

| truth moves by, per scene | 0044384a | 30b0fa9f | 23160c4b |
|---|---|---|---|
| whole lateness (31, 20.5, -1 ms) | -.005 | -.004 | .000 |
| left over: 5 ms / 10 ms | .004 / .006 | .002 / .004 | .001 / .003 |

At 2 to 5 m it is more (up to .026). Moving vehicles are not repaired by one time per scene.
**Not known:** whether the lateness is constant within a scene. That needs other key frames: 3.7 MB each for both sides, 4 more per scene = 15 MB, about 3 GB for 75 scored and 125 ruler scenes [E]. It would also let the time come from photos that are not scored.

## 4. Two uses, kept apart
| | test only (yes / no / cannot tell) | correction |
|---|---|---|
| changes the truth | no | yes |
| needs the owner | **yes**: a dropped scene is not in the plan's closed list of reasons, and over 5% lost means no registration | **yes**, the rule forbids fitted numbers today |
| fitted on test photos | no value enters, but the choice of scenes rests on them | from the scored photos: yes. From ruler scenes per scanner, or from other key frames: no |
| danger | sets shrink under the minimum; at .39 "cannot tell" even a faultless walking set keeps about 63 of 104 groups, minimum 60 [E, one scene per group] | a wrong shift moves all models together and looks like a shared mistake |

**What would make a correction fair:** (1) the owner allows it before any model runs, and the plan says why; (2) one frozen program for all scenes, no hand work; (3) ruler scenes first; go on only if scenes of one scanner agree as well as 2b predicts, else stop; (4) numbers for scored scenes come from unscored photos; (5) false shifts and stamps, unknown to the person who runs it, must be found again; (6) limits fixed before the scored scenes are touched: cannot tell, or still off after the correction = out, and counted; (7) what is left enters tau as a part of its own, .025 stays; (8) results with the makers' truth are printed beside.
**Check on scenes not used to build it:** the 50 and 125 ruler scenes (on disk); about 10 walking ruler scenes with 60 photos each (.7 GB), so that 2a, which uses no laser, can contradict 2b; an exposed set with trusted timing for false alarms.

## 5. What a sceptic would still say
- "The truth was changed after the check had failed, and the change lets the test go on." True. Only the order (rule, ruler scenes, then scored scenes) answers it.
- "Laser truth is no longer independent of the photo: it was laid on the edges the models also see." True; three numbers per scanner limit this, but do not remove it.
- "One walk, one scanner, no document." True today. Ruler scenes can answer the first two, only the makers the third.
- "Scenes without edges, dark or slow ones drop out." True; the claim gets narrower.
- A wrong size of the whole cloud stays invisible to all of this.

## 6. Recommendation
Ask the owner for one step only: **run both tests on the ruler scenes** (no download, no scored scene, no model) with written limits. It tells how many scenes are affected and whether a scanner has one shift. Decide on a correction after that, by a rule written before the numbers are seen. Do not correct scored scenes from their own photos, and do not correct trucks at all unless the ruler scenes show much larger effects.

## 7. Limits of this note
One walking scene, three truck scenes; trios share one walk; all limits were seen on these scenes. The reference of 2c is itself a fitted answer (its "down" is sure to about 10 mm). For about a minute in all, up to 16 instead of 8 of my processes ran on ilab3 (my slip, low priority).
Run time [E, from my logs]: outlines about 25 processor-seconds per walking scene here (cloud of 254 MB; the largest are at least 5 times bigger), 2a about 6 processor-minutes for 60 photos, trucks about 10 seconds per scene.
Programs and logs: ilab3 `claim1/fault/selfcal/` (w1 = 2a, w2/w3 = 2b, e1/e2b = 2c, t1/t2/t3 = trucks, e3 = truth on trucks); copies in `/private/tmp/claude-501/s/926784174036/scratchpad/selfcal/`.
