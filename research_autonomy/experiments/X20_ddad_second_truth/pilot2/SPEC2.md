# X20, last pilot: rules
2026-12-25. Approved by the team lead as the final try. The first pilot (`../SPEC.md`, `../RESULT.md`) gave no verdict, because its test with a shifted laser (gate 5) could not be judged. Everything that is not named here stays as in `../SPEC.md`. Label for everything: **registration only**.

## 1. What changes, and why
In the first pilot the shift test failed on pixels where the laser jumps between rows, and reached about .9 where the laser shows a steady slope. A test on some pixels cannot vouch for a measurement on all pixels. So now **the same pixels carry both, the value and the shift test**, and the share of pixels they stand for is part of the result.

The pixel rule was set on the 8 scenes of the first pilot (`practice.py`: only slope and coverage were printed, no scene values). Those scenes are practice from now on. On them the two upper fifths of the photo reach a slope of only .3 even on steady pixels. So the upper two fifths are left out of the value as well.

## 2. Scenes and photos (`choose2.py`)
- Order: rising hash of "X20 scene " + name, as before. A scene is taken if its drive group (`../scene_drives.json`) was not in the first pilot and is not taken yet, and at least 5 of our photos in it have a neighbour. The first 8. Scenes passed over are listed with the reason.
- Photos: at most **16** per scene (before: 20), by rising hash of "X20 photo " + id. Neighbours as before.

## 3. Measuring one photo (`run2.py`; `motion.py` unchanged)
1. **Fifths:** measured pixels sorted by row, cut into 5 equal parts. Only the three lower ones are used.
2. **Candidates:** 800 random pixels from each of them (random start: hash of "X20 points 2 " + id).
3. **Steady pixel:** *up* = ln laser 5.5 rows higher minus ln laser here; *down* = ln laser here minus ln laser 5.5 rows lower (laser between rows read as in `../SPEC.md`, gate 5). Steady means: same sign; the smaller size is at least .7 of the larger; the smaller is at least .005; the larger is at most .2. This looks at the laser only, never at the motion depth. The first 200 steady candidates of each fifth are measured.
4. **Motion depth** as before, at the pixel and 5.5 rows further (up or down by scene, same hash as before).
5. **A pixel scores** if the motion depth is accepted at both places. The same scoring pixels give:
   - *value of a half*: weighted median of ln laser minus ln motion depth, weight 1 / (scoring pixels in its fifth);
   - *slope of a half*: weighted median of (change of motion depth / change of laser), weight |change of laser| / (scoring pixels in its fifth).
   Fifths with fewer than 10 scoring pixels are left out. After that a half needs 2 fifths and 50 pixels.
6. **Value of a photo:** mean of its halves; one is enough. **Value of a scene:** median of its usable photos, at least 3.
7. **Coverage:** *steady share* of a photo = sum of the steady shares among the candidates of the three fifths, divided by 5, so a share of all laser pixels of the photo. *Scored share* = steady share x (scoring pixels of a half, mean of the halves with a value) / measured pixels; 0 for a photo that is not usable. Per scene the median over all its photos.

## 4. Gates (`count2.py`)
| | Gate | Needed |
|---|---|---|
| 1 | Right photo, as before | 95% of photos |
| 2 | Turn and direction against the pose file, median of all pairs | at most .2 and 2 degrees |
| 3 | Usable photos | 60%, and at least 7 of the 8 scenes with 3 (before: 8; now fewer pixels qualify) |
| 4 | Halves: per scene the median of (before - after) over photos with both, at least 3; median of the absolute values | at most .012, at least 6 scenes |
| 5a | Shift by 5.5 rows: per scene the median of its halves' slopes; median of the scenes | .8 to 1.2, at least 6 scenes |
| 5b | The same in each of the three fifths alone: per scene the slope from all its scoring pixels in that fifth, at least 30; median of the scenes | .7 to 1.3 in all three, at least 6 scenes each |

For 5b the weight is |change of laser| alone; a pixel that scores in both halves counts twice; all halves of usable photos are used. For gates 4, 5a and 5b only scenes with 3 usable photos count. A photo with an unreadable file is a failed photo. Therefore every file is opened once **before** the run; a file that cannot be read is fetched again.

**If any gate fails, for any reason, X20 ends.** There is no "cannot be judged" any more and no third try.

## 5. What may be said
- A gate fails: "X20 ends: <gate>. No verdict on DDAD's laser."
- All pass: "the method works on the steady pixels; pilot, no verdict", with scene values, scatter and its one-sided 95% ends, and coverage. If the scatter is at most .015, the question of a full run may be put to the team lead; if it is larger, X20 ends too. A full run needs new rules (23 drive groups, not 50 scenes, are the units).

## 6. What it cannot show
- Nothing about the pixels left out: the upper two fifths, fronts seen straight on, and everything rough. The value stands mostly for the road and other sloping surfaces.
- On these pixels a tilt between laser and photo changes the depth more than on the rest. So for that kind of error the scatter here is rather too large than too small for the whole photo. For other errors nothing is known.
- **A scatter of .015 is roughly a laser moved by 4 rows** (reader's simulation: 2 rows give .008 on these pixels, .004 on all pixels of the same fifths). Errors of 1 to 2 rows stay hidden under the limit.
- A scene value is a median over cameras. Tilts of opposite sign in two cameras can cancel.
- An error of the laser's distance (1%) goes through unchanged and no gate sees it. The value would show it, but not whose error it is.
- The limits of `../SPEC.md`, section 7, stay.

## 7. Tests before the freeze
- **Practice, 17 photos of the first pilot:** slopes .93, .97 and .94 in the three fifths; 13 of 17 photos usable; steady share .19 (median).
- **Made-up street, laser noise 1 cm:** right laser file: values within .0031 of 0, one half with cars .0055, slopes .85 to 1.01. The same file moved by 5 rows: values about .02, as expected; one half with cars shows only a part. Photos with widely spaced laser rows or a covered road have no steady pixels and are not usable.
- **Reader:** one reported number was wrong (scored share), now corrected; wordings added; no gate, value or word was affected. All 33 halves of the practice photos and 22 slopes by fifth, recalculated by the reader's own program, agree. Choosing steady pixels does not push the value (at most .0002). 5a alone would miss a motion depth that ignores small changes; 5b finds it.

## 8. Order of work
Practice on 17 photos of the first pilot and a made-up street (`made2.py`: right laser file, and the same file moved by 5 rows) - one reader - freeze and commit - choose and fetch - run once - recount by an agent that sees only the rules and raw data - result. Limits: 2 GB, 3 processor hours for run and recount, at most 7 processes on ilab3, one thread each, no GPU, no depth model.
**Recount** agrees if every gate gets the same word and the scene values differ by at most .01 in at least 7 of 8 scenes.
