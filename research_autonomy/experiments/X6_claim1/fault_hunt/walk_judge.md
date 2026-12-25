# Walk scene (Wanderland): judging the two looks at the misfit, 2026-12-23

**[M]** = measured by me with my own programs, **[S]** = stated by a maker, **[G]** = my guess.
Camera axes: right, down, ahead. "Shift" = true lens place minus filed lens place, in mm.

## 1. Answer

1. **No wrong assumption in `x6_truth.py` causes the misfit. The fault is in the makers' data.** The filed lens places are about 55 to 68 mm off, by a shift fixed to the scanner. I tried to disprove this in several ways (section 4) and could not.
2. **New, and neither look had it: the fault shows without the laser.** [M] The photos and the filed poses alone, with no cloud, ask for (25, -46, -17) mm. So the pose file contradicts the makers' own photos. It is not our reading of the cloud.
3. **The makers painted their cloud with the filed, wrong places.** [M] Look 2 saw this weakly; over 27 photos it is clear. The paint matches the photos at exactly the place our program uses, and not at the true one. Our program reads lens, pose and axes as they do.
4. **Why it is wrong: likely, not proven.** The step between motion sensor (IMU) and laser (51 mm, laser maker's manual) seems to be left out. It explains most of the shift, but 8 to 19 mm stay, and no document says it was left out.
5. **No repair under the rule.** The step rests on a manual, but its use here needs a guess and a table of another scanner model from a third party. The measured shift is a fitted number.
6. One separate assumption is wrong and harmless to the truth: the sign of `lean` (W6, line 179).

## 2. The deciding numbers, recomputed [M]

My own matches (ORB corners, robust, chosen without pose or cloud): 85,779 in 654 pairs of 185 left photos. Errors come from leaving out one tenth of the walk at a time.

| Source | right | down | ahead | time ms | read-out ms |
|---|---|---|---|---|---|
| Photos and poses, **no cloud** | 25.0 +- 2.8 | -45.8 +- 11.4 | -17.1 +- 2.7 | 11.2 +- 0.8 | 28 +- 5 |
| Photos laid on the cloud (35,341 of them) | 25.3 +- 2.1 | -60.0 +- 5.9 | -19.6 +- 1.0 | 10.1 +- 0.7 | 30 +- 3 |
| Photo 1 alone, at rest (look 2's pairs, my solver) | 21.1 | -49.7 | -17.2 | - | - |
| Look 1 | 24.8 | -52.6 | -17.0 | 11.0 | 29 |
| Look 2 | 27 | -53 | -18 | about 20 | - |
| Manual's step, nothing fitted to this scene | 14.2 | -45.2 | -19.2 | - | - |

- Median misfit without the cloud: 2.01 px as filed, 1.58 with time, read-out and turn, 1.09 with the shift added (focal length 400).
- With the cloud: 3.55, 2.68 and 2.02 px. A shift fixed in the room gives 2.65, so it is out.
- A known error of (30, -40, 25) mm put into all poses is found again as (30.0, -39.8, 25.0).
- Look 2's hash and rows are as stated; its table comes out the same (38.8 px as filed, 32.6 / 29.3 / 55.8 per photo).
- The shift found **without the cloud** foretells look 2's hand-read pairs: 38.8 px falls to 7.4 px, photo 1 from 32.6 to 5.8 px (focal length 900).
- All 440 poses equal `transforms.json` after a pure swap of axes. My call of the lens gives the makers' three straightened photos bit for bit.

## 3. Quotes, opened again

- Livox Mid-360 manual (fetched anew, same file), page 17: IMU chip at x 11.0, y 23.29, z -44.12 mm in the frame of the points. **Right.**
- Download page line 142: the cloud is "aligned with the scene camera poses". **Right**, and not true for this scene [M]. Line 288 (stamps) and card line 174 (Y-up): right.
- Makers' scripts: poses and cloud only change axes, no word on IMU, laser place or time. **Right.**
- Sister scanner's table (MetaCam EDU, third party, c0f7794): same as look 1 used. It belongs to another model than the MetaCam Air of this data set.
- Commits cf0c12fc and b2da831f: known faults announced, not named. **Right.**

## 4. Attacks on the cause

| If this were the cause | Then we should see | Seen [M] |
|---|---|---|
| We misread cloud, axes or pose | The makers' paint beside our points | Out: likeness 0.18 at the filed place, 0.01 at the true one; best at the filed place in 21 of 27 slow photos (tried in steps of 16 mm) |
| The cloud lies wrong in the room | No fault without the cloud | Out: same shift without it |
| Late pose only | Photo 1, at rest, fits | Out: 32.6 px there |
| Turn of the camera | Photo 1 fits after a turn | Out: 23.1 px with the best turn, 4.8 px with a shift |
| Step used with the wrong sign, or twice | Fits better | Out: 70 px and 27 px |
| Step left out | Same shift in scanner axes for both cameras | Left: yes. Right: agrees, but only within 15 to 27 mm (32 photos), so it proves nothing alone |
| Lens table of this scanner wrong by 60 mm | Filed place unlike the sister scanner's | Unlikely: filed place is 15 mm from the sister's place seen from the **laser**; the corrected one is 7 mm (from the cloud: 8 mm) from her place seen from the **IMU** |

- **Near and far:** the shift moves points by about 30/Z px right and 55 to 70/Z px up (Z in m): 50 and 100 px at 0.6 m, 3 and 6 px at 10 m. That is what both readers saw.
- **Against look 1:** its 11 mm rest is real. The rest to the right (7 to 11 mm) is seen by all three of my measures. So the left-out step is at best most of the cause.
- **Against look 2:** its 0.02 s rests on two photos. The whole walk says 10 to 11 ms plus a read-out of about 29 ms. Its "three times too long" is explained: the two steps happen to point almost opposite ways.

## 5. What stays off with the manual's step only (a trial, NOT a repair)

Drawn with the unchanged `draw()`; left = as filed, middle = manual's step, right = shift found without the cloud, plus 11 ms.
My redrawing of photo 1 as filed equals the dry-run drawing in every pixel.

Read by eye, good to about 5 to 10 px:

| Place (pixels of the cut) | as filed | manual's step | found shift |
|---|---|---|---|
| Photo 1, right edge of the near leg | 45 right | 20 right | 0 |
| Photo 1, second steel column | 55 right | 25 right | 10 right |
| Photo 2, near pipe low on the left | 60 up | 15 up | 15 up |
| Photo 3, meter ring, lower left | 110 up | under 15 | under 15 |
| Photo 3, meter ring, right side | 25 left | under 10 | 30 left |
| Photo 3, lower end of the flanges | 140 up | 50 up | 50 up |

Look 2's rows inside the cut, rms per photo: 46 / 21 / 101 px as filed, 12 / 9 / 33 px with the step, 9 / 6 / 15 px with the found shift and time.
Photo 3 is not fully explained by anything I tried. Its own pose error is a possible reason [G].

## 6. Decision

- **Wrong assumption behind the misfit: no.** W4 and W5 (pose and cloud share one frame) are what the makers state. The statement is false for this scene.
- **Separate wrong assumption: yes, W6, line 179.** `-R[1, 1]` must be `R[1, 1]`. Geometry: the scanner is lifted from y = +0.08 to about -1 m, so y points down. Photos then lean by 0.7, 49.6 and 35.6 degrees; the program says 179.3, 130.4 and 144.4. As written, 0 of 220 left photos could pass "upright"; with the right sign 64% do. It changes no truth.
- **From scene to scene:** not measured. [G] Same scanner and program (3.8.7 here): same shift in mm, so more pixels where things are near. Another scanner or version may differ. The time part changes with the motion in every photo.

## 7. What else rests on W4 and W5

- The straightened and the wide photos: same poses, same fault.
- Part (b) of the ruler's error for Wanderland: it fits a shift per photo, so it would take up part of this fault as if it were random. The fault has one direction.
- The dry run's check "outlines lie on photo edges": it says yes for photo 2 although that photo is off, and no for photos 1 and 3 both as filed and after correction. It cannot tell.
- Truck roof lasers: they do not use these files.
- The made-up tests could not see it: they write pose, cloud and photo from one lens place, and their `transforms.json` pose is never compared. Their world has y up in the file, so the sign of `lean` passes too.
- **Tests that would have caught it:** (a) on real files, a pose check per scene from photos and poses alone (section 2, first row), without laser or depth model; (b) for `lean`, one made-up scene with y down, or the question whether the floor lies below the lens.

## 8. Open

1. Only the makers can say whether the step was left out. A question to them would settle it.
2. One scene, one walk, one scanner. Up and down is the least certain direction: -46 to -60 mm.
3. The rest of 7 to 11 mm to the right, and photo 3.

Programs, logs and drawings: `/private/tmp/claude-501/s/926784174036/scratchpad/walk_judge/` (j0 to j9, `draw/`), on ilab3 `claim1/fault/walk_judge/`. No other scene was opened, no depth model was run, nothing of the plan was changed.
