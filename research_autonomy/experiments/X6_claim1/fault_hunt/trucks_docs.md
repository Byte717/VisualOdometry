# Trucks: why the laser points lie beside things (from the makers' documents and the data)

## 1. Answer
**The misfit is in the data, not in `x6_truth.py`.** In the two failing scenes the photo was taken LATER than its time stamp says, measured against the stamps of the laser points. The truck drives on in that time, so every point is drawn where the thing was seen a moment BEFORE the photo.

| scene (speed, turning), 2 front photos each | photo later than its stamp | readers (left, right) |
|---|---|---|
| 0044384a (2.1 m/s, 6.4 deg/s) | about **+35 ms** (20 to 45) | wrong, wrong |
| 23160c4b (9.1 m/s, straight) | about **0 ms** (-5 to +10) | right, right |
| 30b0fa9f (16.0 m/s, -3.0 deg/s) | **+20 ms** (18 to 24) | wrong, wrong |

- **How sure.** That a time shift makes the misfit: as good as sure for 30b0fa9f. For 0044384a it is clear that the shift is not 0; its size is rough. WHY the photos are late, and in which other scenes: not known. The data cannot tell "photo late" from "all six lasers' stamps early by the same time"; for the drawing it is the same.
- **Two separate sources agree.** My edge and brightness fit says +36 to +40, -1 to +1, +20 ms (two searches). The readers' own numbers alone say +36.8, +5.7, +20.3 ms. Both with one free row time for the rolling shutter; its own size is weakly known (section 5).
- **Nothing to repair under the rule.** The program takes the photo's stamp as the moment of its middle row (line 42, `MIDROW_US = 0`). The paper supports that. No document gives another number, and one number for all scenes does not fit. A time fitted per photo would be a number tuned on the pictures.
- **It cannot be seen in the tables.** Photo stamp minus sample stamp is +2.02, +2.04, +1.86 ms in the three scenes: the same in good and bad ones.

## 2. The clearest evidence: the readers' own numbers
The two readers wrote down where 27 still, solid things stand in the photo and where their laser points stand. I took only the distance and time of those points from the laser and asked which time shift explains the numbers. None of my edge programs is used here. Leaves, cars and the moving van are left out; where both readers gave a number I took the mean.

| explanation | what is left (27 things, 6 photos) |
|---|---|
| nothing | 7.90 px |
| rolling shutter alone (even with an impossible 100 us a row) | 4.52 px |
| one time shift for all scenes | 1.78 px |
| **one time shift per scene: +39.6, +5.0, +24.0 ms** | **1.16 px** |
| the same and 28 us a row (68%: 15 to 36): +36.8, +5.7, +20.3 ms | 0.90 px |

In 30b0fa9f 13 things are off by -8 to +31 px, to the left AND to the right, near more than far. One number leaves 1.4 px of 10.6; one fixed sideways offset leaves 10.2. The nearest post (5.2 m, 31 px off) ends at 0.2 px with the row time. By these 27 things alone the row time is weak (95%: -59 to +59 us); my own items ask for it more clearly (section 4). In 0044384a nine of the ten things stand 38 to 69 m away, so only a near trunk (4.4 m) tells a late photo (0.9 px left) from a camera turned a little (1.9 px left). My own 500 items there do it better: no time shift, with the best turn, is worse by 44.

## 3. My two measures, and that they find a known shift
**Outlines:** the photo's sideways brightness step, summed WITH its sign along upright laser edges seen by 5 or more beams. **Brightness:** laser echo strength against the photo's grey, inside single surfaces only, no outlines. Every item is ranked against other places near by; moving vehicles are cut out by hand. 1,867 items on about 266 objects in the 6 front photos.

| known case | true | found |
|---|---|---|
| made-up streets of x6_truth.py, 16 m/s (4 runs, outlines) | +25, 0 ms | off by at most 0.3 ms |
| the same, 9 m/s / 2.1 m/s turning (4 runs each) | -12, +25 / +28, 0 ms | off by at most 1.0 / 5.2 ms |
| real photos of 23160c4b, stamp falsified | -25, +20 ms | off by 2.6, 0.1 ms |
| the same photos turned by +0.2 and -0.2 deg | 0.40 deg apart | 0.40 deg apart |
| made-up photos, 19 ms late, rows 27 us apart (16 and 9 m/s) | 27 us, 19 ms | 29 and 19 us, 18 and 20 ms |
| the same with all rows at once | 0 us, 19 ms | -4 and -10 us, 19 and 20 ms |
| laser of one scene on photos of another (6 pairs) | no match | no clear peak (1 to 12 above the next place, against 83 for the right pair) |

The brightness measure is weaker: on made-up streets, with 5 to 80 patches, it was off by 0 to 11 ms and once by 34. On the real photos it first said -40 ms for 30b0fa9f; its votes lay on the moving van and on far lane lines. With the van cut out and all beams used it says +20. My 68% ranges below are too narrow, most of all in the slow scene; the ranges in section 1 allow for that.

| time shift in ms (68%) | 0044384a | 23160c4b | 30b0fa9f |
|---|---|---|---|
| outlines | +27.8 (27.1 to 29.0) | -2.1 (-5.5 to +6.0) | +18.8 (17.6 to 20.9) |
| brightness | +42.2 (29.7 to 44.7) | -1.9 (-3.6 to +0.3) | +20.0 (19.2 to 20.7) |
| both | +28.2 | -2.0 | +19.9 |
| both, sideways turn left free in every scene | +22 | -4 | +20 |
| both, one fixed turn and shift per camera left free | +32 to +40 | +4 | +21 |
| the same, and a row time left free (two searches) | +35.5, +39.6 | -0.7, +1.3 | +19.5, +19.9 |
| two back cameras, both (fixed turn not fitted) | +29 | +1 (right one -11 to -16) | +13 |

## 4. Which explanation fits (6 front photos, the same items; higher is better)
| explanation | free numbers | ln-likelihood above "nothing" |
|---|---|---|
| no time shift; every fixed calibration error (turn and shift of each camera) | 12 | 216.5 |
| ONE time shift for all scenes, and the same calibration errors | 13 | 254.3 |
| a time shift PER SCENE, one fixed turn per camera | 9 | 340.8 |
| a time shift PER SCENE, and all fixed calibration errors | 15 | 367.1 to 369.9 (two searches) |
| the same, and one row time for all photos (32 and 43 us) | 16 | 399.9 and 390.0 (two searches) |

Items on one object are not independent, so the true gaps are smaller; the order is clear. **A test without any time in it:** if the camera may turn and shift freely in every scene, it finds by itself what a late photo predicts: in 30b0fa9f 0.30 and 0.37 m along the road (16 m/s x 19 and 23 ms), in 0044384a a sideways turn of 0.27 deg in both cameras (6.4 deg/s x 42 ms), in 23160c4b at most 0.06 m and 0.1 deg. A free shift per scene alone fits even a little better than the time shift (174 and 216 with 9 numbers, against 163 and 205 with 6; left and right camera), but a camera that sits 0.3 m elsewhere in one scene is not possible.

## 5. All causes I could think of
| cause | what it must do | measured | verdict |
|---|---|---|---|
| photo late, per scene | grows with speed, near over far, both ways from the driving direction | sections 2 to 4 | **fits** |
| stamp = start or end of exposure, any fixed delay | the same ms in all scenes | 23160c4b is at 0 | out |
| exposure time | long in weak light | sun +35, overcast 0, weak light +20 ms | out as main cause |
| rolling shutter | lower rows later, 0 in the middle | alone 4.5 px left; added to the time shift 28 to 43 us a row, but only the right camera asks for it (44 us; the left one 0) | documented, probably seen, second in size |
| fixed calibration, lens, crop, half pixel | the same px in all scenes | 23160c4b fits | out; a small one exists: 0.16 and 0.20 deg up or down (2 px), or 2 to 5 cm |
| mount or cab turned, per scene | near = far | turn per scene 94 and 134 (9 numbers) against time 163 and 205 (6), left and right camera | out as main cause |
| points already corrected for motion | azimuth off by up to 3.7 deg at 16 m/s | on the beam's straight line within 0.22 deg (6 files) | out |
| our motion correction absent or of wrong sign | near things at the outer rims, opposite in left and right camera | its size left free: best 1.0; none is worse by 126, wrong sign by 185 (the slow scene alone prefers 1.5, by 17) | out |
| laser clocks | the lasers disagree | side and roof lasers (two makers) agree within about 2 ms at 16 m/s, 7 ms at 9 m/s; the slow scene is a weak test (9 ms) | out |
| noise in the truck poses | jumps | 2 to 3 mm; smoothing moves points 0.04 to 0.23 px, shift unchanged | out |
| pose faults: heading 1 deg, map scale, pose clock 20 ms, other reference point; roll and pitch about world axes (claim of an outside repository, wuodmm-star/truckscenes-streetgs, not of the makers) | see right | at most 0.5 px (median), 1.8 px (95%) | out |
| neighbouring photo (33 or 100 ms) | whole steps | 30b0fa9f: worse by 74 and 208; 0044384a: 33 ms is NOT excluded (5) | out for 30b0fa9f |
| wide echoes on reflecting signs | both sides wider | 2 to 3 px at signs | adds, no sideways shift |

In 0044384a far things (over 25 m) ask for about 1.5 px more than near ones. I found no reason for it.

## 6. What the documents say, against the program's lines
One sentence is quoted word for word; everything else is in my words, for copyright reasons.

| makers' statement and place | line in x6_truth.py | agrees? |
|---|---|---|
| Cameras are triggered where "the lidar sweep and the rolling shutter of the cameras align in the center" ([paper](https://arxiv.org/abs/2407.07462) 3.2) | 42, 199 | supports 0. The beam crosses the photo's centre -1.8 ms (left) and +2.2 to +3.0 ms (right) from the stamp, so the stamp looks like the PLANNED moment (my reading). Two scenes do not keep the plan |
| One clock for all sensors, under 100 us apart; this does not mean the same moment (3.2) | 199, 249 | yes |
| Camera stamps lie about 2 ms after the sample stamp, hardly any spread over all samples (A.1, figure A2) | - | yes; so no table shows a late photo |
| Laser points in the sensor's own frame, a stamp for each, meant for correcting motion (3.4) | 101-111, 243-251 | yes, measured: raw |
| Lens and mounting tables relative to the truck; origin on the ground under the rear axle ([schema](https://github.com/TUMFTM/truckscenes-devkit/blob/main/docs/schema_truckscenes.md) line 24, paper 3.3) | 189, 249-251 | yes |
| Poses: UTM 32, turns w, x, y, z, 100 a second (schema 97-103, paper 3.4) | 202-203, 235-240 | yes. Schema says z is 0; the files have 391 to 610 m; harmless |
| Photos are already straightened (schema 25); recipe in [issue 19](https://github.com/TUMFTM/truckscenes-devkit/issues/19) | 154-162, 202-203 | yes: the recipe gives exactly the table's 640, 960, 520 |
| One fixed calibration; cameras, side and roof lasers and both antennas ride on the cab ([issue 17](https://github.com/TUMFTM/truckscenes-devkit/issues/17)) | 189 | yes; cab movement cancels between camera and side laser |
| The photo's rows are read from top to bottom; no read-out time is given (A.2) | one time per photo | not modelled; known, without a number |
| Time stamps were altered for privacy, the order in time is said to be kept (3.8) | 199 | a possible place for an error, no proof |
| The devkit moves a whole cloud with one pose (`map_pointcloud_to_image`, lines 252-345) | 250 | ours is finer; theirs is 0.7 to 1.5 px off (median) |
| Same kind of misfit reported; makers name stamp differences, motion, cab pitch, and say rolling shutter is hard to correct; for clip 3 of the drive whose clip 11 is our 0044384a they name pose noise ([issue 27](https://github.com/TUMFTM/truckscenes-devkit/issues/27)) | 243-251 | the program corrects the first two already: their 12.1 ms is the gap between the two FILE stamps, not the delay found here. Pose noise is too small (section 5) |

No document says what a photo's stamp stands for, or gives exposure or read-out times. Tags v1.0 to v1.2 say nothing on timing. The photo files hold no capture data.

## 7. Open
1. **Why late?** My guess only: the back cameras' stamps lie 33.3 ms (32.9 to 33.4) before and after the front ones', as if picked from a 30 Hz stream, and both delays are about one such step or less; the cameras may have run free of the trigger in some recordings.
2. **How many scenes?** Unknown; three scenes prove nothing about the rest. Only a truck that (nearly) stands is safe. By geometry, a photo 35 ms late moves a thing 5 m away by 1 px from 0.25 m/s on at the photo's rim (0.7 m/s in a typical column), and everything by 1 px from a turn of 2 deg/s on.
3. Is the delay the same all through a scene? Needs more photos of the dry-run scenes; they are not on the machine.
4. Only the makers can say what the stamp stands for. Asking them is a message to outside, so the owner decides.

**Not opened:** photo figures of the paper and pictures in the issues (they show other scenes), and the other person's file in this folder. **Scripts and logs:** ilab3, `/freespace/local/$USER/claim1/fault/trucks_docs/` (q1, q2 = section 2; k1, k2, k3, n1, r1 = 3; p2, j1 = 4; a3, e1, m1, m2, n1, s1 = 5; a2, g0 = 6). Nothing else was changed.
