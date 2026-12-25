# MAN TruckScenes: why the laser points miss, from pictures and geometry only

## Answer
- **The photos do not show the moment their time stamp names, and the gap differs from scene to scene.** Measured on hand pairs: scene 0044384a **+45 ms**, 30b0fa9f **+23 ms**, 23160c4b **+1 ms** (photo later than its stamp). Left and right camera agree to about 4 ms in each scene.
- One gap per scene brings the misfit from 5.16 to 1.64 px (left-out things 1.71 px). One common gap for all does not (2.79 px, and it spoils the scene that is right now: 1.1 to 3.7 px).
- **I found no fault in our program.** Placing, motion correction and lens hold. What fails is the assumption "photo stamp = moment of the photo" (T5 and `MIDROW_US = 0`). No single number repairs it, so by the task's rule it points to the data.
- **Status: likely, not proven.** Three scenes only. The pairs cannot tell a wrong photo clock from a common error of all laser clocks, and in 0044384a hardly tell a time from a small turn.
- A second, small misfit is common to all six photos: the laser lies about 5 cm too low (2-3 px on near ground). Its source is open.

## The pairs
- 167 rows in `trucks_eyes_pairs.csv`, sha256 `c909d14a054df3c6b7209800cf87a1d518d7dec8e33d60f3731ca370dde06b95`, noted 21:32:01, before the first fit. 155 used, 12 set aside (`use` = 0, reason in `remark`).
- Error = guessed error of a pair (1-5 px). `dir_u, dir_v` = the one direction an edge gives. `group` = parts of one thing; they are left out together.

| photo | rows used | things | height rows | depth (m) | misfit now, rms px |
|---|---|---|---|---|---|
| 0044384a left / right | 21 / 17 | 11 / 9 | 7 / 3 | 8-62 / 4-66 | 3.6 / 5.2 |
| 30b0fa9f left / right | 31 / 42 | 19 / 23 | 9 / 12 | 8-59 / 5-118 | 5.6 / 7.5 |
| 23160c4b left / right | 24 / 20 | 18 / 15 | 6 / 8 | 4-50 / 8-39 | 1.0 / 1.2 |

Scene 0044384a has fewer than 12 separate things per photo (11 and 9), though 21 and 17 rows. 37 used rows lie outside the 65-degree cut, in the same raw photo.

## Each explanation alone, per photo
Misfit in px rms, in brackets for things left out of the fit. A = 0044384a, B = 30b0fa9f, C = 23160c4b; L, R = camera.

| explanation | free | A.L | A.R | B.L | B.R | C.L | C.R |
|---|---|---|---|---|---|---|---|
| nothing | 0 | 3.6 | 5.2 | 5.6 | 7.5 | 1.0 | 1.2 |
| no motion correction | 0 | 4.5 | 5.1 | 4.0 | 5.2 | 1.7 | 2.3 |
| half | 0 | 4.0 | 5.1 | 4.8 | 6.2 | 1.1 | 1.5 |
| double | 0 | 2.8 | 5.4 | 7.3 | 10.3 | 2.2 | 2.4 |
| motion factor free | 1 | 2.3 (2.5) | 5.7 (9.2) | 2.7 (2.8) | 4.4 (4.9) | 1.0 (1.0) | 1.2 (1.2) |
| **other photo moment** | **1** | **1.1 (1.1)** | **1.4 (1.4)** | **1.9 (2.3)** | **2.2 (2.5)** | **1.0 (1.0)** | **1.2 (1.2)** |
| focal length | 1 | 2.0 (2.1) | 4.8 (4.9) | 4.1 (4.7) | 4.7 (5.0) | 0.9 (1.0) | 1.2 (1.2) |
| picture centre | 2 | 1.3 (1.4) | 3.0 (3.2) | 5.4 (5.7) | 7.0 (7.4) | 0.7 (0.8) | 0.8 (1.0) |
| lens curve | 1 | 2.5 (2.6) | 4.7 (4.7) | 4.0 (5.5) | 4.8 (5.1) | 0.9 (1.0) | 1.2 (1.2) |
| scale of the cloud | 1 | 3.5 (4.1) | 5.6 (5.9) | 5.7 (6.3) | 7.2 (8.1) | 1.2 (1.4) | 1.2 (1.6) |
| shift | 3 | 2.4 (3.3) | 2.8 (16.9) | 1.4 (1.7) | 1.7 (2.2) | 0.4 (0.4) | 0.6 (0.7) |
| turn | 3 | 0.9 (2.8) | 3.3 (5.8) | 5.2 (5.8) | 6.9 (7.6) | 0.7 (0.9) | 0.8 (1.3) |
| shift and turn | 6 | 0.7 (1.3) | 1.1 (6.5) | 1.1 (1.6) | 1.5 (2.6) | 0.4 (0.6) | 0.4 (0.7) |

- Fits weigh pairs by their error, so the plain rms can rise a little. Scale is close to unmeasurable: laser and camera sit 13 cm apart.
- Swapped or mirrored parts (other camera's pose, other laser's pose, inverted turn, mirrored photo): typical miss 150-2800 px instead of 1-3. Ruled out.
- The motion factor would have to be 4.6, 2.5, -1.5, -0.9, 1.0, 1.0 in the six photos: no common sense in it.
- Moment per photo (ms): A.L 47.5 +- 3.0, A.R 43.4 +- 2.5, B.L 23.4 +- 1.7, B.R 22.3 +- 1.0, C.L 0.6 +- 2.6, C.R 0.6 +- 3.1.

## Does one set of values hold for all?

| one common set for six photos | free | rms px | left out |
|---|---|---|---|
| nothing | 0 | 5.16 | 5.16 |
| turn, camera frame / truck frame | 3 | 4.70 / 4.71 | 4.79 / 4.79 |
| shift, camera frame / truck frame | 3 | 3.87 / 3.81 | 4.23 / 4.11 |
| shift and turn, camera frame / truck frame | 6 | 3.57 / 3.45 | 3.98 / 3.74 |
| shift and turn, own set for each camera side | 12 | 3.39 | 4.21 |
| focal length, centre and lens curve | 4 | 4.41 | 4.62 |
| one photo moment (+20 ms) | 1 | 2.79 | 2.87 |
| **one photo moment per scene** | **3** | **1.64** | **1.71** |
| the same + one common height (5.0 +- 0.4 cm) | 4 | 1.31 | 1.43 |

- The makers' tables give the same mounting for all three scenes, so a wrong mounting would have to show as one common value. It does not.
- Fitted on one camera, tested on the other of the same scene: moment 1.3 / 2.1 / 1.1 px (A / B / C); turn 2.6 / 6.4 / 0.8; shift in the truck frame 4.8 / 1.8 / 0.6.

## Checks that do not rest on my pairs
- **Laser against laser, no photo.** 30b0fa9f at 16 m/s: side and roof lasers, stamps up to 18 ms apart (29 cm of travel), agree within 6 cm along the road after our correction. The photo is 36 cm off. So stamps, poses and motion correction agree among the lasers to about 4 ms. In A this check is too coarse: the roof lasers differ there by 0.1-0.7 degrees.
- **Depth steps against brightness steps, by program, no picks.** Best moment left / right: A 33 / 32 ms, B 22 / 19 ms, C 0 / -1 ms. It confirms B and C. In A it is 12 ms below the pairs, more than either error, so for A I trust only "about 30-47 ms".
- **Back cameras of the same scenes** (12 more things, not in the frozen list, not used in any fit). B: left +18 +- 2, right +29 +- 1 ms. C: left -5 +- 2, right +4 +- 2 ms. A: left +16 +- 12 (says little), right +35 +- 7 ms. Same order as in front, but cameras of one scene differ by up to 11 ms. The program score alone fails on the right back camera (it picks the wrong fence post).
- **The photo stamps** sit 0.14-0.30 ms after a full tenth of a second in all three scenes. My guess: they are planned trigger times, not measured exposure times.
- **The readers' pixels** (read after the freeze) agree: A 2-5 px to the left, B far things fit and near ones are pulled to the middle, C none.

## What the pairs cannot tell apart
1. A late photo from all lasers being stamped early together. The effect on the drawing is the same.
2. In 0044384a (2 m/s, turning) a time from a turn: 45 ms equals 0.28 degrees. With both free: 35 +- 5 ms and 0.05 +- 0.03 degrees.
3. In 30b0fa9f alone a time from a shift of 0.36 m along the road. Only the other scenes exclude the shift.
4. One moment from a row-by-row exposure. Lower rows want a later moment (0.045 +- 0.005 ms per row, all pairs together, carried mainly by B). Far things alone want 13 +- 3 ms in B. The bright near post in B's left back photo shows colour ghosts, as if two exposures were mixed.
5. The common 5 cm: laser too low, camera tilted by 0.21 degrees, or lens centre 2.4 px off fit almost equally well (left-out 1.43, 1.40, 1.38 px). C alone prefers the height. Side and roof lasers see the road at the same height within about 2 cm in most comparisons, so the side laser alone is not to blame.

## Limits, said openly
- The offsets were visible while I picked, and I did rough sums on single pairs before the freeze. No fit was run before it.
- After seeing its offset I raised the error of one row (AR10, a reflecting sign) from 2 to 3 px. With 2 px, with the 12 set-aside rows, or with equal weights, the moments stay at 44-45, 22-23 and 0-1 ms.
- For the back cameras I had seen the program score before I wrote down the prediction.
- A truck beside us in 0044384a is set aside: its cab front fits without any time gap (+1.2 px) while its cab edge does not (-2.8 px). I cannot show whether it stood still.
- Errors after +- count the pairs as independent and are too small if things share a fault. Rest after the best fit: 1-2 px.

## What this means for a repair
- Setting `MIDROW_US` to any one value is not a repair: +20 ms helps two scenes and breaks the third. A value fitted per scene would be tuning to the picture.
- A repair needs something in the makers' files or papers that gives the true exposure moment of each photo. I did not look; that is the other person's half.
- For any scene the expected miss is (speed x unknown gap): 23 ms at 16 m/s is 36 cm, 45 ms at 6.4 degrees a second is 3 px.
