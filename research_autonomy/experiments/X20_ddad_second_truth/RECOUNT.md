# Blind recount of X20 (DDAD laser depth against motion depth), 2026-12-25

**Final word: "gate 5 cannot be judged: the laser is too rough", so no verdict (registration only).**
Gates 1 to 4 pass. The gate 5 slope is .615, below .8. The word depends on a near border: roughness / size is .435 and the limit is .4. Under some other readings of the rules it falls below .4, and the word would then be "method does not work" (see 5). No reading I tried brings the slope to .8.

## 1. Scenes and photos
- Two cameras at one time step are apart by their mounts (median difference 1.5 mm), so the places are camera places.
- Scenes in hash order: 000178, 000156, 000152, 000184, 000165, 000151, 000190, 000187. No scene was passed over.
- Photos: 20, 20, 12, 20, 20, 17, 20, 20, together 149. They have 837 neighbours, and every photo has at least one.
- This agrees fully with the folders: the same 8 scenes, and exactly the same files in each (none missing, none extra).

## 2. Gates
| Gate | My number | Needed | Result |
|---|---|---|---|
| 1 | 100% of photos right. Grey difference: median .45, largest .68. Focal lengths and horizontal centre off by at most .0001 px | 95% | passes |
| 2 | turn .035 degrees, direction .339 degrees (643 pairs with a fit, of 837) | .2 and 2 | passes |
| 3 | 143 of 149 usable = 96.0%; 8 scenes with 3 or more | 60%, 8 scenes | passes |
| 4 | .0008 over 8 scenes | .012, 6 scenes | passes |
| 5 | slope .6153 over 8 scenes | .8 to 1.2 | cannot be judged |

Gate 5 tests, in the order of the rules:
1. 8 scenes have a slope, so not "too few".
2. Median size of the expected change .0106, above .005.
3. Slope below .8, and roughness .00461 / .0106 = .435, above .4: "the laser is too rough".

## 3. Scenes
| Scene | Value | Usable / photos | Before - after (photos) | Gate 5 slope (halves) | Shift, rows |
|---|---:|---:|---:|---:|---:|
| 000178 | .0035 | 20 / 20 | .0034 (20) | .612 (36) | -5.5 |
| 000156 | .0005 | 15 / 20 | .0005 (12) | .681 (25) | +5.5 |
| 000152 | -.0062 | 12 / 12 | .0007 (12) | .858 (23) | +5.5 |
| 000184 | -.0042 | 19 / 20 | .0014 (16) | .375 (34) | +5.5 |
| 000165 | .0015 | 20 / 20 | .0002 (17) | .511 (34) | -5.5 |
| 000151 | -.0082 | 17 / 17 | -.0011 (16) | .694 (29) | +5.5 |
| 000190 | -.0058 | 20 / 20 | -.0002 (19) | .326 (38) | +5.5 |
| 000187 | -.0075 | 20 / 20 | .0009 (20) | .618 (39) | +5.5 |

- **Scatter of the 8 values (n-1): .0045.** Range -.0082 to .0035, mean -.0033.
- Scatter of the scene means: .0140. A few photos are far off: val/003150/CAMERA_01 -.35, val/002345/CAMERA_01 +.20, val/003171/CAMERA_05 -.16, val/002344/CAMERA_01 +.10.

## 4. Photos
- Usable: 143 of 149. The 6 others have no neighbour with 100 point pairs: five of scene 000156 (CAMERA_05) and val/002809/CAMERA_06 of scene 000184.
- Both halves: 132 photos. Median absolute difference between the halves: .0029.

## 5. Open points, checks, what went wrong
**The near border in gate 5.** The rules do not say over which pixels "size" and "roughness" are taken. My reading, fixed before the run:
- size: a photo's median over the pixels used for the slopes, both halves together, then the median over usable photos;
- roughness: a photo's median over all drawn pixels, edges left out, then the median over usable photos.

| Other reading (looked at after the result) | Roughness / size | Word |
|---|---:|---|
| edges kept in the roughness | .466 | too rough |
| each pixel counted once in the size, not once per half | .410 | too rough |
| roughness only over the slope pixels | .398 | method does not work |
| both of the last two | .375 | method does not work |
| size over all drawn pixels that have a laser value there | .335 | method does not work |

- Photos redrawn at random (4,000 times): the ratio is .384 to .468 (5% to 95%), above .4 in 85% of the draws.
- **Whole run repeated with another draw of pixels** (decided after the result): slope .516, ratio .452, same word for every gate. Scene values in the order above: .0036, .0006, -.0082, -.0033, .0006, -.0070, -.0061, -.0061. Largest change .0020. Scatter .0043. Slopes: .431, .644, .746, .290, .459, .612, .380, .572.
- The roughness does not clearly explain every low slope: scene 000151 has a low ratio (.24) and still a slope of .69 (.61 in the second draw). I did not look for the cause.

**How I read other open points**
- "There" (5.5 rows further) is measured like "here", and each place takes its own farthest accepting neighbour. With the same neighbour for both places (planned before I saw the result) the slope is .586.
- The three best places of the coarse search are all followed to full size. The best must be at least .05 above the other two at full size.
- Facing the camera = parallel to the image plane. Ground and road directions come from the camera's mount.
- "One partner each" = best match in both directions. SIFT contrast limit is OpenCV's default.
- The robust fit is started three times and the fit with the most pairs is kept. In a made-up street that is almost one flat wall, a single start sometimes gave a wrong turn.
- Gate 2 counts all pairs with a fit, also the 4 that the guard dropped. 194 of 837 neighbours had no fit (130 of them at 10 m).
- A fifth with fewer than 5 pixels does not count toward the 50.
- Photos that fail still count in gate 3's 149.
- Cut of the filed photos: CAMERA_01 none; CAMERA_05 and _06 only at the bottom (973 rows left); CAMERA_09 61 rows at the top, 790 left.

**Checks before the run**, on a made-up street: depth right to .002 or better (median) wherever turn and direction were found. Slope .98 to 1.00 without laser noise, .87 to .94 with .5% noise, .67 to .80 with 1%, .00 to .03 with 3%.

**Order.** I tested on 4 photos, changed nothing in the measuring program after that, froze it, and ran all photos once. No error was found afterwards, so there is one set of numbers.

**Blindness.** I saw no result of the first count. I saw the names of the 8 scene folders before I ran my choice; the choice is fixed by the hashes. My session was started inside the forbidden project folder; I opened nothing there.

**Processor time:** about 1.3 hours in all (main run 2,316 s, second draw 2,264 s, the rest tests). At most 6 processes. 120 pixels per fifth, not reduced.

## 6. Files (on ilab3)
- One line per photo: /freespace/local/$USER/x20_recount_out/main_photos.jsonl
- Second draw: /freespace/local/$USER/x20_recount_out/second_photos.jsonl
- Printed gates and other readings: main_gates.txt, main_variants.txt, main_border.txt, second_gates.txt, second_border.txt in the same folder
- Programs with their hashes (FROZEN.txt): /common/users/$USER/x20_recount/, also in /private/tmp/claude-501/s/744714195278/scratchpad/recount_x20/
