# K7 (X1.15): choices written before scoring
State 2026-12-23, 10:20 EST. **Not scored.** Script `code/x1_blur.py`. The marks in `context/driver/X1_ideas.md` are unchanged: KILL if the sd of log scale is above .20, or if fewer than half of the scenes are usable.

## What is measured
- Thin lens: blur diameter in px = A f |1/Z - 1/Z0|. A = 50 mm / 2.8 = 17.86 mm, f = 2,645 px from the scene's own K file. So A f = 47.2 px per 1/m.
- With Z = S Z_rel, blur against 1/Z_rel is a V with slope A f / S. The slope gives S. The corner (focus distance) is fitted and thrown away.
- ZEDD's file lists the focus distance in metres. It would give the scale by itself, without blur size. **The script does not use it.**
- Error of a scene = ln(S from blur) - ln(S true). S true = median of laser depth / Z_rel over the photo, the same definition as e elsewhere.

## Open points and the reading chosen
| Open in the text | Choice |
|---|---|
| Which scenes | **The 23 ZEDD scenes in the dev half of the Block B panel.** The other 23 are in the judge half, which must stay closed. The script refuses them and their F2.8 frames were not fetched. "Fewer than half" therefore means 11 or fewer of 23 |
| Which focus run | Run 5 for both F16 and F2.8: the run of the panel's photo, and the paper's reference run |
| True focal in mm | 50 mm: the paper names a Sony FE 50 mm F1.4 GM (read through a page summary). A wrong constant moves the mean, not the sd |
| Ensemble's shape | The blind panel's stored map: mean ln depth of the four members, no intrinsics, 384 px. Turned back to the original view |
| "Per edge" | Strongest F16 edge in each 24 px cell. Left out: ln depth changes by more than .15 within 40 px, clipped highlights, very dark areas, the 41 px frame border |
| "Extra blur" | F16 blurred by a disc c must equal F2.8 blurred by a disc c x 2.8/16. This removes the F16 frame's own blur exactly. Linear light, green channel, 41 px window, only a local brightness gain is free. 41 candidates, 0 to 62 px |
| Edge accepted | Mismatch at least doubles when c changes by 25% (at least .75 px) either way |
| Fit | Smallest sum of absolute errors, over slope and corner |
| **Usable** | At least 40 accepted edges in at least 4 of 24 image blocks; blur changes by at least 2 px (10th to 90th percentile); sd of ln S over 200 redraws of the blocks at most .20 |
| Sd | Plain sample sd over usable scenes, point value against .20. Interval, mean and robust sd are printed too |

**Report only, decides nothing:** the sd with a stricter gate (a smooth 6% shape error added to each redraw); the sd with the laser's shape; the ensemble's own error on the same scenes.

## Self test (made-up scenes, 8 per case)
| Case | Usable | Sd | Verdict |
|---|---|---|---|
| True aperture, 5% shape error | 8 / 8 | .018 (mean -.018) | PASS, as it must |
| Aperture off by a random factor, sd .5 | 8 / 8 | .415 | KILL, as it must |
| Almost no blur (.2 mm aperture) | 0 / 8 | - | KILL, as it must |

## Pilot
Scenes val_0004, 0015, 0028, 0042: viewed in Gate 1's data checks and dropped from every panel, so they are not scored. All 9 focus runs were used. Their shape has three of the four members, because FoundationGeo needs a GPU to load.

- **Blur is measured well.** Against the thin-lens value from laser depth and the listed focus distance, for blur of 4 px and more, the median difference per group lies between -1.1 and +.1 px.
- **36 runs, not independent (4 scenes):** 30 usable, sd of the error .161. With the laser's shape .111.
- **Focus run 5, the one to be scored:** all 4 usable, errors +.36, -.08, +.36, +.03, sd .229. Four scenes say little, but **this is on the wrong side of the mark.** With the laser's shape: -.03, -.13, +.14, +.10, sd .124. So the ensemble's shape error seems to cost more than the blur measurement.
- **The stricter gate** keeps 14 of 36 runs with sd .061, but only 1 of 4 at run 5. It would more likely fail on coverage. I kept the simple gate, because it judges the measurement and does not assume a shape error.
- Time: about 4 s of measurement a scene.

**Changed after looking at the pilot, never at the scored scenes**
1. The fit could not place the focus plane far in front of everything. Scenes wholly behind it came out wrong by up to a factor of about 6. Fixed.
2. The shape-error redraw was tried as the deciding gate, then moved to report only.
3. Before any pilot run: the 2 px blur-change rule.

## Blind check of the 23 scenes to be scored
`check.log`. No scale, no error, no usable count was computed.
- All 46 frames present, 4,104 x 2,736.
- F2.8 is 2% to 11% brighter than F16; the local gain absorbs this.
- The turned-back panel photo matches the original: r .986 to .9997, lower in every scene when moved by 8 px.
- The log also shows how much less sharp F2.8 is as a whole (ratio .12 to .90). That hints at the amount of blur, not at the scale.

## Data fetched
The cluster had only the F16 frame of run 5. 91 frames (133 MB) were read from the same public ZEDD archive that `prep_zedd.py` uses (CC BY 4.0, no agreement): 23 F2.8 frames for the dev scenes, and the other F2.8 and F16 frames of the four pilot scenes. They are on ilab1 in `/freespace/local/$USER/x1/K7`.

## Limits
- One camera, one lens, indoor rooms. 23 scenes give a wide interval for an sd.
- The paired F16 frame, aperture and focal length are all given. A pass is not evidence for a single photo.

## To score, once
On ilab1, in `code/ra` with the environment active and `VO` set:
`python x1_blur.py score /freespace/local/$USER/x1/K7 $VO/results/x1/K7`
It stops if `score.json` exists.

## Added after the review, before scoring (2026-12-23, 11:00 EST)
- The review found no blocking point. **Code, choices and marks are unchanged** (`code/x1_blur.py` md5 91670730946ec06bc587763745c17919, the same on the Mac and the cluster), so the self test was not repeated; the reviewer had rerun it.
- The run goes in the background on ilab1 with low priority and a log (`results/x1/K7/score.log`), since the script writes `score.json` only at the end. If it stops midway, the unchanged script is started again and RESULT.md says so.
- RESULT.md will give, next to the verdict: the mean (a constant bias is not punished by the mark), the robust sd, the sd with the laser's shape, and the stricter gate's count. None of them can change the verdict.
- What a KILL would mean: the slope against the ensemble's shape is too fragile. It would not mean that blur is measured badly. The reviewer's own made-up rooms with 5% smooth shape error give sd .302, against .018 in our easier self test.
- The verdict holds for focus at run 5 (3.08 m, often inside the scene) with the focus distance not given.

**Scored once, 2026-12-23 11:02 EST. Result in RESULT.md.** The first line of this file ("Not scored") was true when written.
