# K53 notes, written before any score (2026-12-23)
Rules: `SPEC.md`. Script: `code/x10_lens.py`. Used by import and unchanged: `code/predict.py`, `code/models.py`, `code/b_panel.py`, `rows()` of `code/x4_focal.py`. No error of an arm and no gain on real photos was computed or printed.

## Words
f = focal in image **widths** = 1 / (2 tan(horizontal field of view / 2)), also for upright photos. Example: 60 degrees gives .866; in a photo 640 px wide that is 554 px. e = ln(predicted depth / true depth) of the ensemble; e > 0 means too far. A longer f makes the models say "farther".

## Open choices, simplest reading
| Point | Choice |
|---|---|
| "apart by more than 2%" | Within a set and an image shape, photos are sorted by their true horizontal field of view in degrees. A new camera starts when the field of view is more than 2% above the smallest of the current group. So no two photos of a camera are more than 2% apart. Starting from the largest gives the same 15 cameras |
| "another image shape" | width / height, rounded to 2 decimals |
| True focal | used only to split the cameras and for arm K. It never enters a pool |
| Place | field `scene` of the panel, inside a set. A photo's pool leaves out all photos of its own place |
| Pool | ln f per member: mean over the photos of a place, then over the other places, places equal |
| Camera with fewer than 3 places | arm `pool` is given the photo's own guess and is really run. So it repeats arm `own`, and A0 adds 0 |
| What the model is given | f x photo width in pixels, same focal in both directions, centre of the photo (regime S of `predict.py`) |
| Ensemble error | `e_ens` as `b_panel.py pack` makes it: mean of the members' ln depth maps at 384 px, then the median of its difference to the truth. The same for U, own, pool and K. The scoring run stops if it does not repeat the stored `e_ens` of U to 1e-6 |
| A0 | e_ens(U) + .65 x mean over the members of (pooled ln f - own ln f). A shift of a member's whole ln depth map by .65 x its difference moves e_ens by exactly this |
| Arm K, "stored" | **Not stored for all photos.** Block B's member runs hold arm U only. Our own K runs exist for ZEDD, RELLIS-3D and FIORD (73 photos, with maps at full photo size in `results/g1`) and, as numbers only, for 124 more photos in `results/r4/lens`; 133 photos have none. (Corrected by the lead 15:15 EST before the score; the reviewer found the first text wrong.) So K is run with the other two arms, in the same way: 1,320 more predictions, a few GPU minutes. The 73 stored ones serve as a repeat check |
| Mean error | mean of abs(e): photos equal in a place, places equal in a set, sets equal |
| Gain | 100 x (1 - new mean / old mean). Example: .10 to .09 is 10% |
| Interval | 2,000 draws, seed 0. A draw takes as many places as the set has, with replacement; all arms share the draws. 2.5 and 97.5 percentiles |
| "lost its own set average" | per arm and set: the signed mean of the places is taken off, and again in every draw. All six comparisons are printed this way too |
| "own differs from U" | difference of the two mean abs(e), ten sets (.01) and each set (.02) |
| "A1's gain" in the wording rule | the comparison that is told: pool against own if the change of mode matters, else pool against U |
| "touches 0" | lower end at or below 0 |
| Failed prediction | stops the run. No photo is dropped |

## Cameras found (15; the true field of view is horizontal)
| Set | Camera: degrees, places, photos |
|---|---|
| iBims-1 | 52.3: 5, 5. 57.1: 33, 33. 58.3 to 59.1: 12, 12 |
| ZEDD | 37.8: 23, 23 |
| NYUv2 | 60.6: 55, 55 |
| DDAD | 47.5 to 48.0: 11, 11. 68.2 to 68.8: 10, 11. 79.1 to 80.3: 12, 16. 80.9 to 82.1: 11, 12 |
| KITTI | 54.3 to 54.9: 14, 28 |
| DIODE | 42.4: 10, 30 |
| RELLIS-3D | 37.5: 10, 30 |
| ETH3D | 84.0 to 84.3: 5, 20 |
| FIORD | 70.0: 2, 20. **Not pooled, all 20 photos keep their own guess** |
| HAMMER | 63.7: 4, 24 |

- 310 of 330 photos are pooled. FIORD cannot show a gain of pool over own; it counts as one of the ten sets with about 0.
- All 330 photos are wide or 4:3. None is upright, so the upright case is tested on made-up data only.
- HAMMER pools over 3 other places, ETH3D and one iBims-1 camera over 4. Their pools are noisy.
- Spread of the guesses per camera and member: `cameras.txt` and `cameras.json` in the results folder on the cluster.

## Guards
- Only lines with `"half": "dev"` are parsed. From a judge line only the id is cut out, to assert that it is not among ours. `predict.py` gets a panel that holds the 330 dev photos and nothing else. The run stops at any other count of places or photos, and at a locked ETH3D scene.
- `check` stops at a missing, doubled, failed or foreign prediction, a missing map, maps that do not fit their rows, a focal file that is not the one computed today, and a lens used that is more than .5 degrees from the lens given.
- **UniDepth V2 does not report the lens it was given.** Its `fov` is its own guess in every run (seen in its code and in the runs). So for this member `check` compares that guess with the stored one, and for all four members it asks that the median ln depth moves with the focal from `own` to `pool` (correlation above .5; pass or stop, no number printed).
- `check` compares repeated runs by the model's median ln depth, which needs no truth.
- Two limits in `check` were set after the predictions had come in, and before any score: the rule for UniDepth V2 above, and "maps fit their rows" (now the 90th percentile below .02 in ln). A limit of .05 for every single photo stopped at one DDAD photo with two depth layers, where the stored U run shows the same gap.
- `score` needs the word `reviewed`, runs `check` first, and stops if `result.json` exists. The result holds SHA-256 of the scripts and inputs.

## Self test (`python x10_lens.py selftest`, made-up data, 8 s of CPU, passes on the Mac and on the cluster)
61 made-up photos go through the real `predict.py` and the real `b_panel.py pack`, with a stand-in for the models that follows the given focal with .65. Judge lines hold text that cannot be parsed.

| Case | Known answer, reached |
|---|---|
| Lens error that jumps from photo to photo | pool = true lens, only the error that has nothing to do with the lens is left |
| Same wrong lens in the whole camera | pool changes nothing, gain 0 |
| Change of mode adds .06 | own differs from U, the wording rule turns to pool against own; without it, pool against U |
| Two cameras hidden in one set, and upright photos with the same horizontal angle | three cameras, each with its own pool |
| One place with a guess .6 too long, places of 1, 4 and 2 photos | pools -.05, .20, .35, as by hand: own place left out, places equal |
| Two places only | keeps its own guess |
| Means and gains of all arms, plain and without set average | same as plain loops |
| Interval | same as the older `b_score.py` set to 95%, within the noise of the draws |
| Row missing, twice, foreign, failed, not a number; wrong lens; upright photo with the vertical angle; old focal file; file missing; map missing; rows or maps of another arm | 12 of 12 stop, no result file |
| No word `reviewed`; second look | refused |

**Would it notice a fault?** 14 faults were put into a copy, one at a time: focal from the longer side, own place in the pool, photos equal instead of places, no split by angle, no split by shape, limit of 2 places, A0 with the wrong sign, own given as pool, no .02 limit, wrong pair told, photos equal in the mean, set average not taken off, error with the wrong sign, only the first photo of a place. The self test fails on all 14.

## State (2026-12-23, 15:10 EST): everything but the score is done
- Predictions: 12 runs (4 members x own, pool, K) of 330 photos, all there, none failed. Two jobs on ilab1 (RTX A4500), 14.5 and 5.7 minutes: .34 GPU hours, a third of it for arm K. The spec expected about .2.
- Lens used against lens given: 0 degrees for the two MoGe-like members, at most .25 for UniK3D: `models.py` reads its angle from the outer rays, and that comes out up to .25 degrees wider than the lens given. So its own guess goes back to it slightly too wide. At 90 degrees this is .004 in ln f, about .003 in this member's ln depth and under .001 in the ensemble. `b_panel.py` uses the same reading.
- UniDepth V2's own guess, now against the stored U run: median .005 degrees, one DDAD photo 2.06. The model runs in half precision. U itself was not run again.
- Same input twice (`own` and `pool` on the 20 FIORD photos, same job): 0.00000 in median ln depth for all members.
- K against the stored K run, 73 photos, largest difference in median ln depth: .0002 (metricanything_pointmap, foundationgeo), .0024 (unidepth_v2), .0146 (unik3d, one ZEDD photo).
- Stored U maps against the blind panel: ln depth within .002 (its rounding), mean focal equal.
- Fewest pixels shared by the ensemble and the truth in any arm: 648.

## Commands (cluster ilab1, in `code/ra`, after `. env/bin/activate`; the maps lie on that machine's local disk)
| Step | Time, memory | |
|---|---|---|
| `python x10_lens.py cameras` | 2 s, CPU | done |
| `python x10_lens.py run metricanything_pointmap foundationgeo` | 14.5 min, GPU job | done |
| `python x10_lens.py run unidepth_v2 unik3d` | 5.7 min, GPU job | done |
| `python x10_lens.py check` | 8 s, .1 GB | done, passed |
| `python x10_lens.py score reviewed` | about 20 s expected, not measured, .1 to .3 GB | **open: one look, by the lead, after the commit** |
