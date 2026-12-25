# X20, first step: result
**Later: the last pilot proposed below has run. X20 ended without a verdict on the laser: `pilot2/RESULT2.md`.**

2026-12-25. 8 scenes of DDAD, 149 photos of Table 4, frozen rules (`SPEC.md`, commit 8380193), one run and one blind recount. No depth model, no GPU. Label for everything: **registration only** (the source of the driven distances is not known).

## Result
**"Gate 5 cannot be judged: the laser is too rough." So there is no verdict on DDAD's laser**, and the condition for the 50-scene run is not met.

**The frozen program printed another word, by an error of mine.** `RESULT.json` says "method does not work: up_down". The rules ask for the *median* size of the expected change; `motion.py` took the *mean* within each half photo (.0175 instead of .0098). The blind recount brought this to light. With the median, computed from the same saved pixels (`after_gate5.py`), our count gives the word above, the same as the recount. The slope itself, .46, is not touched by the error and stays below .8.

| Gate | Needed | First count | Blind recount | |
|---|---|---|---|---|
| 1 Right photo | 95% | 100% (149 of 149) | 100% | passes |
| 2 Photos against pose file | turn .2, direction 2 degrees | .03 and .31 | .04 and .34 | passes |
| 3 Usable photos | 60%, 8 scenes | 96% (143 of 149), 8 scenes | the same | passes |
| 4 Halves agree | .012 | .0007 | .0008 | passes |
| 5 Planted shift of 5.5 rows is seen | slope .8 to 1.2 | .46 | .62 | not reached |
| 5, roughness of the laser / size of the change | above .4 = cannot be judged | .48 (as run, with the mean: .27) | .44 | cannot be judged |

**How firm is the word?** Not very.
- First count: .45 to .48 for three ways to take the median, above .4 in at least 98% of redraws of the photos.
- Recount: .44, above .4 in 85% of redraws. Three of its five other readings of the rules, all with a different set of pixels, fall below .4 and would give "method does not work".
- The limit .4 comes from a reader's test on made-up photos. I did not check if that test used the mean or the median.
- No reading brings the slope to .8. **Under every reading the pilot gives no verdict on the laser.**

**Scene values** (ln laser / motion depth, median of the photos; description only):

| | 000151 | 000152 | 000156 | 000165 | 000178 | 000184 | 000187 | 000190 | Scatter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First count | -.0055 | -.0071 | -.0005 | .0020 | .0032 | -.0044 | -.0074 | -.0058 | .0041 |
| Recount | -.0082 | -.0062 | .0005 | .0015 | .0035 | -.0042 | -.0075 | -.0058 | .0045 |

Scatter of the first count: one-sided 95% ends .0023 and .0074. Scatter of the scene *means*: .0091 and, in the recount, .0140, because of a few photos that are far off (largest in the recount -.35, val/003150/CAMERA_01). 000187 and 000190 come from one drive (`scene_drives.json`).

## Does the recount agree?
By section 8 of the rules it must give the same word for each gate and scene values within .01 in 7 of 8 scenes.
- **Values: yes,** 8 of 8 scenes, largest difference .0027.
- **Gates 1 to 4: yes.**
- **Gate 5: not with the program as it was run; yes after the correction above.** The correction was made after the recount was known.

The recounting agent wrote its own programs from the rules and raw files and saw none of our results. A second draw of pixels gave it the same words (slope .52, largest change of a scene value .0020).

## Looked at afterwards: why is the slope low? (cannot change the word)
From the saved pixels (`after_why.py`, `after_why2.py`), all pixels together, so the total differs from the gate's .46:

| Pixels | Number | Slope |
|---|---:|---:|
| all that have both changes | 30,561 | .56 |
| laser shows a steady slope (rows above and below agree) | 9,351 | .89 |
| - of these, in the two lowest fifths (mostly road) | 5,674 | .92 to .95 |
| laser jumps between the rows | 19,341 | .09 |

**Likely reading:** where the surface really slopes, the motion depth follows. On fronts, trees and cars the laser's small jumps between rows are not seen by a photo patch 15 pixels wide. The recount warns that roughness does not explain every low slope: scene 000151 has a smooth laser for its size of change (.24) and still only .69. So this reading is not proven.

In the lowest fifth of the photo the laser depth is 1.3% shorter than the motion depth; in the other four fifths the difference is 0 to .6%.

## What this means
- We still do not know how much of DDAD's shared place part comes from its laser. TB1 stays open there.
- Four gates and the small scatter say that the measurement is steady. They do not say that it would notice a laser that does not fit the photo.

## Proposal to the team lead
One last pilot with a repaired gate 5, or stop. I lean to the last pilot, because it is cheap and the rest of the measurement works.
- **Only gate 5 changes:** it uses only pixels where the laser shows a steady slope over the rows above and below. Written as new frozen rules, with one reader, and counted as a second try.
- **8 other scenes** from drive groups that this pilot did not touch (16 of 23 are left), at most one scene per group. About 2 GB and 3 processor hours with the recount.
- If gate 5 fails or cannot be judged again, X20 ends for good.
- **The full run would need new rules too:** the 50 scenes are only 23 drive groups. With 23 units the scatter must be at most .0179 to clear the laser (.0199 with 50), so it can still work.

## Cost
Downloaded 1.90 GB for DDAD (7 kB for Redwood). Processor time 2.8 hours: run 1.5, recount 1.3. Tests on made-up photos before the freeze, readers included: about 8 hours more (estimate from the run times). By the team lead's rule they do not count toward the 10 hours.

## Files
`RESULT.json` (output of the frozen count, with the wrong word for gate 5), `after_gate5.py` (corrected size), `CHOSEN.json` (scenes, photos), `ddad_val_scene_map.csv` and `scene_drives.json` (scenes and drive groups), `RECOUNT.md` (the recount's report), `CHANGES.md` (log). The lines per photo with all pixel values stay on the cluster.
