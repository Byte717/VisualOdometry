# Notes for `code/x6_truth.py` (sections 4 and 5)
2026-12-23. Built and tested on made-up scenes only. **No real photo, laser file or scene list was opened, the cluster was not used, and no τ exists yet.**

**Later the same day the script was changed after the rulings D66, D69, D84 and D85.** Sections 3 and 4 below are up to date. Section 0, points 6, 7, 11 and 12 of section 1, and the rows on section 5 rules and τ in section 5 describe the old command `ruler`. It is gone: `code/x6_tau.py` alone computes τ. The see-through rule, the data faults, the command `dry` and the photo sizes are described in the script itself.

**After the last two reviews:** the range is asked of the distance as it is stored (float32), so a point at 79.999998 m has no truth and is not stored as 80. `truth` takes an old `truth.jsonl` away before it starts. No limit changed. The bullet "Fewer than 20 far cells are left out" in section 0 no longer holds if the photo has a 20 to 40 m value (`NOTES_tau.md`, section 3, point 1).

Section 5 follows the text adopted at 13:31 (D59). It came out while this was being built, so the first version was changed: places are the unit, two bounds, cut and stop rules, (c) up to 40 m, no `pick`.

## 0. Changes after the review (13:55 EST)
A reviewer found three faults in the `ruler` step. All three were right: the old file gave the wrong answer in the reviewer's cases. All are fixed. `cut`, `truth` and the three measured parts were not touched. No τ had been measured.

| Fault | Now | Made-up case | Old | New |
|---|---|---|---|---|
| (a): a photo counted in a band only if 20 cells were left **after** the strict filter, so the worst photos dropped out | The 20 cells are counted before the filter | 5 to 10 m, 14 of 32 cells emptied at 14 of 26 places | band kept | (a) = .0896, band cut |
| (a): stopped at .206 once more than half of the cells changed | No limit from half of the cells on, as the formula says. The bound then has no value: the band is cut, or the run stops | 60 of 100 cells emptied | (a) = .206 | no limit |
| (c): over the whole range, truth cells beyond 40 m got no value | Each of them gets the photo's 20 to 40 m value | (c) = .03 at 20 to 40 m, 300 of 540 truth cells beyond 40 m | τ_total .0034, run allowed | .0392, no run |
| The limits .025 and .03 were compared with rounded numbers | Compared with all digits. The output file holds all digits; the printout has 4, rounded up | τ_total .02504 | run allowed | no run |

Four more changes that follow from these:
- **(c) is read in two ways, and the larger τ counts.** `c`: roof cells up to 40 m, as before. `c_far`: the far truth cells also enter, with the 20 to 40 m value. The plan's words fit `c_far`. I kept `c` too, because `c_far` alone could hide an error at 5 to 10 m behind many far cells. This is the stricter choice, and `x6_tau.py` does the same. **It is not in the plan's text; the lead should confirm it.**
- **No 20 to 40 m value** in a photo with 20 or more far truth cells: that photo has no (c). Fewer than 20 far cells are left out.
- **τ_place without a value after the cut also stops the run.** Before, only τ_total was checked. The plan says "without every τ there is no run".
- **Equal places give no τ_place.** Without rounding, noise of 1e-10 could have passed as a tiny τ_place.

The output now names the scenes where half of the cells or more changed (`scenes_half_changed`), for the whole range, each band and after the cut.

**Check against `x6_tau.py`** (13:47 file): 40 random made-up worlds, 20 per set, with missing parts and emptied cells. Bands cut, n and run decision were the same in all 40 (7 allowed). τ over the whole range differed by at most .7%, from the random redraws. Both files use the same reading of the text, so a shared misreading would not show.

## 1. Points where the plan is unclear or needs a look
The plan was not changed.

1. **Point spacing up to 50 mm may be too loose.** In made-up scenes at 50 mm, points seen through surfaces alone gave a size error of .019 (rooms) and .033 (doorway). The paper gives 5 to 10 mm between raw points. The code prints the spacing of every scene.

   | Made-up scene (mean of 3) | Real size error | (a) as now counted | (a) as first written |
   |---|---:|---:|---:|
   | Doorway, points 10 / 30 / 50 mm apart | .000 / -.004 / -.033 | -.002 / -.006 / -.032 | 0 / 0 / 0 |
   | Room, 10 / 30 / 50 mm | .000 / -.002 / -.019 | -.002 / -.003 / -.015 | 0 / 0 / 0 |
   | Street from a truck | .000 | -.004 | 0 |

2. **"Change of ln depth" needs a fixed pixel.** If cells are compared, a turned cloud often keeps the same point in the cell and the change is missed: in one made-up street it was .019 at the pixel and -.004 by cells. For (b) and (c) the code compares at the same pixel.
3. **Time of the photo's middle row is not documented.** The paper does not say what the camera's time stamp marks. I take the stamp as the middle row (`MIDROW_US = 0`). Part (b) can show an error: for a made-up 15 ms error it answered 11 to 15 ms.
4. **A 12 ms lag does not give .03 to .05 on a flat road** (OPEN_POINTS says so). Road points stay on the road when moved. At 25 m/s, not corrected, a made-up scene gave 0 on the road and .024 on a hall 12 m ahead. The correction is still right and is built.
5. **"Not enlarged".** The cut keeps the raw photo's scale at its centre. Straightening a fisheye still stretches the edge: 1.39 times in the test lens; OPEN_POINTS gives about 1.6 for the real one. It is stored per photo.
6. **"n under 20 for the whole range"**: before or after bands are cut? The code stops in both cases.
7. **(c) for the whole range:** the plan does not say how the 20 to 40 m value enters a photo's median. Two readings are computed, and the larger τ counts (section 0).
8. **(b) is not free.** The fit itself adds a few thousandths to τ, and more where large vehicles hide much of the picture: off by .001 to .026 in 7 made-up streets with two large cars close by (31 to 45% hidden in the 4 where I read the share). On average this raises τ. The run needs a measured value of about .019 or less.
9. **v2 Wanderland scenes** have no `sparse/0` and no `raw_pcd.ply`. The code stops on them. I do not know if any listed scene is v2.
10. **People and vehicles:** the detector is still a SLOT. The code only reads its masks.
11. **The 2 to 5 m truck band may be cut for lack of data, not for error.** In one made-up street the roof lasers filled none of its truth cells (72% at 5 to 10 m, 90% at 10 to 20 m, 53% at 20 to 40 m). A band needs (c) in 10 places, and I ask for 20 cells per photo. The real laser layout is not known here.
12. **Two scripts now hold the rules of section 5.** `code/x6_tau.py`, by another worker, calls `parts` of this file and applies the rules itself. The `ruler` mode here does the same step. One of them must be named as the one that fills the slots, before anything is measured; the other can check it. `x6_tau.py` needs `rows_of`, `parts` and `BANDS` from here; all three are in place. After the repair both give the same answers on made-up cells (section 0). The table of differences in `NOTES_tau.md`, point 1, describes the file before the repair.

## 2. File format assumptions
Loud = the code stops if it is wrong. Silent = it does not; use the check.

| # | Assumption | Source | If wrong |
|---|---|---|---|
| T1 | Tables `scene, sample, sample_data, sensor, calibrated_sensor, ego_pose` as `.json` anywhere under the meta folder, whole or cut to the listed scenes; files under `<root>/<filename>` | [schema](https://github.com/TUMFTM/truckscenes-devkit/blob/main/docs/schema_truckscenes.md), devkit | loud |
| T2 | Channels `CAMERA_LEFT_FRONT`, `CAMERA_RIGHT_FRONT`, `LIDAR_LEFT`, `LIDAR_RIGHT`, `LIDAR_TOP_FRONT`, `LIDAR_TOP_LEFT`, `LIDAR_TOP_RIGHT` | devkit tutorial | loud |
| T3 | `LIDAR_LEFT` sits in the module of `CAMERA_LEFT_FRONT`, right likewise | [paper](https://arxiv.org/abs/2407.07462), figure A3 | silent; compare the two `translation` values |
| T4 | `.pcd`, `binary_compressed` or `binary`, fields x, y, z, `timestamp`; metres in the laser's frame, not yet corrected for motion | paper 3.4, devkit `data_classes.py` | loud for fields; silent for "not yet corrected": then `fit` shows a time or shift |
| T5 | All time stamps in microseconds on one clock | devkit (factor 1e-6) | loud |
| T6 | Photos have no lens terms left; `camera_intrinsic` belongs to the 1980 x 943 photo | schema, DATASET_CANDIDATES.md | loud for a wrong shape, else silent |
| T7 | Turns stored as w, x, y, z; sensor to truck, truck to world; poses at 100 Hz | schema, paper | silent for the order; loud for holes over 50 ms |
| T8 | Laser points nearer than .3 m to the laser are empty returns | my assumption | silent |
| W1 | Raw photos unpacked as `<scene>/fisheye/<side>_<time>.jpg`, only the three that count | [download page](https://github.com/ai4ce/wanderland/tree/main/download) | loud if none; the count is printed |
| W2 | `transforms.json`: per frame (or on top) `w, h, fl_x, fl_y, cx, cy, k1..k4`, OpenCV fisheye; `file_path` = `<side>/<time>.png` | download page, repo `fisheye_to_pinhole_colmap.py` | loud for names; silent for the lens type |
| W3 | If the photo has another size than `w, h`, the lens terms scale with it. The public page says 1920 x 1080, DATASET_CANDIDATES.md says 3040 x 4032; the code takes either | repo, same file | loud for another shape |
| W4 | Pose = `sparse/0/images.bin`, same photo name, world to camera; also right for the raw photo, because the makers straighten without a turn | repo, same file; DATASET_CANDIDATES.md ("use `sparse/0`") | silent; look at `fit` |
| W5 | `raw_pcd.ply`: binary little endian, x, y, z in metres, in the frame of `sparse/0` | download page, DATASET_CANDIDATES.md | loud for the type, silent for the frame |
| W6 | World is Y-up and photos are upright | [card](https://huggingface.co/datasets/ai4ce/wanderland) | silent; `lean` must be near 0, not 90 |
| W7 | Straightened photos: `<scene>/images/<side>_<time>.png`, 800 x 800, focal length 400, centre 400 | download page | loud for another shape |

**One-step check on the cluster** (replaced by the command `dry` on the four dry-run scenes): run `cut`, `truth` and `ruler` on one never-scored scene per set and read `lean`, `cover`, `mm` and `fit`. A `fit` near its limits (150 mm, .6 degrees, 30 ms) points to a wrong silent assumption. This shows a first look at (b) for that scene, and section 5 allows one measurement only. So the lead should say first which scene may be used.

## 3. How to run
```
F=/freespace/local/$USER/fresh_test
python x6_truth.py cut trucks $F/truckscenes/raw names_t.txt work_t $F/truckscenes/meta
python x6_masks.py make work_t masks_t                    (GPU)
python x6_truth.py truth $F/truckscenes/raw work_t masks_t places.csv jobs=8
python x6_truth.py cut wanderland $F/wanderland/scenes names_w.txt work_w
```
- Kinds of cut: `trucks`, `wanderland`; `straight` (makers' straightened photos), `wide_trucks`, `wide_wanderland` (photos not cut). One work folder and one mask folder per kind.
- `names.txt`: `scene`, for trucks also `scene sample_token`. `groups/truck_dropped.txt` has the area as its second word: use its first column only.
- `places.csv` serves the counts only. A scene that is not in the list stops the run.
- Masks come from `code/x6_masks.py`: `<id>.png` for the truth, `<id>.fit.png` for the fit of (b), `masks.jsonl` with the SHA-256 of each mask and cut, `detector.json`. If one is missing or changed, the run stops.
- Dry run: `cut`, `make`, then `x6_truth.py dry <root> <work> <masks> <drawings>`.

## 4. Choices the plan leaves open
**Cut.** Centred on the camera axis, not on the photo's middle. Width = the multiple of 4 nearest to 65 degrees (640 px focal length gives 816 x 612). A photo without lens terms is copied pixel by pixel. Saved as PNG.

**Truth.**
- "Nearest" and the range use depth along the camera axis.
- The nearest point is taken first and tested after. If it is out of range, on the truck or masked, the cell has no truth. The point behind it is not used.
- The prediction is read at round(u), round(v) of the cut; pixel centres are whole numbers.
- Truck: each point goes through the pose at its own time (100 Hz poses, straight line and even turn between them) to the pose at the photo's time. Movement of the cabin against the chassis is ignored.
- Truck body: the box around all sensor positions plus .5 m. A cell whose nearest point lies in it has no truth. In the photo, `code/x6_masks.py` masks a pixel if its line of sight stays over .5 m inside the truck: this box, prolonged 20 m backwards for the trailer, from the ground to 4 m. By the public calibration table the two front cameras stand 4 cm behind the front of the box and look ahead, so this mask is empty in all their photos. The detector does not mask the cabin, and nobody looked at a truck photo to check this.
- Point spacing: from the circle that holds the 12 nearest points; median per photo, then per scene.

**Ruler.**
- (a) A point goes if points 10% nearer lie left, right, above and below it within 1.5 cells. A window that grows with nearness was tried first; it emptied 13% of the cells in streets where almost nothing was wrong (this filter: 3%).
- (b) Outlines of near things in the laser are laid on photo edges of the same direction, from coarse to fine. Soft limits: 15 cm, .6 degrees, 30 ms. A very small pull to zero settles ties. Outlines on or beside masked things are left out, since they may have moved. Under 50 outline points: no (b). One fit per photo. So `parts` needs the masks.
- (c) The three roof lasers together against the side laser.
- Bands (m): foot .5, 1, 2, 4, 8, 16, 30; trucks 2, 5, 10, 20, 40, 80. A photo needs 20 cells in a band; for (a) these are truth cells, counted before the strict filter. Seed 0.
- A place that lacks a part is left out of that part's average only.
- The output also holds each area, motorway, the share of truth cells that the roof lasers fill per band, (c) beyond 40 m, the three largest places, and places without a value with their speed.

## 5. Tests on made-up scenes
`python x6_truth.py selftest`: 30 checks pass, 42 s, about 1 GB at the peak on the Mac. The ".6 GB" written here before was wrong: the old file also takes about 1 GB.

| Test | Result |
|---|---|
| Both file formats written and read back | cut equals a direct picture (under 1 grey level); median truth error 0.0000 |
| Doorway, 50 mm points | wrong cells .22, after the strict filter .025 |
| 25 m/s, laser 12 ms early, hall 12 m ahead | corrected .0000; not corrected .024 |
| (b), nothing wrong | .0016 (3 streets), .0004 (2 rooms) |
| (b), known shift and turn | off by .003 (streets), .005 (rooms) in the median; change in a typical cell falls from .016 to .007 and from .023 to .003 |
| (b), two large cars move .4 m between laser and photo (2 streets) | without a mask .003 and -.077; with it -.006 and .005 |
| (c), nothing wrong / side laser 2% too long | .0000 / -.0207 |
| Rules of section 5, one made-up case each | places equal; factors 1.30 and 1.33; larger bound; stop under 20; band under 10, over .03 or unreadable is cut; 40 to 80 m takes (c) of 20 to 40 m; motorway stays out; .025 stops |
| (a), 30 truth cells, 10 / 11 / 15 emptied; 19 truth cells | .0674 / .0805 / no limit; no value |
| The cases of section 0, answers worked out by hand | as in the table there; half of the cells emptied at one place: band cut, scene named; (c) wrong only at 5 to 10 m also stops the run; no (c) at 20 to 40 m: no place counts |
| τ_total .02496 / .02504; τ_place .03003 | run / no run; band cut |
| 8 faults put into the repaired step one at a time (scratch) | all caught |
| τ above the real value, 26 places, bell-shaped errors | .97 (total), .99 (place) of 100 tries |

Extra runs with the same functions, not in the selftest:
- 10 streets and 10 rooms: after a known shift and turn, (b) was off by .003 to .005 (streets) and about .0015 (rooms). With nothing wrong it said about .002 (streets) and .001 to .003 (rooms).
- 15 ms wrong time, 5 streets: the median depth did not change, but (b) said .001 to .008.
- 2 cm laser noise, 5 streets: (b) up to .002. (c) up to .001 over all cells, but -.010 in the 2 to 5 m band.

Real photos have softer edges, trees and moving cars, so expect more.

## 6. Not done
Real files; τ; masks for people, vehicles and the truck in the photo; v2 scenes; turning the scene list into text; fisheye photos that lie on their side (only reported as `lean`). One reviewer has read the code; nobody has checked the repair of section 0 yet.
