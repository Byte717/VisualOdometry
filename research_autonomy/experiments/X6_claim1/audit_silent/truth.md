# Silent assumptions in x6_truth.py: cells(), nearest(), unclear(), clear(), one_scene(), front()
2026-12-23. Read only. Every number comes from my own made-up scenes (planes and boxes, own ray caster). No fresh photo, laser file, mask or table was opened. No fit value of real data is in here.

**Answer.** The grid is right: pixel, order, depth along the axis, nearest point, own truck. The weak spot is one belief behind "the nearest laser point in the cell is the truth": **that every laser point lies on a real surface, and that nothing hangs in front of it.** The makers of both sets write that this is not always so. How often it happens in our photos is not known.

| # | Assumption | State | Moves the truth | Seen by (a), (b), (c)? |
|---|---|---|---|---|
| 1 | Trucks: laser points lie on real things, also on a wet road at night | contradicted by the makers for some drives | too far | (a), (c): no; (b): not run |
| 2 | On foot: the cloud holds no people who walked by | makers' paper points the other way | too near | (a): no; (b): gives no value |
| 3 | On foot: laser noise does not matter | tested only on streets, only for (b) and (c) | .005 to .03 too near | a third to four fifths, by (b) |
| 4 | "Beside a straight edge one side is empty" (docstring of `front`) | wrong for slanted edges, safe side | no | raises (a) |
| 5 | On foot: the laser stops at glass | untested | too far behind glass | not run; I expect no |

## 1. Wet road at night (trucks)
- **Source:** the TruckScenes paper (arxiv.org/html/2407.07462, section 3.5) says that rainy night drives cause "mirroring effects in the lidar point cloud". The project's text files do not mention it (searched for rain, wet, weather, mirror).
- **What happens:** the wet road sends no light back. The ray goes on to a car or wall, and the laser reports that thing below the road. In the photo this point falls on the road surface, which is much nearer.
- **Own example**, 4 streets, road silent beyond 10 m: 21 to 31% of the truth cells are over 5% too far. (a) changes .05 to .06 of the cells (dry road: .03 to .05), no band is lost, and (c) says .0000, because the roof lasers see the same mirror image. Silent beyond 20 m only: 4 to 8% of the cells.
- (b) was not run here. I expect nothing from it, because a wet road mirrors the same edges in the photo.
- **Size:** by the plan's own formula (other cells scatter by 10%) 21 to 31% one-sided cells move a photo's median by .034 to .060. All models then look too near at the same place, which is what the test calls a shared error.
- **Cheapest test:** (i) count from the public scene tags how many scored and ruler places are rain at night (no photo or laser needed); (ii) for the truck photos of the dry run, count truth cells within 20 m whose point lies over .3 m under the road (z below -.3 in truck axes; road = 0 agrees with the paper's 2.2 m for the corner laser and 2.11 m for the camera in the table).

## 2. People left in the cloud (on foot)
- `masks.md`, point 1, found the same on its own, with the source. I only add what my part shows.
- **Own example**, street 8 m wide, points 25 mm apart, two seeds: one person crosses once at 3 m while the scan is made and is not in the photo. 58% of the truth cells are too near, the median by .30. (a) changes .01 of the cells, nothing is lost, the 50 mm rule passes (26 mm).
- With its real fit, (b) gives no value there (10 and 25 outline points, 50 are needed). So a ruler photo drops out of (b), and a scored photo stays in with wrong truth.
- Crossing at 6 m: 31% of the cells. One who walks ahead along the street: 9 to 17%. The scanner's own carrier could leave such a trace along the path; nothing I read says whether he is removed.
- **Why no part sees it:** `front` only takes away points BEHIND something. No line asks for points IN FRONT.
- **Cheapest test:** as in `masks.md`: the readers look for person-high dots where the photo shows nobody.

## 3. Laser noise (on foot)
- The nearest of many points in a cell is the one with the largest error towards the camera. The clouds of the selftest have no noise, so it cannot show this.

  | Room, points 10 mm apart, noise (1 sigma) | 5 mm | 10 mm | 20 mm | 30 mm |
  |---|---|---|---|---|
  | error of the truth, ln | -.005 | -.012 | -.029 | -.048 |
  | what (b) reads with the cloud in the right place | -.004 | -.009 | -.020 | not run |

- In two streets with points 25 mm apart: .005 at 10 mm and .011 at 20 mm; (b) with its real fit reads .001 to .003 and .005 to .007. Trucks: .002 at 20 to 30 mm, so harmless there. A wall that the scan holds twice, a few cm apart, should act the same way (not run).
- **Two effects:** all truth on foot is a little too near, and (b) alone can use up much of the .025 limit although nothing is out of place.
- The makers claim "millimeter-level density and accuracy". If that holds, the error is about .005 and small.
- **Cheapest test**, one line with existing functions on the one walking scene of the dry run: `np.nanmedian(change(P, r, G))` with the cloud not moved. 0 = no noise; -.02 = about 2 cm.

## 4. The strict filter beside slanted edges
- A corner box counts for two sides. Beside a slanted edge two opposite corners fill all four sides, and a visible far point is taken away.
- Dense clouds, all truth right. Share of the far cells called "changed", gaps 2 / 3 / 4 / 8 cells wide: upright .38 / .00 / .00 / .00; turned by 45 degrees 1.00 / .84 / .23 / .10.
- In made-up streets with posts, awnings or tables it is .04 of all cells and up to .23 in the far band; nothing was lost. An empty street has .01.
- **Safe side:** it costs truth or raises tau; it does not make a wrong truth look right. Railings, branches and roof lines may lose far bands that were right. No change asked; only the sentence in the docstring is wrong.

## 5. Glass (on foot)
- The strict filter looks 1.4 cells (about 2 degrees) far. A shop window is wider, so the room behind it becomes the truth. The makers say only that they kept reflective surfaces to a minimum. The plan does not name glass. By reasoning, not run.
- **Cheapest test:** one sentence in the plan's limits, or a count of photos with large windows by the readers of the drawings.

## Checked, no fault
- **Pixel:** a perfect depth map, read as `x6_predict.one()` reads it, gives a median error of .0000 to .0005 (trucks 816 wide; on foot 380, 760, 1516). `x6_tau.py bands` passes u and v on unchanged.
- **Cells:** 1,728 of 1,728 equal a count by hand (rows, columns, nearest, range, pixel); the point numbers `at` have the same order. The finer grid of `front` never loses a cell's nearest point (six photo sizes).
- **Depth along the axis, not the ray:** the makers' code gives z for MoGe-2, UniDepthV2, UniK3D and FoundationGeo. MetricAnything uses the MoGe-2 class; its own copy was not read.
- **Own truck:** the deepest point of the box lies .62 m ahead of the camera, the range starts at 2 m. The rule never decides a cell in the front photos.
- **Few points:** one point is enough, but it is read at its own pixel, so this shifts nothing.
- **Soft edges in a model's map** (2 to 8 pixels): the nearest-point rule adds under .001.
- **Single stray points** (spray, dust): .1% of the points spoil 25% of the cells on foot, 1% spoil 18% on trucks. (a) does see these (.22 and .18 of the cells change), so they stop a run rather than pass.
- **Laser beside camera:** .13 m apart (`DATASET_CANDIDATES.md`), 2.2 m high in the paper. The made-up truck is right.

## For the owner (no rule changed)
"Nearest point" is the most sensitive choice there is: a share p of false points spoils 1-(1-p)^n of the cells with n points. Points 1, 2, 3 and 5 all come through this door or past the strict filter. The plan's section 11 says in general that such errors are seen by no part; it does not name these causes.

My scripts: /private/tmp/claude-501/s/926784174036/scratchpad/truth_audit (own.py, t1.py to t15.py). Nobody has checked them. Two early versions ran over the 30 seconds allowed and were stopped.
