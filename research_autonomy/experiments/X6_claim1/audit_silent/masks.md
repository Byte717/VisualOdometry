# Audit of silent assumptions: x6_masks.py

**Answer.** The masks lie on the right pixels, and I found no way for them to favour one model. Three things are open:
1. On foot a passer-by is masked in the photo, but the trail he may leave in the laser cloud is not. No part of the chain would see it, and it moves all models the same way. The makers' own paper points to such remains in the clouds; how many fall into our photos is not measured.
2. The made-up tests of the fit (b) use a mask that no detector can make.
3. The hit rate ordered in D84 is not on record where I looked, and `rate` cannot see false alarms.

All numbers are from made-up scenes. No fresh photo, laser file, mask or table was opened, no detector was run.

## 1. Trails of passers-by on foot (untested assumption, the one that matters most)
- **Assumption:** masking people in the photo is enough. By the makers' paper there is one global cloud per recording; the code reads no time from its points. The mask is of one moment.
- **Own example:** floor, wall at 8 m, walker masked where the photo shows him, points of his path left in the cloud.

  | trail | none | 1 m wide at 4 m | 2.5 m at 4 m | 5.2 m at 4 m | 3.3 m at 2.5 m |
  |---|---|---|---|---|---|
  | truth cells wrong by over 10% | 0 | .042 | .160 | .367 | .568 |
  | cells the strict filter changes | 0 | .007 | .008 | 0 | 0 |

  The see-through rule dropped nothing. With points 40 mm apart instead of 20 mm the shares are the same within .01.
- **If it is so:** the truth is too near for every model at once, which looks like a shared error, and (a) does not see it. By the plan's own formula, shares of .042 / .160 / .367 could pull a median by .005 / .024 / .081.
- **Do real clouds hold trails? The makers' paper points that way** (arxiv.org/html/2511.20620, whole text searched). The mesh they take from this cloud has small loose pieces that they put down mostly to passing things, and they guard the start of a training that begins from this cloud against floaters left by passing obstacles. They clean the mesh; no step that cleans the cloud is described. Against it: they kept moving things to a minimum while recording.
- **Not in the plan:** a word search of PROTOCOL.md (moving, passer, trail, ghost, pedestrian) finds nothing on it. Section 11 names vehicles on the road, and says in general that what the strict filter misses is seen by no part.
- **Cheapest test:** the two readers of the dry-run drawings look for points hanging in the air, person-high, where the photo shows nobody. Then ask the makers if `raw_pcd.ply` was cleaned of moving things. If trails are found, what to do is a question for the owner, before any ruler number.

## 2. The tests of (b) use a mask that no detector can make
- **Certain, by reading:** `t_cars` and `t_fitmask` in x6_truth.py use `cars_seen(r, S, car, go)`. It covers a moved car where the laser saw it AND where the photo shows it. The detector sees only the photo. The fit adds 1/80 of the width (10 of 816 pixels).
- **Size:** two cars .4 m sideways at 9 m (28 pixels), true change 0, (b) over all cells as on trucks:

  | street (seed/number) | 5/0 | 5/1 | 6/0 | 7/0 | 8/0 | 9/0 | 10/0 | 11/0 | rms of 7 |
  |---|---|---|---|---|---|---|---|---|---|
  | both places (the tests) | -.0058 | -.0204 | -.0194 | none | -.0019 | -.0230 | +.0083 | -.0013 | .014 |
  | photo's place only | +.0375 | +.0060 | +.0082 | -.0251 | -.0111 | -.0396 | -.0640 | +.0020 | .032 |

  I ran the first three, saw no clear winner, then fixed seeds 7 to 11 and ran them once. All eight are shown. Photo only is further from 0 in 5 of 7.
- **Probably smaller on real roads.** The makers trigger each camera so that laser and photo meet at the image centre. At 10 laser turns a second (my assumption) the edge of the cut is 9 ms off: a car crossing at 14 m/s is then 9 pixels off at 9 m, just inside the margin (row-by-row exposure left out). Cars moving along the road did no harm (.37 m, one street: .0006 with either mask).
- **Direction:** the plan adds the squares of (b), so such noise raises tau on average. It tends to stop a run wrongly, not to let a wrong one through (from the formula, not simulated).
- **A wider margin is no cure:** with 30 pixels instead of 10, seven of the eight streets fall under 50 outline points and have no (b); the eighth says -.0129.
- **Cheapest test:** build the mask in both tests from `go` alone. From the dry run, print the largest time gap between laser point and photo inside the cut.

## 3. How good the detector is, is not on record
- D84 orders one hit rate on exposed Argoverse 2 photos. I found no result in the text files and commit titles of the repo, nor in this session's scratch folder. REVIEW_code.md says only that the detector ran on 20 such photos, .8 s each. I did not look on the cluster.
- **`rate` cannot see false alarms.** A made-up detector that masks the whole photo gets "hit 1 of 1 by mask" for people and for vehicles. Only the column "by box" says 0. The masked share is not printed.
- In the real run a photo that loses its truth to its mask is counted under "10%". The mask is not named as the cause.
- **Cheapest test:** run `rate` once on the exposed photos, file the numbers, and add the masked share outside the labelled boxes.

## 4. Small points
- **"The same scale" is not the same scale for the network.** The detector's own preparation (settings file of the pinned revision: short side 800, long side at most 1333) enlarges every 65-degree cut 2.81 times, but straightened photos 1.34, wide truck photos 1.45 and wide photos on foot 1.05 times. Small people may be missed more often there. The three sizes on foot are treated alike. This touches only results that the plan prints beside the main one. Worked out from the settings, not run.
- **Animals** are among the things the makers mask for their own training; our six words have none.
- **Photos that lie on their side:** the exposed test photos are upright. If raw photos on foot lie on their side, the detector may miss people. Wait for `lean` with the repaired direction of y.
- **The truck itself:** the mask is empty by geometry (the line of sight leaves the box after at most .1 m, the limit is .5 m). That holds only if nothing sticks out in front of the sensors, such as a mirror arm. The makers' paper does not say. Test: the readers of the drawings answer "is any part of the truck in the picture?"

## 5. Checked, no fault
- **Place and axes:** an off-centre block came back within 1 pixel (middle of the block) at six photo sizes (the wide photo on foot was not tried); width and height are not swapped.
- **Colours:** the photo is turned from BGR to RGB; the settings of both detectors list their means in RGB order.
- **Calls:** box form (left, top, right, bottom in pixels) and size order (height, width) fit the public code of the detector. I read the current version, not the one on the cluster.
- **Nothing found:** the whole photo is kept and counted as a normal photo.
- **One model favoured:** no. Masks are made before any model runs, are the same for all, and x6_predict.py never reads them.
- **Files:** a changed mask or cut stops the run (hash). `x6_masks.py selftest`: all ok.

My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/audit_masks (sideways2.py, photo_only.py, trail.py, alarm.py, place.py). Nobody has checked them.
