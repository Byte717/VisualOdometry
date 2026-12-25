# Audit of silent assumptions: cuts and photo lists (`x6_truth.py`: photo, cut, list_wanderland, list_trucks, make_cuts)
2026-12-23, 21:08 to 21:30 EST. Finished. Read only: no real photo, laser file or table was opened. Numbers come from public documents or from my own made-up pictures.

## Answer
**No new fault found in the cut.** Lens model, order of the lens terms, pixel centres, pairing of photo, lens and pose, and colour order agree with the makers' public code. In my own made-up scenes, written without the project's tests, the things lie on their laser points to about .01 px on average, in both sets and at all three photo sizes.
One known fault is now proven from the makers' code (up and down in `lean`).
**Weakest point:** the only lens check on real photos cannot see wrong lens terms. A better one is cheap and needs neither laser nor model (table below).

## Fault (already known, now with proof and example)
**`list_wanderland`, line 179, `lean`: up and down are swapped.** The makers' scripts `fisheye_to_colmap.py` and `prepare_scene.py` write world = (y, -z, -x) of a z-up world, so +y points down.
- Failing example: three cameras held upright within 8 degrees, files written as those scripts do. The code says lean = 175.1, 176.2, 180.0. With `+R[1,1]` it says 4.9, 3.8, 0.0.
- Effect: only the dry-run question "upright within 20 degrees" (line 487). It says no to every upright photo and yes to one held upside down. Truth and cut do not use `lean`, and nothing is mirrored.
- The made-up world in `files()` is y-up and shares the fault. Both must change together.

## Untested, largest first
1. **Lens terms on real photos.** The check so far: one full-size scene, straightened photo rebuilt, correlation .98 to .99 (DATASET_CANDIDATES.md, line 115). In my made-up pictures the correlation is .96 to .99 even with all four lens terms left out, and the overall shift is 0. But blocks of the picture are then off by 1.8 to 3.6 px of 800.
   - Sign on a drawing: laser right in the middle, wrong towards the edges. A small photo that shows only part of the sensor would look the same.
2. **On foot: the pose counts for the photo's moment, and for the whole photo at once.** The paper says photos are triggered by moving or turning, so they are taken in motion. It gives neither the shutter type nor the moment of the pose; nor does the scanner maker's page. Another set with the same laser, photo size and focal length names a global shutter ([SZU-Campus-GLVI](https://zenodo.org/records/20604186)); that it is the same scanner is my guess.
   - Size, as an example: 10 ms at 30 degrees per second is .3 degrees, or 6 px in the full-size cut and 1.6 px in the quarter-size cut.
   - Part (b) has no time term on foot, and its turn is held near .6 degrees at most.
   - Cheapest test: over the ruler photos, the turn found by (b) against the turning rate from neighbouring poses in `transforms.json`. A slope is a time error.
3. **Trucks: one pose for all rows of a photo.** The paper names a rolling shutter. The plan does not (OPEN_POINTS.md does).
   - Size, made-up scene at 80 km/h, 22.85 ms from first to last row (value from an open driver for a sensor of that size; the truck's own is not published): upper rows .6% too near, lower rows .4 to .6% too far. Median shift about 1 px, largest 6 px. A flat road is not affected.
   - Cheapest test: fit the time in (b) once for the upper and once for the lower half of the cut. The difference is the effect.
4. **Lens centre at half and quarter size.** Ours: s(c+.5)-.5. The makers' script: s*c. The difference is .25 and .375 px in the cut. The project's test pictures are shrunk by our own rule, so they cannot decide. Small: `PHOTO_SIZES_FINAL.md` puts it at .005 of ln depth at most, and it is printed beside.
5. **Frame of `raw_pcd.ply`.** None of the makers' scripts that I read writes this file. Only the download page says that it fits the poses.
6. **Trucks, pixel centres of the lens table.** The paper describes the straightening in OpenCV's words, which speaks for whole numbers as in our code. If wrong: .4% on the road at 10 m, 1.5% at 40 m.

## Cheapest test: three checks on files of the walking set
No ruler number, no model. They can run on the opened scene and the dry-run scenes, if the lead allows it. The third needs `points3D.bin`, which was not fetched so far (size not known to me).
| Check | Expected | Settles |
|---|---|---|
| Our cut on the makers' straightened photo of the same shot, shift per block | 0 at full size; no block off | that we use lens terms and lens table as the makers did, and the right photo (not that their calibration is right) |
| Pose from `transforms.json`, turned as in the makers' script, against `images.bin` | equal | pose pairing, which way is up |
| Points of `sparse/0/points3D.bin` against `raw_pcd.ply` | nearest distance near 0 | frame of the cloud |

If all three hold and the laser still lies beside the things on foot, the cause is most likely not in our conventions but in the makers' calibration, pose or time.
- The first check, tried on made-up pictures, reads shifts to .002 px. Lens table of the other camera: 43 px right, 51 px up. Neighbour photo, turned by 6 degrees: 43 px. k1 and k2 swapped: 2.1 to 3.5 px in single blocks. Focal length 5 px too long: 1.3 px.
- A shift of .25 px to the left and up at every size is harmless: the makers' lens table names 1600 px pictures, the released ones have 800, and halving by averaging does that. At small sizes, 0 means our centre rule is right. A shift of .15 px (half) or .58 px (quarter) to the left and up does not say who is right: it appears if the makers cut the small photo with s*c, and also if our rule is wrong. In the first case the straightened photos (reported rows) are off by that much, up to 1.4 mrad.

## Small guards (one line each, none urgent)
- `{**T, **f}`: a lens value missing for a photo is taken silently from the top of `transforms.json`. Ask that all ten stand with the photo.
- `tables()` merges every folder under meta. Ask that each table is there once.
- A slant term K[0,1] would be ignored. Ask that it is 0.

## Checked and right
- **On foot:** `cv2.fisheye` with k1, k2, k3, k4 in this order, no turn between raw and straightened photo, names paired as in the makers' scripts. Straightened photos: focal length 400, centre 400 (download page).
- **My walking scene:** dots against laser points .011 px on average, .08 px at most, at full, half and quarter size.
- **My truck scene** (public table format, turning truck, side lasers): median .012 px, at most .036 px. Pixels are copied, axis at (408, 306) in 816 x 612.
- **Truck photo time, `MIDROW_US = 0`:** NOTES_truth.md calls it undocumented. The paper supports it (section 3.2, figures 2 and A2): laser and shutter meet in the middle of the photo, and both front cameras are stamped 2 ms after the lasers look straight ahead. So the error is about 2 ms, or 4 cm at 80 km/h.
- **Trucks:** no lens terms left, turns stored as w, x, y, z, photo 1980 x 943 (schema, tutorial). Poses are looked up by time alone, as in the makers' devkit; there was one truck. Tables and files are both release v1.2.
- **Pixel centres** are whole numbers everywhere: cut, mask, grid cells, photo edges. **Colours:** BGR is written and read back, then turned to RGB for models and detector.

## Limits
- I did not see the nine drawings, so I cannot say which of these points fits them.
- My scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/cut_audit/` (`chain.py`, `truck_chain.py`, `register2.py`). They can vanish with the session.
