# Walk scene (Wanderland): why the laser points miss the photo. Documents and data, 2026-12-23

Scene `1-9ZBpkKoZwtjTHtv76NwaWM8uQwhi3RD`, data version 2ef8b26. **[M]** = measured here, **[S]** = stated by a maker, **[G]** = my guess.
Axes of the scanner: ahead, left, up. Axes of a camera: right, down, ahead.

## 1. Answer

1. **The misfit is in the makers' files, not in our program.** [M] It is already there when the cloud is laid over the makers' own straightened photos with the makers' own lens and pose. The call our program uses (same lens terms, no turn), asked for their picture size, gives their pictures bit for bit (3 photos).
2. **The stated camera places are 60 mm off against the cloud.** [M] The left lens really sits 25 mm further right, 53 mm higher and 17 mm further back than `images.bin` and `transforms.json` say (camera axes; error 1 to 3 mm each from matched points, and a second, separate measure agrees within 4 mm across and 7 mm in height). The shift is fixed to the scanner, not to the room. It is the same for near and far things and for early and late photos.
3. **Most likely reason** [G]: the scanner's own program (MetaCam Studio, closed) uses the pose of the motion sensor (IMU) as if it were the pose of the laser, and so leaves out the 51 mm between the two. The laser maker's manual gives this step. Put in as it is, with the laser's tilt taken from a sister scanner and no shift fitted, it does 93% of what the best free shift does. A rest of 11 mm stays.
4. **Second and smaller** [M]: the pose filed for a photo is 11 ms too early for the photo's middle, and the photo is read out over 29 ms from one long side to the other. No maker says so. In our cuts this gives 0 px in photo 1 (at rest), about 9 +- 6 px in photo 2 and 3 +- 2 px in photo 3.
5. One line of ours is wrong: the sign of `lean` (W6). It touches only the yes/no line "upright", never the truth.

## 2. What the 60 mm do in our cuts (1191.5 px focal length, left camera)

Points are drawn 30/Z px too far right and 63/Z px too high (Z = distance in m): 49 and 104 px at 0.6 m, 15 and 31 px at 2 m, 3 and 6 px at 10 m. This is the readers' picture: near things far off, far things nearly right.
Check on the readers' own pixels [M]: 30 offsets at 26 places, 66 px (rms) as seen (left out: places without a direction, and repeats along one edge). The fit, made without photo 1, foresees them with correlation 0.87; 36 px stay after the full fit, 30 px after the manual's step alone. The worst misses are two places in photo 3 where reader two saw a shift to the left; for one of them reader one saw a shift to the right. Photo 3 alone asks for 39 mm up, not 53 (its own pose error).

## 3. What the makers say (in my words, one quote; line numbers of the version read)

| Place | Statement | Against the data [M] |
|---|---|---|
| Download page (`download/README.md`), line 142 | The cloud is "aligned with the scene camera poses" | Not so: 60 mm |
| Same, lines 164 and 305 | `transforms.json` holds camera-to-world poses | Right |
| Same, line 288 | A stamp is a Unix time or a frame number. Nothing on start, middle or end of exposure, clock or trigger | The filed pose is 11.0 +- 0.9 ms too early for the middle of the photo |
| Data card, line 174 | World is Y-up, right-handed | Not in this scene: y points down |
| Data card, lines 58, 92 and 163 | Fisheye with 4 terms, photos 2K or 1920 x 1080 | Lens type right, size is 3040 x 4032 |
| `fisheye_to_pinhole_colmap.py`, `fisheye_to_colmap.py`, `urbansim_raw.py` (repo at a79a82c) | OpenCV fisheye, no turn in the straightening. Poses and cloud only change axes. No word on IMU, place of the laser, or time | Both axis changes are the same, so the shift comes out of the scanner's program, not out of these scripts |
| Paper arXiv 2511.20620, device and mapping paragraphs | Livox Mid-360 with its IMU inside, mounted tilted (no angle given). Two synchronised cameras. Factory calibration. Mapping program not open | Right photos are taken 53 ms before the left ones, as their stamps say |
| Livox Mid-360 manual, PDF page 17 | IMU chip at x 11.0, y 23.29, z -44.12 mm in the frame of the points, same axis directions | See section 7 |
| Same, PDF page 22 | Range error (1 sigma) up to 2 cm at 10 m, 3 cm at 0.2 m | No common range error: 0.5 mm |
| skylandx.com, page of the MetaCam Air | Nothing on clocks, lens places or file formats | - |
| Repo commits cf0c12fc, b2da831f (spring 2026) | Known faults in the data, not named, a repaired version announced. The notice is gone, and the data history was squashed on 2026-10-07 | This scene still has the fault in 2ef8b26 |
| Repo issue 8 (open, no answer) | A user finds the released 3D models blurred | Would fit wrong poses [G] |

Whether points are corrected for motion, and which part a pose belongs to beyond "camera", is stated nowhere.
The raw photos carry no exposure data. `transforms.json` names program version 3.8.7 and `merge_mode: average`.

## 4. Our program against this (`x6_truth.py`)

| Row | Lines | Verdict |
|---|---|---|
| W1 names, W3 size | 173, 176 | Right. Photo and table are both 3040 x 4032 |
| W2 lens, W7 straightened photos | 154-162, 176 | Right: same call as the makers, pictures equal in every pixel |
| W4 pose | 170, 179 | Read as the makers mean it. All 440 poses equal `transforms.json` after the swap of axes (1e-11 mm). But the stated place is not the lens place in the frame of the cloud (60 mm) |
| W5 cloud | 246 | Right axes, cloud is sharp. No time is used: 11 ms and 29 ms are left out |
| W6 upright | 179, 487 | Wrong sign. The three photos lean by 0.7, 49.6 and 35.6 degrees, the program says 179.3, 130.4 and 144.4 |

## 5. Causes: what each must do, and what the data say [M]

Fit on the makers' straightened photos (focal length 400 px): 36,672 matched points in 203 photos (175 left, 28 right), each tied to a laser surface. Median error in px, cost in thousands.

| Model (all but the first with time and rolling) | Median | Cost |
|---|---|---|
| files as they are | 5.55 | 282 |
| nothing more | 4.32 | 248 |
| + own turn of each camera | 3.86 | 226 |
| + turns + shift fixed in the room | 3.77 | 221 |
| + turns + **shift fixed to the scanner** | **2.24** | **140** |
| + turns + manual's step IMU to laser, no free shift | 2.34 | 146 |
| own pose for every photo | 0.86 | - |

| Cause | Must do | Result |
|---|---|---|
| Pose of another part of the scanner | Near things off as 1/Z, same in scanner axes in every photo, also at rest | **Found**: 13.4, -24.7, 52.7 mm (+- 1.3, 2.7, 3.3). Right camera alone: -6, -30, 55 mm (28 photos, first number loose) |
| Cloud moved against the poses in the room | Near only, direction turns with the heading | Out: gains almost nothing. Own shift per photo (144 left photos) spreads by 5 to 6 mm in scanner axes, but by 35 and 31 mm along the two level room axes |
| Cloud itself built with the missing step | Walls doubled by up to 46 mm | Out: at 696 wall places the median share of points within 10 mm is 100% |
| Late or early pose | Near and far alike, nothing at rest | Real but second: 11.0 +- 0.9 ms. Alone it leaves most of the misfit |
| Right and left photo taken together, stamps wrong by 53 ms | Only the right camera | Out: each camera fits its own stamp (11.0 and 11.6 ms) |
| Rolling shutter | Changes across the photo, grows with speed | Real: 29.0 +- 1.5 ms along the short side |
| Lens table (focal length, centre) | Near = far, also at rest | Out: -0.3%, 0.0 and 0.5 px, no gain |
| Turn of the left camera | Near = far | Out: 0.05 degrees or less (+- 0.1) |
| Turn of the right camera | Only right photos | Real: about 2 degrees (28 photos). Our three photos are left ones |
| Straightening by the makers, half pixel, our cut | Near = far | Out: pictures equal bit for bit |
| Wrong axes, inverted pose, swapped names, turned photo | Gross, everywhere | Out: far things fit |
| Laser range error, scale of the cloud | Grows along the ray, or with place | Out: 0.5 mm; under 0.1% in both level directions |
| Drift, noise of single poses | Random from photo to photo | Real but small: at most 5 to 6 mm and 0.2 to 0.25 degrees per axis |
| Mirror steel, moved things, our see-through filter | Only at such places | Not the cause: dull columns and boxes are off too, and in my own drawing without our filter |

## 6. The measure, and proof that it finds a known error [M]

- **Matches on surfaces.** A picture point of one photo is sent to the laser surface behind it and into a second photo. The shift is the same in both halves of the walk (12.6, -22.1, 51.1 and 15.1, -28.0, 56.7 mm) and for surfaces under 1.2 m, 1.2 to 2.5 m and beyond (up: 52.5, 55.0, 57.6 mm). Errors come from leaving out one tenth of the walk at a time.
- **Known error, real photos.** Put in: -30, 40, -25 mm, turns of 0.4, -0.6, 0.3 degrees, 8 ms. Found: -29.1, 39.7, -25.7 mm, 0.40, -0.60, 0.30 degrees, 8.0 ms.
- **Laser outlines on photo edges**, a separate measure (32 left photos, 230,194 points, 11 ms put in): 29 +- 4 mm right, 46 +- 3 mm up. Known shift of 30 and -40 mm: found 30.7 and -38.2.
- **Photo 1, at rest**, shares no matches with other photos. Its outlines alone give 25 mm to the right. Up and down cannot be told from it alone: a known shift was not found there.

## 7. Where the 60 mm probably come from [G], and what backs it

- Lens places of a sister scanner (MetaCam EDU, same laser and lens type) are public, but from a third party: github.com/innowing-robotics-intern/Data-Processing-MetaCamEDU at c0f7794, `src/lidar_add_rgb/config/`. Its camera directions laid on this scene's give a laser tilt of 19.5 degrees, the same from both cameras within 1.1 degrees.
- The manual's step with this tilt is **4.6, -22.6, 45.6 mm**; measured: **13.4, -24.7, 52.7**. Directions 8 degrees apart, lengths 51 and 60 mm.
- Lens places at the start of the walk, from the origin of the room, in mm (first of two public tables of the sister scanner):

| | left lens | right lens |
|---|---|---|
| stated in the files | -16, 43, -78 | 1, -38, -74 |
| sister scanner, seen from the laser | -3, 39, -71 | -6, -37, -69 |
| found by the fit | -1, 17, -25 | -5, -68, -19 |
| sister scanner, seen from the IMU | 1, 16, -25 | -2, -60, -24 |

- So the files count lens places from the laser, while the cloud starts at the IMU. The sister scanner's sample code does add the step (`laserMapping.cpp`, `set_posestamp`).
- Against it: nobody states it, the tilt of this scanner is not documented, and the rest (9, -2, 7 mm) is larger than the error. Two public tables of the sister scanner differ by up to 9 mm, so a faulty lens place of this unit could be the rest.

## 8. Open

1. One scene, one walk, one scanner. Whether other scenes have the same shift is not known. The same fit can be run on any scene without a depth model.
2. For the ruling on a repair: the documents give the step, but neither the tilt nor that it was left out. The full fit (60 mm, 11 ms, 29 ms) is a number from the data, not from a document. After the manual's step alone about 13 mm stay for the left camera (16/Z px).
3. Only the makers can say what a stamp and a pose stand for. Their newer v2 scenes have a folder `info/` with device and calibration data (card, line 126). I did not open any.

## 9. Files

- Pictures (makers' photo with files as they are, with the manual's step, with the full fit): `/private/tmp/claude-501/s/926784174036/scratchpad/walk_docs/mk_*.jpg`. Programs: `.../walk_docs/code/` (solve3, table2, jack, perphoto, known, outline, sharp, scale, edu, readers_all, strcheck, facts). Pages read: `.../walk_docs/web/`.
- On ilab3, `claim1/fault/walk_docs/`: logs and in-between results. Fetched for this scene: 290 MB of `images.tar.gz` (185 left and 32 right photos whole; 53 damaged ones deleted). No other scene, no depth model, nothing of the plan changed.
