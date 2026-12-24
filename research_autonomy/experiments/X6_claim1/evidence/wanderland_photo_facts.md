# Wanderland photo sizes: facts from metadata only
Filed by the lead 2026-12-23 14:18 EST. No photo or laser file opened, no model run, no ruler error measured. Input for the ruling asked for in D70.

# Makers, lists and choice of scenes
**The gap comes from the order of choosing, not from the hash.** The scored pick took one scene from every 10-minute group, and the ruler drew from the leftovers. Quarter-size scenes were mostly shot alone, so the pool of 124 held only 7 of them; 1 of 40 is ordinary luck from such a pool.

**More ruler scenes cannot give quarter size its own ruler.** Only six more such scenes seem to be left in v1 (about 5.3 GB new). With them, quarter size has 7 scenes in 6 groups, against the minimum of 20 groups in D59.

**There is a second gap: the scanner.** One lens calibration covers 43 scored scenes in 28 groups, among them 36 of the 51 small ones, but only 2 ruler scenes. Adding the 12 scenes left with it (at most 15.7 GB) would raise it from 2 to 9 ruler groups.

**Groups without a scored scene do not help.** They hold 42 unpicked scenes in 15 groups, all v2, with another camera and without the cloud and pose files the code needs. g008 is a special case.

**The makers do not explain the sizes.** Paper, card and lens tables disagree (4K, 2K, 1920 x 1080, 3040 x 4032). The stored size follows scanner and date, so it looks like a capture or export setting. The makers' own code rescales the lens values to the stored size, as `code/x6_truth.py` does.

**Limits:**
- Sizes of the unpicked v1 scenes are predicted from public byte counts. The same rule was right for all 209 header-checked scenes, but its limits were set on those 209.
- For this I requested one public file list (byte counts only) and public text pages. I opened no photo or laser file, ran no model, measured no ruler error, and changed no repo file or git state.
- My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/wsize (lists.py, sizes_api.py, predict.py, pool.py, why.py, left.py, cam.py, cam2.py, cam3.py). Nobody has checked them, and a few counts came from inline commands that are not saved there.

## 1a. What do the makers say about the raw fisheye photos, their sizes and any downsampling?
The makers' texts contradict each other, and none of those I read mentions three sizes or any shrinking.
- Paper: two synchronised 4K fisheye cameras with over 180 degrees. https://arxiv.org/html/2511.20620
- Dataset card: the table says 2K, the file list says original JPG, 1920 x 1080. https://huggingface.co/datasets/ai4ce/wanderland
- Download readme: typically 2K. https://github.com/ai4ce/wanderland/tree/main/download
- None of the three stored sizes is 1920 x 1080. The half size, 1520 x 2016, is nearest to '2K'.
- The public lens tables say 3040 x 4032 for all 293 v1 scenes.
- The makers' code expects this mismatch: it reads the true size from disk and rescales the lens values. https://github.com/ai4ce/wanderland/blob/main/reconstruction/gsplat/examples/datasets/fisheye_to_pinhole_colmap.py

*How:* Read the paper HTML, card, project page, repo readmes, the list of public issues and discussions, and the straightening code. Lens tables: the cameras/*.json files already on the cluster.

## 1b. Were the straightened photos made from the stored or from the original size?
Not stated. Two hints point to the stored size, but neither proves it.
- The makers' published script loads the JPG from disk, rescales the lens values to that size and samples it with plain bilinear remapping. Whether it made the released files is not said.
- The straightened PNGs are smaller in bytes when the raw photo is smaller: median 806, 915 and 1,081 kB per photo for quarter, half and full size. Within one scanner the pattern is less clean (737 quarter, 722 half, 1,091 full), and scene content also plays a role.

If they come from the stored size, a quarter-size photo is enlarged about 1.34 times at the centre (298 to 400 pixels per radian). The 510 x 382 cut then holds no more detail than the raw 380 x 285 cut.

Other mismatches: the paper describes a 120 degree cut for its own training, while the release has 90 degrees at 800 x 800. All 293 v1 lens tables name a 1600 x 1600, 90 degree straightened camera.

*How:* Read the code (cv2.remap, INTER_LINEAR; helper _scale_K_for_image_size). PNG archive bytes divided by photo count, for the 209 scenes of known size. Enlargement = 400 / (1190/4). No photo was opened.

## 1c. What is the capture device?
v1: SkylandX MetaCam Air, a hand-held scanner with a Livox Mid-360 laser, motion sensor, RTK satellite antenna and two fisheyes, processed by the maker's closed software MetaCam Studio (paper, section 3).

v2 (42 scenes, 2026) uses another camera: 2912 x 2912, focal length about 783 pixels against about 1190 in v1. DATASET_CANDIDATES.md calls it MetaCam Air2; I found no maker text that says so.

*How:* Paper section 3.1 and 3.2; lens tables of all 335 scenes on the cluster.

## 1d. What accuracy is stated for the cloud and the poses?
No independent check is reported.
- Paper: claims "millimeter-level density and accuracy" for the cloud, with no measurement behind it. Raw point spacing is 5 to 10 mm. Poses are called highly accurate and are used as the truth against which other methods are judged.
- Dataset card: no accuracy figure.
- Scanner maker: centimetre level. https://skylandx.com/metacam-air/
- Laser maker: range precision 2 cm or better at 10 m, 1 sigma. https://www.livoxtech.com/mid-360/specs

The centimetre figure already used in DATASET_CANDIDATES.md stays the safe one.

*How:* Searched the paper text for accuracy, millimetre, centimetre, RTK and survey terms; read the two product pages.

## 2a. How were the 40 ruler scenes chosen?
The 40 are the first 40 by sha256 of 'x6ruler:' + scene name, among all 124 unpicked v1 scenes. I rebuilt the committed list exactly, in the same order.
- v2 scenes were left out. With v2 in the pool only 31 of the 40 would match. No ruling I read states this step. A practical reason exists: v2 has no sparse/0 and no raw_pcd.ply (NOTES_truth.md, point 9).
- D55 withdrew the hash choice for trucks only. D57 says the committed Wanderland list counts. D59 fixes 40 scenes in 26 groups.
- The scored scenes came first: one scene per 10-minute group, smallest sha256 of the name. That gives 169 of 188 places, all v1.

*How:* Recomputed the hashes on wanderland_times335.json and compared with wanderland_ruler40.json. Read RULER_SCENES_RULING.md, OPEN_POINTS.md (lines 70 and 77), D49, D55, D57, D59 and the rule line in picked_places.json on the cluster.

## 2b. Why is only 1 of 40 ruler scenes small, while 51 of 168 scored ones are? Could the choice have caused it?
Yes. The order of choosing caused it, not the hash and not anybody's look at sizes.
- The scored pick takes one scene from every 10-minute group. The ruler pool is what remains, so it holds only groups with two or more scenes.
- 45 of the 58 quarter-size v1 scenes are alone in their 10-minute group, so nothing was left over from them. Half-size scenes were mostly shot in quick series (median 3 per group).
- The pool of 124 therefore holds only 7 quarter-size scenes (6%), 94 half and 23 full. Scored scenes: 51, 72 and 45.
- 40 draws from that pool give 2.3 small scenes on average, and 1 or fewer in 28% of cases. So 1 of 40 is ordinary luck.
- From a pool with the scored mix (30% small), 1 or fewer would have a chance of about 1 in 100,000.

Every 10-minute group has a single stored size.

*How:* Recomputed the 10-minute groups from the committed times (169 in v1, matches). Sizes: file headers for 209 scenes, archive bytes per photo for the other 84 v1 scenes (next fact). Hypergeometric and binomial counts.

## How were the sizes of scenes without a header check obtained?
From the public file list, not from headers. Raw archive bytes divided by the number of photos separates the three sizes with no overlap in all 209 checked scenes:
- quarter: 90 to 275 kB per photo
- half: 414 to 1,276 kB
- full: 1,600 to 3,917 kB

The limits were set after seeing these 209. All 84 unpicked v1 scenes fall clearly into one class: 6 quarter, 65 half, 13 full. The six quarter-size ones lie at 175 to 272 kB. These are predictions until the headers are read.

The rule does not work for v2, whose camera is different.

*How:* I asked the Hugging Face file-list service for byte counts only, at the pinned revision 2ef8b26ff0. No file content of any scene was fetched. Photo counts come from wanderland_times335.json.

## Extra: does the stored size follow the scanner and the date?
Yes. It looks like a setting per scanner and period. That is my reading; the makers do not say it.

The v1 lens tables hold 11 different lens calibrations, probably one per scanner. Quarter size occurs in only two, named here by the first focal length:
- 1191.57: mostly quarter size until 26 Oct 2025, half size from 31 Oct
- 1189.72: quarter until 12 Sep, full from 15 Sep, half from 11 Oct
- 1186.91, for comparison: full until 17 Oct, half from 20 Oct

Only 1 of 92 scanner-days mixes sizes. All 293 v1 tables name the same software version (3.8.7).

*How:* Grouped the lens values in cameras/*.json by calibration and sorted by photo time; sizes as above (209 checked, 84 predicted).

## Extra: is the gap in the ruler only about photo size?
No. One scanner is almost missing from the ruler.

| Lens calibration | Scored scenes (groups) | of these quarter size (groups) | Ruler scenes (groups) |
|---|---|---|---|
| 1191.57 | 43 (28) | 36 (22) | 2 (2) |
| 1189.72 | 40 (27) | 15 (10) | 12 (8), none quarter size |

- For 1189.72 the ruler does measure the same calibration, only at other photo sizes.
- For 1191.57, which holds 36 of the 51 small scored scenes, it hardly measures the device at all.
- Three more calibrations with 4 scored scenes together have no ruler scene.

'One calibration = one scanner' is an inference.

*How:* Joined the lens tables with the committed use labels.

## 3a. How many unpicked scenes are left in groups without a scored scene?
42 scenes in 15 groups (g106 to g120), all v2. They are poor stand-ins for v1: another camera, only .las clouds, no sparse/0 poses, no raw_pcd.ply, all with one lens calibration. Their stored size is unknown.

In v1 there are none, apart from g008, which lost its scored scene in D49. It holds three full-size scenes: the opened one, the dropped one and one unpicked.

So new v1 ruler scenes must come from groups that also hold scored scenes. All 26 present ruler groups are already like that.

*How:* Counted from wanderland_times335.json and wanderland_groups60.json; v2 contents from the public file list.

## 3b. How many v1 scenes are left as further ruler scenes?
84 unpicked v1 scenes are not in the ruler list; 82 in 39 groups without g008. 18 of these groups have no ruler scene yet. Using all 82 would give 122 ruler scenes in 44 groups.

Ruler groups by size, now and at most:

| Size | now | at most |
|---|---|---|
| Quarter | 1 | 6 |
| Half | 18 | 26 |
| Full | 7 | 12 |

The six predicted quarter-size scenes:
- 1cPFmcynZnIRhl765fA4CyQzkiAy4rPhc (g018)
- 12mKex0rDBjI8QcRSVkN_iAsLEoaPT7Ez (g023)
- 1giQzzRD71Qih-D0Kg-107HJX1KjjKZx5 (g035)
- 1XiPgHXQHnkoeCYaDMDvQhdwfade7VYKz (g040)
- 1MlUucugRAnrx86cpUuQt8fUtxFMddxju (g043)
- 1KLoyhQAk6RseYufPnxuCeXX9HPfn6LRs (g059, already has the one small ruler scene)

All six have calibration 1191.57. A separate ruler for quarter size could therefore reach at most 7 scenes in 6 groups, far under the minimum of 20 groups in D59 and under 10 for a band.

*How:* Committed lists plus the predicted sizes; g008 removed because of D49.

## 3c. What would be needed, in scenes and bytes?
- Confirm the sizes by header: the first piece of each raw archive should do. At about 64 kB per scene that is .4 MB for the six, about 5 MB for all 82 (my estimate, not tried).
- The six quarter-size scenes: laser clouds 5.41 GB, raw photo archives at most .76 GB, lens tables 4 MB. The cloud of 12mKex... (.84 GB) is already on the cluster from the first run, so about 5.3 GB is new. The cloud of 1XiPg... there is incomplete.
- All 12 left with calibration 1191.57 (6 quarter, 6 half): clouds 10.5 GB, archives at most 5.2 GB. That calibration would then have 9 ruler groups instead of 2.
- All 84 left in v1: clouds 69.4 GB, archives at most 56.0 GB.
- The 42 v2 scenes: clouds 65.0 GB, archives 145.1 GB. Not advised.

*How:* Sums of exact byte counts from the public file list. Archive figures are upper limits, because reading can stop once the three photos are found. Folder contents checked with ls.

## Not found
- Any maker statement on why three stored sizes exist, or on shrinking the raw photos.
- Whether the released straightened photos were made from the stored or the original size.
- Any independent check of cloud or pose accuracy.
- A maker text that names the v2 scanner.
- A written reason in the rulings for leaving v2 out of the ruler pool.
- Header-checked sizes for the 126 unpicked scenes outside the ruler list. The 84 in v1 are predicted from bytes per photo; for the 42 in v2 the size is unknown.
- Proof that one lens calibration means one scanner.

# Lens tables, dates, headers
Stored size follows the scanner and the date, not the scene. There are 11 lens sets, all written for 3040 x 4032. The same scanner, with the same lens values, switches size over time; set 5 used all three sizes, and on 11 October it saved half size and then full size 24 minutes later. So this looks like a changed saving setting on several scanners of one type, not one batch stored three ways and not a different product.

Quarter size comes from only two scanners (sets 3 and 5), from 10 July to 26 October 2025. From 20 October almost everything is half size. The ruler scenes are mostly late half-size ones (24 of 40 from November) with a single quarter-size scene, so they hardly cover the 51 quarter-size scored scenes.

Apart from size, the files are alike: the same JPEG quality 95 tables in all 627 photos, the same cloud header, the same camera file version, and similar walk length and point count. Full-size scenes have fewer photos, because two scanners kept one only every 4.4 s.

The size ratio is exactly 4:2:1. The code's simple rescaling of the lens centre may leave 0.25 px (half) and 0.375 px (quarter) on each axis. For a floor 1.5 m below the camera at 8 m that is 0.23% and 0.70% of depth, always in the same direction; on a wall seen straight on it is zero. This assumes whole-number pixel centres and shrinking by averaging. If the lens values count from the pixel corner instead, the code is off by 0.5 px at every size, full size included. The metadata cannot tell which case holds.

Three things to look at:
1. The makers tag 4 listed scenes 'pose_scale' (2 ruler, 2 scored), and the repo does not mention it.
2. Two or three scanners show mostly night-time stamps, which may be wrong clocks and could affect the 60-minute groups.
3. No indoor or outdoor label exists, so a link between size and scene type cannot be checked without opening photos.

Scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/wsize.

## (1a) Do sizes go with recording date?
Yes, strongly, but not by date alone. Scenes per month (2025):
- Scored, full size (45): Mar 2, Apr 1, Jun 1, Aug 3, Sep 31, Oct 7, Nov 0.
- Scored, half size (72): Jul 1, Aug 2, Sep 5, Oct 16, Nov 48.
- Scored, quarter size (51): Jul 1, Aug 17, Sep 21, Oct 12, Nov 0.
- Ruler, full size (10): Sep 7, Oct 3.
- Ruler, half size (29): Oct 5, Nov 24.
- Ruler, quarter size (1): Oct 1.
From 20 October on (all listed scenes): 86 half, 4 quarter, 0 full. On many days two sizes were recorded side by side, by different devices.

*How:* Time stamps of the left camera photos in transforms.json, in UTC, joined to the size table. The size in the photo headers agrees with the table for all 209 scenes in it (168 scored, 40 ruler, 1 not scored under D49).

## (1b) Do sizes go with a device? Distinct lens sets and the sizes that use them
There are 11 distinct lens sets (left plus right camera). Each is identical to the last digit in every scene that uses it, so I read a set as one scanner or one calibration. All 11 state 3040 x 4032. Left focal length runs from 1187.1 to 1194.0 px, left cx from 1463 to 1676, left cy from 1918 to 2099. The lens terms differ between sets, so lens values must stay per scene.

| Set | Left fl_x | Scenes | Dates | Full | Half | Quarter |
| 0 | 1189.246 | 2 | 25-29 Mar | 2 | 0 | 0 |
| 1 | 1192.296 | 1 | 30 Apr | 1 | 0 | 0 |
| 2 | 1194.015 | 1 | 9 Jun | 1 | 0 | 0 |
| 3 | 1191.572 | 45 | 10 Jul-4 Nov | 0 | 8 | 37 |
| 4 | 1191.717 | 7 | 12 Aug-10 Sep | 7 | 0 | 0 |
| 5 | 1189.723 | 52 | 13 Aug-7 Nov | 16 | 21 | 15 |
| 6 | 1187.095 | 35 | 9 Sep-8 Nov | 24 | 11 | 0 |
| 7 | 1192.181 | 19 | 12 Sep-9 Nov | 0 | 19 | 0 |
| 8 | 1191.008 | 9 | 10 Oct-3 Nov | 5 | 4 | 0 |
| 9 | 1192.302 | 23 | 3-9 Nov | 0 | 23 | 0 |
| 10 | 1188.715 | 15 | 3-10 Nov | 0 | 15 | 0 |

Quarter size comes from sets 3 and 5 only. Scored quarter scenes: 36 from set 3 and 15 from set 5. The one quarter-size ruler scene is from set 3. Of the 29 scored groups with only quarter-size scenes, 19 are set 3, 9 are set 5 and 1 has both.

*How:* Every lens row of every photo in transforms.json compared, left and right. The set number is my own label, in order of first date. The table covers all 209 scenes, scored and ruler together.

## (1c) Indoor or outdoor?
Cannot be answered from the metadata. No indoor or outdoor label exists in the makers' scene list, their page text, or the camera files. Camera travel gives no clear hint: the median widest extent of the walk is 42 m (full), 38 m (half) and 51 m (quarter) in the scored scenes.

*How:* Read the columns and tags of the published scene list (v1.3), the makers' page text and all keys of transforms.json. Extents come from camera positions.

## (1d) Place or group?
Groups almost never mix sizes: 3 of 105 scored groups do.
- g040: quarter from set 3, full from set 5.
- g072: quarter from set 3, full from set 6.
- g066: the same set 5 on the same evening, half size at 22:52 and full size at 23:16 UTC.
No location is published, so a link to place beyond the time group cannot be tested. All 26 ruler groups are also scored groups.

*How:* group60 from wanderland_times335.json joined to size and lens set.

## (1e) Scene length?
Duration and walked distance are close to the same; the number of photos is not. Scored medians, full / half / quarter:
- Minutes: 5.5 / 5.9 / 6.1.
- Metres walked: 204 / 226 / 206.
- Left photos per scene: 196 / 397 / 314.
The low photo count at full size comes from sets 5 and 8, which kept one photo about every 4.4 s at full size, against 0.4 to 0.7 s for the same two sets at smaller sizes. Ruler medians, full / half: 6.5 / 6.3 min, 206 / 245 m, 185 / 409 left photos. The one quarter-size ruler scene: 4.0 min, 114 m, 291 left photos.

*How:* First and last time stamps, camera positions and row counts in transforms.json. Distance is the sum of steps between left photos in time order.

## (2) One capture batch stored at three sizes, or different devices or software?
Neither exactly. It looks like several scanners of one type whose saving setting was changed over time. The same scanner appears at different sizes with the same lens values and the same left-right camera angle (within about 0.2 degrees):
- Set 3: quarter (10 Jul), half (27 Jul-10 Aug), quarter (21 Aug-26 Oct), half (from 31 Oct).
- Set 5: quarter (to 12 Sep), full (15 Sep-6 Oct), half and then full on 11 Oct, half (from 24 Oct).
- Set 6: full (to 17 Oct), half (from 20 Oct).
- Set 8: full (to 16 Oct), half (from 1 Nov).
The version text in the camera files is 3.8.7 in all 209 scenes, with the same keys and thresholds, so no software difference is recorded. Whether the scanner or a later export made the photos smaller cannot be seen.
One sub-class: 21 full-size scenes (16 of set 5, 5 of set 8, 15 Sep-16 Oct) are named .png in the camera file although the stored raw files are .jpg. The makers tag 20 of these 21 as low_frame_rate.

*How:* Order of sizes in time for each lens set, transforms.json header fields, file name endings, makers' quality tags. Left-right angle from the poses, pairing photos nearest in time, so it is approximate.

## (3a) Is 3040:1520:760 an exact ratio?
Yes, exactly 4:2:1 on both sides (4032:2016:1008). Size gives scale factors of exactly 0.5 and 0.25 with no rounding.

*How:* Arithmetic on the header sizes of all 627 photos.

## (3b) What pixel offset does rescaling the lens values leave?
x6_truth.py multiplies cx and cy by the scale s. It uses whole-number pixel centres elsewhere (cut centre (W-1)/2). If the lens values use that same convention and the photos were shrunk by averaging blocks, the right value is s*(c+0.5)-0.5, so the code's cx and cy are too large by (1-s)/2:

| Stored size | Offset, stored px, each axis | In full-size px | Angle | At 10 m |
| full | 0 | 0 | 0 | 0 |
| half | 0.25 | 0.5 | 0.42 mrad (0.024 deg) | 0.4 cm |
| quarter | 0.375 | 1.5 | 1.26 mrad (0.072 deg) | 1.3 cm |

One grid cell is about 7.9 px wide in the quarter-size cut, so the offset is about 5% of a cell there and 1.6% at half size. Focal length and lens terms are not affected.
The convention is NOT known. Other cases:
- Lens values count from the pixel corner (COLMAP style), block averaging: the code is off by 0.5 stored px at every size, full size included (0.42 / 0.84 / 1.68 mrad).
- Photos shrunk by keeping every 2nd or 4th pixel, whole-number centres: no offset at any size.

*How:* Read code/x6_truth.py (K scaled by diag(s, s, 1) in make_cuts; cut centre in cut()). Calculated with a focal length of 1190.5 px. Nothing was measured on photos.

## (3c) The same offset in per cent of depth
Zero on a wall seen straight on. It grows with slant. Calculated for the main case above:

| Surface | Half size | Quarter size |
| Floor 1.5 m below the camera, at 2 m | 0.09% | 0.26% |
| at 4 m | 0.13% | 0.38% |
| at 8 m | 0.23% | 0.70% |
| at 16 m | 0.45% | 1.36% |
| at 30 m | 0.84% | 2.53% |
| Wall slanted 45 degrees | 0.04% | 0.13% |
| Wall slanted 75 degrees | 0.16% | 0.47% |

The sign is fixed: floor truth comes out too far, ceilings too near, right-hand walls too far, left-hand walls too near. Left and right partly cancel over a photo. The floor does not cancel outdoors.

*How:* Plane geometry with a level camera. The 1.5 m camera height is my assumption, not a measured value.

## (4) JPEG quality tables by size
No difference at all. All 627 raw photos have the same two tables, equal to the standard quality 95 tables, colour stored at half resolution (4:2:0), the same Huffman tables, a plain JFIF header of 611 bytes and no camera data (no EXIF). So the same kind of writer made every file, and the headers show no extra loss for the small sizes. They cannot show whether a photo was compressed once before.
Median file weight in bits per pixel, scored full / half / quarter: 1.79 / 1.84 / 2.01. Ruler: 1.75 / 1.80 / 1.60 (one scene).
Because of the 4:2:0 storage, colour in the quarter-size cut has only about 190 x 143 real samples.

*How:* Parsed the JPEG header segments up to the start of the picture data on the cluster. No picture data was decoded. The table quality was matched against the standard tables for quality 1 to 100.

## (5) Is the laser cloud or pose format different by size class?
No difference in format.
- Cloud: all 209 headers are the same (binary, 'Created by Open3D', x y z as doubles, red green blue as bytes). No date, time or intensity field. File size equals header plus 27 bytes per point in every scene.
- Points, scored medians full / half / quarter: 30.7 / 28.3 / 34.4 million (0.83 / 0.77 / 0.93 GB). Ruler: 32.3 / 26.3 / 16.7 million (the last is one scene).
- Points per minute, all scenes: 5.2 / 4.9 / 5.6 million, so no sign of a different laser setting.
- Poses: images.bin holds as many photos as transforms.json in all 209 scenes.
- Straightened photos: 800 x 800 in all classes; the camera file says they were made at 1600 x 1600 and 90 degrees in all classes.
- Masks: stored at the same size as the raw photo in all 209 scenes.
- Mask archives are dated 29 Oct to 11 Nov 2025. Quarter: 51 of 52 on 29-30 Oct. Full: 45 of 56 on those days. Half: 77 of 101 from 1 Nov on. This follows the recording dates.

*How:* First 2,000 bytes of each cloud file, file sizes, counts at the head of images.bin, keys of transforms.json, PNG headers, and the first entry of each mask archive (only its header was used).

## Correction to the task text: where are the raw lens values?
cameras.bin in the scene folder is not the raw lens. It holds the straightened camera (800 x 800, focal length 400, centre 400). In the scenes checked, the top images.bin is the same file as the one in sparse/0. The raw lens values are only in transforms.json, repeated per photo, and x6_truth.py already reads them there.

*How:* cameras.bin header read in all 209 scenes (one pinhole camera, 800 x 800). Full values and the same-file check were done on 6 scenes.

## Side fact: do the straightened photos avoid the size problem?
Not certain. On the axis a straightened photo has 400 px per radian, against about 1190 (full), 595 (half) and 298 (quarter) in the stored raw photo. If the makers straightened the stored quarter-size files, those pictures are enlarged about 1.34 times and hold no more detail than the raw. File weights do not settle it: set 3 has a median of 876 kB at quarter against 1,154 kB at half; set 5 has 813 / 808 / 1,130 kB at quarter / half / full.

*How:* Calculated from the lens values, plus PNG file sizes. No photo was opened.

## Side fact: makers' warnings on listed scenes
The makers tag 4 listed scenes 'pose_scale'. I find no explanation of the tag, but it may touch the truth. A search of the repo's md, py and json files finds no mention of it.
- Ruler: 1sGqN9LMZ4kiA3DQ-qN8XX5E1ZkxEFOGq (full, g056) and 1IhzM6xy_ITYRpgfjMbmKAyTHj8JXfrkk (half, g094).
- Scored: 1JA9RtEvBAEIao0yrcm_Z1hAeyZVxhnmy (quarter, g022) and 1a3lCGhJzdFdSJTE38xq-402Vp__0NJHE (half, g081).
'blur_exposure' is about equal by size: 25% / 27% / 29% of full / half / quarter scenes.
'bad_mask' is on 4 scored scenes: 2 full, 2 half.

*How:* quality_tags column of the published scene list (v1.3), joined to the 209 scenes.

## Side fact: device clocks
Some scanners may have a wrong clock. In New York time, set 9 starts 21 of its 23 scenes between 20:00 and 07:00, set 4 starts 7 of 7 and set 10 starts 7 of 15. Sets 3 and 7 start none of 45 and none of 19 in those hours. Either these were night walks or the clocks are off by hours. If they are off, two scanners at one place could fall into different 60-minute groups. Not settled.

*How:* First photo time of each scene converted to New York time, counted per lens set.

## Not found
- Indoor or outdoor per scene: no label exists in the published files.
- Place: no location is published, only the time groups.
- Which pixel convention the makers' lens values use, and how the photos were shrunk (averaging, skipping pixels, or on the scanner). The offset in (3) depends on both, so its size is calculated for stated cases, not known.
- Whether the small photos were compressed an extra time earlier. The final headers are all alike and hide it.
- Whether the straightened photos were made from the small stored files or from larger originals.
- What the makers' tag 'pose_scale' means.
- Scanner serial numbers: none are stored. 'Device' here means one lens set.
- Whether the night-time stamps are real or a clock error.
- Limits kept: no photo or cloud data was decoded, no depth model was run and no ruler error was measured. From the mask archives I read the first entry and used only its header. I copied one small published text list (the scene manifest) from the cluster to the scratch folder. No repo file or git state was changed by me.
- Five more scene folders on the cluster have no raw photos (use 'none' in the times list, all 'showcase'). They are not in the size table and not counted here.
