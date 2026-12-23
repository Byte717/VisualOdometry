# K13 (X2.4): choices written before scoring

> **Lead, 2026-12-23 13:41 EST (D60):** the open question is answered with **NO**. The Commons API stays unused, because the site's robots file disallows its address. `lead-approves-api` may not be passed. Part A is "not run", X2.4 is parked and not counted as failed. The chain test on data we have may still run.
**State 2026-12-23, 14:47 EST: ready for the independent check, not scored.** The rules are `AMENDMENT_1.md`, then `AMENDMENT_2.md` (aim, shape check, part B without part A). Marks unchanged. Script `code/x2_sign.py`, md5 `fa1e5fe9a3586ab778cd7eb7321af3c3`, the same on the Mac and on the cluster.

## What was done after the review (14:18 to 14:47 EST, before any scored photo)
| Blocking point | Confirmed? | Repair |
|---|---|---|
| 1. SAM points miss the plate | yes, on the picture sheet: 0 of 16 | points 1.0 m higher: 8 of 16 spare backs |
| 2. No valid way to run part B | yes | the lead's ruling (`LEAD_RULING.md`); the word `partA-not-run-D60` replaces the check for a PASS of part A |
| 3. A merged plaque reads as 36 inches | yes, on made-up signs | shape check, limit -.10 |
| 4. Fronts never looked at | yes | 6 of 7 usable, whole plate each time |

- **Small points repaired:** a missing map value stops the run and names the sign. The self test now covers view, choice of signs, points, the word and the one look. The size of a pilot sign is no longer kept.
- **Small points left open, for RESULT.md:** `signs.json` gives 656 tracks, 307 admissible and 261 after the 5 m rule, but not the loss for each rule. "No mask that fits an octagon" mixes the overlap and the 3 px rule.
- **Correction:** the sentence below on plates above width / height 1.05 is wrong. The reviewer measured +.5% over ALL 176 plates, +1.4% on the 53 above 1.05 and +3.2% on the 10 above 1.10 (largest 4.0%).
- **Downloads:** 244.5 MB used. The scored signs are reserved at 246.4 MB, together 490.9 of 500 MB. **No further pilot photo may be fetched, and `signs` must not run again.**
- **Where it runs:** all on ilab2, CPU, `OMP_NUM_THREADS=12`. About 6 s a sign for SAM and 10 s a sign for MoGe-2, so about 40 minutes for the scored signs under today's load. No GPU.
- **Deleted at 14:23 EST:** the builder's loose files in W, including the saved Commons pages with user names. The robots file is kept as `results/x2/K13/robots_commons.txt`.

**Order after the check and the commit.** In `code/ra`, environment active, `VO` set, W = `/freespace/local/$USER/x2/K13`, O = `$VO/results/x2/K13`:
`python x2_sign.py fetch W O main partA-not-run-D60`, then the same with `masks`, `count`, `maps`, `scoreB`. If `count` says fewer than 60 signs or 20 fronts, the verdict is NOT READ and `maps` refuses. Compare the md5 first.

**Everything below is the state of 13:41 EST, kept as written.** Where it differs from the lines above, the lines above count.

State 2026-12-23, 13:41 EST, stage 1 (build). **Not scored, and stage 1 is not finished:** the cluster login ended at about 12:10. What is missing is listed at the end. Script `code/x2_sign.py`. The rules are `AMENDMENT_1.md`; its marks are unchanged.

## One decision is open: may part A use the Commons API?
**No request was sent to the API, and nothing about the ten scored categories was read.** Part A cannot run until the lead decides.

| Text on the site | What it says |
|---|---|
| `commons.wikimedia.org/robots.txt`, block for all clients | `Disallow: /w/`. The API address is `/w/api.php` |
| Robot policy, general rules (wikitech, version of 2026-03-16) | robots must honour every directive in the robots file |
| The same policy, "Action API rules" | clients without an account may use `/w/api.php`, one request at a time, below 5 per second |
| API usage guidelines, version 1.0 | no prior permission is needed for use that follows the policy |
| User-Agent policy | wants a way to contact the operator. Our rule forbids that, so the site may answer 403 |

- The site thus publishes rules for robots on its API, and we would send one request per 5 s. But our rule says "obey each site's robots file", and read literally the file says no. I did not settle that myself.
- **If yes:** run `list`, `meta` and `look` with the word `lead-approves-api`. Without it the script checks the robots file and stops. It also stops at a 401 or 403.
- **If no:** part A cannot run as written, because `deepcat:` search exists only under `/w/` and `/wiki/Special:`, both disallowed. File pages (`/wiki/File:...`) are allowed and carry the same metadata, but another way to list the files would need a new amendment.

## Part A: open points and the reading chosen
| Open in the text | Choice |
|---|---|
| Sensor table | openMVG `sensor_width_camera_database.txt`, 6,885 lines, sha256 `716218d3ee6e59bc6b0211e3e527b0199a31c8a28820ec6b9fd58a03114e16dc`. Fixed before any photo metadata was read, pilot included; the script checks it |
| Model found in the table | Same make and same name (letters and digits only); else entries of that make that end with the name, if their widths agree within 2% |
| "Oldest upload first" | The search's own order by page creation time |
| Search limit | A warning about the deep category stops the run. It is never read as an empty list |
| Focal in px | 35 mm equivalent on the picture diagonal; if absent, mm / sensor width x longer side. Must lie between .2 and 60 times the longer side |
| "Names a camera model" | Any model text except empty, "unknown", "digital camera" and the like |
| Same uploader, same day | Over all ten categories. The first in hash order counts, the others fail. Day = date taken. Files without a date share one day |
| 15% of 3,000 | The divisor stays 3,000 even if a list has fewer than 300 files. The share of sampled files is printed too |
| Camera models | Different make and model names among passing files, spelling differences removed |
| 640 px photos | The site serves only standard sizes, so 960 px is fetched and shrunk to 640 |
| Who looks | The scoring agent, at the sheets (two photos each, not shrunk). No detector or other vision model marks the photos. If "by eye, no model" was meant to demand a person, the lead must say so |
| Looking | A red bar of 25 px stands above each photo: 40 px on a picture 1,024 px wide. One whole object is enough. Drawings and screens do not count. Answers go into `look.csv`; a doubtful size (mini ball, compact keyboard) is noted but decides nothing |
| Privacy | File titles, user names and plate text are never written to disk: only page number, hashes, date, camera fields. The sheets stay on the cluster and are deleted after the look |

**Known weak point of the projection.** The rule "same uploader, same day counts once" is applied to 300 files, but the share is then multiplied by up to 10,000 files. A full list holds far more such repeats, so the projection is too high for categories fed by a few uploaders. The mark is fixed; RESULT.md must say this.

## Part B: open points and the reading chosen
| Open in the text | Choice |
|---|---|
| Roles | `train_c1.load` on all eight target dirs: 332 train, 40 gate, 24 stop drives. Every file request asserts a training drive |
| Box size | The three size columns are never asked for or decoded; the reader refuses them |
| Facing | The box's x axis is the front of the plate. Checked on pictures, see below |
| "Turned at most 40 degrees" | Angle between plate normal and line of sight, level part only |
| "Nearest view" | Smallest depth at the photo's time. A sign with a front view uses its nearest **front** view |
| Signs within 5 m | Compared inside the same city only. This comes before fronts and backs are chosen |
| SAM 2.1 | hiera-large, whole original photo. The model shrinks it to 1,024 x 1,024 itself |
| Octagon | Best overlap with an anti-aliased octagon, three starts. Large masks are thinned first, whatever they show; no size limit |
| "3 px off the edge" | Asked of the mask |
| Laser window | First run of 8 sorted depths that spans .5 m or less, then all points up to .5 m behind the nearest one |
| MoGe-2 | `models.load('moge2')`, photo shrunk to 1,024 px as everywhere in this project, true focal given, picture centre not moved |
| Laser S | Laser points thinned as in `prep_video.av2` (returns seen through nearer surfaces dropped), S = exp(median ln(laser / map)) |
| "Size class needed" | S mark after adding ln(nearer standard / .762) to r, all three limits |

**Order for the scored signs:** `fetch`, `masks` (prints counts only), `count`, `maps`, `scoreB`. `maps` refuses if there are fewer than 60 signs or 20 fronts. All of them refuse unless `A.json` says PASS.

**A limit in the specification.** A plate far to the side has width / height = cos(turn) / cos(bearing). For 53 of the 176 signs this is above the allowed 1.05 (10 are above 1.10, the largest 1.12). In made-up plates this reads the size .5% too large, sd .9%, on those plates. Small against the marks, so nothing was changed.

## Signs found (position, facing and point count only)
| | Signs | With a front view | With a back view |
|---|---|---|---|
| Amendment, before losses | 300 | 61 | 253 |
| This script, before losses | 307 | 64 | 257 |
| After the 5 m rule | 261 | 56 | 216 |

- **To be scored: 56 fronts and 120 backs.** 85 more backs are spare; the pilot uses only those.
- 216 of 332 drives have a stop sign; 146 have an admissible view. Median distance 11.6 m.

## Self test (made-up data)
**No complete run of the present script yet.** Results so far, from versions of the same day:

| Test | Result |
|---|---|
| Part A, rich supply | PASS, as it must (37% pass, 65 models) |
| Part A, 10% pass the metadata check | FAIL, as it must |
| Part A, metadata fine, 2% usable | FAIL, as it must |
| Part A, the site answers "too many categories" | stops, as it must |
| Part B, all 30 in, map error .03 at the sign | PASS, as it must |
| Part B, map error .17 | KILL, as it must |
| Part B, a third 36 in | SIZE CLASS NEEDED, as it must |
| Part B, one blob around .83 m | INCONCLUSIVE, size mark fails, as it must |
| Part B, focal 15% off | INCONCLUSIVE, size mark fails, as it must |
| Part B, 50 signs | NOT READ, as it must |
| Size read from 200 made-up plates, realistic turns | mean error +.0015, sd .006 |
| Laser S read from the same photos | mean error -.005, sd .0005 |
| `odds`: shares of PASS and KILL written in the amendment | **not run** |

The last part B run stopped on its own accuracy check: some made-up plates were turned further than the rule allows. The plates were corrected (the 200-plate line above), but the whole test has not been repeated.

## Pilot so far
**Part A, on file pages of two categories that are not scored** (golf balls, fire hydrants; 50 files, 1.2 MB, 5.4 s a page):
- Picture size read for 50 of 50. 44 have metadata, 37 name a camera model, and all 37 are found in the sensor table.
- 10 of 50 pass. Losses: 20 shape, 13 no camera model, 7 same uploader and day. This says nothing about the ten scored categories.
- Five files carry both focal records. Four agree within 2.5%; one is 14% apart or more (a compact camera, probably digital zoom, which the 35 mm figure includes). **A recorded focal can thus be wrong without any crop.** `scoreA` counts such files, report only.
- No photo was fetched: the link pattern was wrong. Corrected, not yet run.

**Part B, on spare backs:** 16 photos and sweeps fetched, 1.2 MB a sign. SAM was started just before the login ended; its result has not been seen.

**Download count:** 236 MB (217 MB boxes, poses and photo lists; 19 MB pilot). The 176 scored signs need about 213 MB more, together about 450 MB, below the 500 MB stop. **`signs` must not be run again:** it would cost another 217 MB.

## Still to do in stage 1, after the login
In `code/ra` with the environment active; W = `/freespace/local/$USER/x2/K13` on ilab2, O = `$VO/results/x2/K13`.
1. Copy `code/x2_sign.py` to `code/ra` (the Mac's version is newer than the cluster's).
2. `python x2_sign.py selftest`. It must end with SELFTEST OK.
3. `python x2_sign.py pilotA W O`, look at the sheet.
4. `python x2_sign.py masks W O spare 16`, then the same with a last argument `1024` (a window of original pixels instead of the whole photo). Compare sharpness of the octagon on these spare signs, check on the pictures that the points sit on the plate and that "back" shows a back. **The whole photo stays the choice unless it clearly fails there;** any change is written here before scoring.
5. `python x2_sign.py maps W O spare 16`, for timing only.
6. A front-side check by picture only (no size, no S): no spare front exists, so use fronts that the 5 m rule removed.
7. Delete the loose files in W (`dl/`, `probe.py`, `look1.py`, `look2.py`, `var.py`, `dbg.py`, `txt.py`).
