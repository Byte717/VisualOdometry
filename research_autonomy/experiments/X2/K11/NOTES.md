# K11 (X2.2): choices written before scoring
State 2026-12-23, 14:57 EST. **Not scored.** Script `code/x2_pano.py`. The marks in `AMENDMENT_1.md` are unchanged.

## Run stage: what was changed after the review (13:12 EST, 2026-12-23; before any list, photo or score)
All five blocking points were confirmed by reading the code, and fixed in `code/x2_pano.py`. The marks, the list rules and the method are unchanged. The changed code passed the whole self test at 13:59.

| Review point | Change |
|---|---|
| 1. Build not finished | Done in the order of the amendment: self test, lists, dry run, freeze, run |
| 2. An outage counted as "not placed" | After the last retry the run stops and writes no row; a restart repeats the track. Only 403/404/410 on a photo, or 404/410 on the track's list, mean "gone". If IGN lists photos and none agrees with the dump, the run stops. Every row records photos gone and photos unmatched |
| 3. A crash counted as "not placed" | A track process that ends with an error is tried once more, then the run stops without a row. A broken picture file is one missing photo |
| 4. Whole-second time stamps | See the reading below. The share of pairs without a time gap is written per group into `counts.json` |
| 5. Dump reader against ruling 2 | One connection; hard stop at 5.0 GB, tested before every request, with broken requests counted; any answer other than "partial content" stops the run before the body is read; three slow blocks in a row stop it; each block is saved, read back and compared before the next one is read |
| Smaller points | `freeze` needs a complete dry run at the chosen settings; missing file sizes count as the median of the list; the 25 GB limit also holds for the bytes really fetched; a camera without a name is not a camera model; `score` checks the list's checksum; a view without ensemble depth at half its points stops the scoring; old result files of a track are removed before it starts; the self test now runs the scoring of a view on made-up members and tries failing servers |

**Deviation (ruling 2, D35).** The dump is read a second time, because the first pass 2 was lost before it was saved. Total traffic is limited to 5.0 GB from the start, the lost pass included, instead of 3 GB. The columns the method uses stay under 3 GB. This is a lost pass, not a change of method. There is no third try.

**Two readings added now**
- *Speed with equal time stamps.* Photos of a track with the same time stamp count as the first of them; speed is distance / time between what is left. Without equal stamps this is the text of the amendment word for word. With whole-second stamps and two photos a second, the text alone would read half the true speed and put cars among the bikes. The count of tracks that change group by this is written into `counts.json`. The reviewer proposed this reading; the lead has not ruled on it.
- *COLMAP itself crashes twice on the same photos.* The run stops. If the error lies in COLMAP and not in our code or the machine, the track is named by hand in the `run` command and counts as not placed. Any such track will be reported.

## Where it stands (14:57 EST; still no score)
| Step | State |
|---|---|
| Self test, whole, on the changed script | **passed** 13:59 (13:52 run: one wrong expectation in the test itself, corrected; the chain part passed both times) |
| Reviewer's independent check of the scale fit | passed: label error sd .0165 (closed form .0168), half the halves gap .0230 (.0225) |
| Dump, pass 2 and 3 | done, every block saved and checked. **Total traffic 4.783 GB** of 5.0, lost pass included |
| Track lists | written 14:19, before any photo |
| Dry run, freeze | done 14:49 |
| Foot run (labels, no scale printed) | started 14:57 |

**Why the first pass 2 was lost, and why it nearly happened again.** The site ends all processes of a user when his last login on a machine closes, unless its own tool `keep-job N` was called. Our calls are short logins, so any gap between them ends background work without a message; the memory counters are reset with it. At 14:04 this ended my merge step. Nothing was lost, since the blocks were on disk. All later steps use `keep-job`. **Every background job of this project on ilab2 to ilab4 outside Slurm needs it.**

## Counts (dump of 20 December 2026; no photo)
| | Foot | Bike | Faster (not used) |
|---|---|---|---|
| Tracks with 60 photos or more | 2,188 | 23,170 | 15,258 |
| of these, tracks that qualify | **1,782** | **21,960** | 15,214 |
| their contributors | **108** | **208** | 165 |
| their camera models | 24 | 32 | 28 |
| Photo pairs without a time gap | 5.0% | 6.7% | 2.5% |
| **On the list:** tracks | 60 | 60 | - |
| contributors | 40 | 42 | - |
| named camera models | 9 | 14 | - |
| photos | 4,516 | 3,859 | - |
| size | 23.8 GB | 15.3 GB | - |
| Long enough to be run | yes | yes | - |

- No track had to be dropped for size. Left out before: 25 mixed tracks, 10 without position or time, 3 that are not 2:1.
- The reading for equal time stamps changes the group of 242 of about 40,600 tracks.
- 56% of the tracks carry whole-second stamps only; the usual gap there is 1 to 2 s, so few speeds suffer.
- Outside both lists: 156 contributors. The dry run uses the first five by hash (3 foot, 2 bike).
- On the foot list 37 of 60 tracks come from one camera model ("max"); 4 tracks have no camera name.

## Dry run (5 tracks, contributors on neither list; only photos placed and time were looked at)
- The dump's clock and IGN's photo list agree: 60 of 60 photos found on each track, none gone.
- **Found on the way:** COLMAP shrinks pictures to 3,200 px by itself, so a "3,840 px" run was really 3,200 px. The script now hands its own picture size to COLMAP. At 2,880 px nothing changes.
- **Rule for the choice, written at 14:35 before the last setting was run:** the setting that places most photos over the five tracks; if equal, the smaller one. At most three settings.

| Picture width / window | Photos placed, five tracks | Time per track |
|---|---|---|
| **2,880 px / 8 (chosen)** | 60, 60, 12, 60, 60 of 60 | 50 to 65 s |
| 3,200 px / 16 (asked for as 3,840) | 60, 60, 12, 60, 60 | 55 to 88 s |
| 4,800 px / 16 | 60, 60, 12, then stopped: it could only tie | 116 to 159 s |

**Frozen 14:49 EST:** `code/x2_pano.py` md5 `b84c6bcd6cca11bbe51f1873226a3950`, sha256 `ff8b035c...`, both lists by checksum (`frozen.json` on the cluster). The whole self test passed on this exact file.

**Looked at after the freeze, dry tracks only, nothing changed because of it**
- The cut views of the two placed foot tracks are level and look like ordinary photos.
- Neither bike track has a valid view. This is not a fault of the code. In one the photos are 39 m apart, so nothing seen in three photos is within 50 m. In the other (10 m apart, bushes and a canal) only **clouds and the far skyline** match from photo to photo. COLMAP still "places" 60 of 60 photos, on moving clouds. So "placed" alone does not mean a good reconstruction; the rules for "usable" have to catch it.
- I left the script as frozen. Changing the mask or the number of features now would be tuning on what I saw.

## The 3 GB limit (text of the build stage, before ruling 2)
- Read so far: 6.5 MB (file layout) + 240.6 MB (pass 1) + 6.5 MB (layout again) + **at most 2,219 MB (pass 2, crashed)** = at most **2.47 GB of 3 GB**.
- Pass 2 stopped without an error message after at least 1.99 GB of 2.21 GB. Cause unknown; the machine's memory counters show no memory kill. I had not saved it block by block. That was my mistake.
- A complete pass 2 needs 2.21 GB again, the photo sizes about .1 GB. Total traffic would be about 4.8 GB. The columns the method uses are about 2.6 GB.
- The reader now saves each block and its byte count, and goes on where it stopped. It refused to pass 3 GB until ruling 2; the limit is now 5.0 GB in all.
- There is no honest way round it: "the first 60 by hash, at most 2 per contributor" needs speed and extent of all tracks, because any unread track could stand higher on the list.

## Source
- Photos: `panoramax.ign.fr`, Licence Ouverte 2.0 (`etalab-2.0`), credit "IGN / Panoramax". Its terms (8 April 2025) say that anyone without an account may view, download and use the photos under that licence. The site has no robots file (the address returns the site's start page).
- The pictures lie on IGN's public storage at a hosting company; the photo list of a track gives the address. The robots address there answers "access denied" (403).
- Dump: `api.panoramax.xyz`, file of 20 December 2026, 27.1 GB, 126.7 million photos. Its robots file shuts out two other companies' crawlers, not us. Its documentation recommends reading parts of the file from afar.
- The OSM-France server was asked for its robots file only. It names AI agents, so nothing else was or will be read there.
- Requests go out as "research-client". Contributor ids are turned into hashes while reading; the column with names is never read.

## Open points and the reading chosen
| Open in the text | Choice |
|---|---|
| Track | One Panoramax collection. All its photos must be 360°, 5,300 px wide or more, and from one contributor |
| Full sphere | Pictures must be 2:1 within 1%. Others cannot be full spheres and are left out and counted |
| Order of photos | Capture time, then place in the dump |
| Speed that decides the group | Median over the **whole track**, not over the section |
| Section start "by hash" | sha256 of `x2:k11:start:<track id>`, among all starts from which some length of 60 to 120 qualifies. Then the shortest length |
| 50 m root mean square | East-north distance from the section's mean position |
| Camera models | Names cleaned of maker and firmware text, so that one camera under two spellings counts once |
| Dry-run tracks | By the same hash order, one per contributor, contributors on neither list (before the size rule); 3 foot and 2 bike if there are enough |
| Photo ids | From the chosen track's own photo list at IGN, matched to the dump by place (under .000002°) and time (under 1 s). No search call. A photo that is gone counts as not placed |
| "Within 60 minutes" | Clock time for reading, features, matching and mapping with 16 threads, without the download |
| Pairs to match | Every photo with the next WIN, plus up to 4 photos within 15 m by GPS, to close loops |
| Mask | Everything more than 40° below the horizon |
| Fit of S | GPS as (east, north, 0) on the reconstructed 3D positions, all three rotations free. So no guess about "up" enters the scale. A walk with real climbs reads slightly short: about -.5% on an even 10% slope |
| Halves | First half = place in the section below n/2. Only placed photos are used, at their own place |
| "Level" view | Up = mean of the photos' own up directions in the reconstruction |
| Two photos | The first two by hash among the **placed** photos of the middle third. If one of them has no valid view in 8 tries, the track is not usable; no third photo is tried |
| Points in view | Only points that this photo itself observes, so that nothing hidden counts. Depth is along the view's axis, and 1 to 50 m is read on that depth |
| 4 of 9 cells | At least one valid point in the cell |
| Ensemble | Mean ln depth of the four members, no intrinsics given (regime U), full 880 x 660 maps |
| mean abs e and sd(e) | Over both views of every usable track; each track has two, so tracks count equally |
| Failed download | *Replaced in the run stage:* an outage stops the run; only photos that are really gone count against a track |

## Self test (cluster, made-up data with known answers)
| Case | Result | Wanted |
|---|---|---|
| Degrees to metres at 47° north | ln length ratio -.0000004 | 0 (Web Mercator gives +.383) |
| 200 street tracks, 3 m fading noise | mean label error **-.0003**, sd .023 | within .01 |
| 200 straight tracks, 3 m fading noise | mean label error **-.0014**, sd .016 | within .01 |
| The same with path length instead of the fit | mean +.022 and +.021 | wrong, as the amendment says |
| Odd against even points, half the gap | sd .0008 and .0006 | blind to the error, as the amendment says |
| Good labels, ensemble spread .15, 100 draws | 95 PASS, 5 not resolved | PASS |
| Nothing to learn (spread .04) | 100 KILLED | KILLED |
| 20% placed | 99 KILLED | KILLED |
| Labels spoiled by 10 m noise | 0 PASS, 46 KILLED | not PASS |
| One constant error of .15 in all labels | 0 PASS | not PASS |
| Walk back and forth over 40 m | no section found | none |

**Whole chain on a rendered street** (60 panoramas, 177 m with one corner, photos tilted by some degrees, a carrier painted in, exact GPS): all 60 photos placed in 59 s at 2,880 px and a window of 8. ln(S x depth / true depth): median .0007 and .0000 in the two views. The cut views match directly traced pictures (r .999) and are level within .25°. This checks the conventions, not how hard real streets are.
