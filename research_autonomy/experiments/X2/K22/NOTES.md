# K22: choices written before any score (2026-12-23)
Rules: `AMENDMENT_1.md` here; the older text is in `context/driver/X2_ideas.md`. Nothing is changed. Code: `code/x2_places.py`. Views, features, heads, spread, share and draws come from `code/x1_trunk.py` (K3), the ensemble's error from `code/predict.py` and `code/b_panel.py`, all by import and unchanged.
K3 ended NOT READ for both trunks (D63), so K22 runs for SigLIP 2 and V-JEPA 2. This is one scoring run, logged as the second look at X1.9.
Where the text was open I took the simplest reading. Nothing below was chosen by looking at a head's error on a scored place.

## Words
p = head's ln depth, t = true ln depth, x = p - t (the head's error), E = the ensemble's error. "Control" = the head on DINOv2, "trunk" = the head on SigLIP 2 or V-JEPA 2. "Part" = landmark, video, indoor, nature.

## Open choices: data
| Point | Choice |
|---|---|
| "C1's `train` places" | roles as `train_c1.load()` gives them, on K3's list of eight folders. The script stops unless K3's list of views equals that list again |
| "Any MegaDepth frame, also removed ones" | any row of C1's index (kept or removed, both crops) whose id starts with `amd_` |
| Which photo | among K3's views of the place (v0, al < .25, abs(e) < 1): lowest sha256 of `x1:<id>` |
| Fold | sha256 of `k22:<scene>` read as a whole number, modulo 5 |
| Held-out place | leaves by its `scene` name. The script also stops if a source folder (video or reconstruction) of a scored photo is left in the training part under another name |
| Stop sites | the same 165 in every fold, as in K3. They choose the step and are never scored |
| "No gate or stop site is read" | no gate site is opened anywhere. Stop sites are used by the heads only, to choose the step, because the amendment keeps K3's settings. The four ensemble members never see a stop site |
| True ln depth t | MoGe-2's median ln depth minus its stored error, as in K3 (also the heads' training target) |
| Views removed by the filter | v0 rows with al >= .25 or abs(e) >= 1 at scored places. Places that lost every view are counted apart |

## Open choices: ensemble
| Point | Choice |
|---|---|
| Members | `metricanything_pointmap`, `foundationgeo`, `unidepth_v2`, `unik3d`; regime U; `--maps --mapsize=384`, the settings of Block B's panel |
| Picture | the crop of K3's `frame()` from the source frame, not the stored 700 px picture |
| E | `b_panel.py pack` is run as it is on these photos and gives `e_ens` |
| K in the panel file | made from the stored angle. Regime U does not use it |
| A failed prediction | stops the run |
| UniDepthV2's rounding fault | repaired for the 4 photos it hits, see below |

**A fault in UniDepthV2's published code, found by a crash, before any score.** `get_paddings` computes the width as int(H x (W/H)). For some sizes this comes out one pixel short (956 x 1024 gives 1023), and the model then returns a map that is one pixel wide. `predict.py` stretches it to the full picture and scores it without a warning; only the saved map gives it away.
- Here it hits 4 of 1,258 photos, all MetricScenes (765 x 1024 twice, 809 x 1024, 956 x 1024).
- Repair, in `x2_places.py` only: no padding when the aspect ratio is inside the model's own limits (.5 to 2.5). The same authors' later UniK3D code does exactly this. For every other size the function gives the same answer as before.
- `ens` now stops at any map whose shape does not fit its photo, and predicts such photos again. Two of the four had already been run with the fault and passed silently, a third broke the run; all were redone. `models.py` and `predict.py` are unchanged.
- Block B's dev half (330 photos, K3) has no such size. **Other panels scored with `unidepth_v2` were not checked.** Test: .5 <= W/H <= 2.5 and int(H*(W/H)) != W, in Python. About 5% of random sizes are hit.

## Open choices: statistics
| Point | Choice |
|---|---|
| Weights | one photo per place, places equal within a family |
| Spread | sd of x around the family mean (MetricScenes as one family, PanoInfinigen as one) |
| Fit 2 | p = one intercept per part + a t + a2 t^2 + a3 t^3 + b E. Share = b / (a of fit 1). t is centred first, which does not change b |
| Draws | 2,000 draws of places within a family (not within a part), the same draws for all heads |
| Part "alone" | fit 1 on the photos of that part only, with that part's own a |
| Marks on a share (readable, room) | must hold in both fits |
| Marks on a drop | must hold in both fits and against both controls: four values each time. "Upper end below .20" also means all four |
| "Both parts above 0" | against both controls |
| PanoInfinigen "does not reach" | it reaches the drop only if all four values and both spread ratios do |
| Spread ratios | point values, as in K3 |
| Rounding | marks are applied to values with 4 decimals, as in K3 |
| PASS and KILL at once | cannot happen in practice; the script would say NOT RESOLVED |
| Second trunk that passes | "qualifies, but one prototype at most". The first is the one with the larger fit 1 drop against the 518 px control on MetricScenes |

Two consequences of "all four" to keep in mind: it makes PASS and KILL harder, and it also makes PanoInfinigen's block of a PASS harder.

## Guards
- `score` is the only step that puts heads and ensemble side by side. It needs the word `reviewed`, stops if the result file exists, and stops at any missing or shifted prediction, missing ensemble error, wrong count, or scored place in the `learned` list saved with the heads.
- No other step prints a share, a drop, a spread, a correlation, or an error at a scored place. The heads' logs show the training loss and the stop-site error only.
- K3's saved heads are not read. All 150 heads are trained again.

## Self test (`python x2_places.py selftest`, made-up data, 42 s on the Mac, all as expected)
- True drop in both families: PASS. No drop: KILL. Control too noisy, or MoGe-2's share 0: NOT READ.
- PanoInfinigen readable, with room, no drop: blocks a PASS. Not readable, or without room: does not. PanoInfinigen shows the drop: blocks a KILL. Not readable: does not.
- Also NOT RESOLVED, each for its own reason: no room; drop in the video part only; trunk 1.7 times noisier; drop against one control only; drop in fit 1 only, caused by an offset between the parts.
- Every mark at its limit; two passes give one prototype; both fits against plain least squares; fit 1 against K3's `share`.
- Leaks stop the run: a held-out place under another name part, a source folder under a new scene name, a gate site, a scored stop site. Heads err by .75 at places they never saw and by .01 when they had seen them.
- `score` refuses a missing file, a shifted file, a leaked place, a missing ensemble error, and a second run.

## Checks on the cluster, before any score
- **Counts are those of the amendment:** MetricScenes 566 (119 landmark, 442 video, 5 with both), PanoInfinigen 692 (422 indoor, 270 nature). A separate plain recount gave the same photo and fold for all 1,258 places, none with a MegaDepth row.
- **K3's list of views equals `train_c1.load()` again:** 17,584 views, no gate site.
- **K3's stored features are used,** all six sets, 17,584 rows each. 32 scored photos were run again: features and MoGe-2 errors identical (difference 0). Largest difference between the stored and the repeated MoGe-2 error over the 1,258 photos: .00001.

| Part | Photos | Full views | Removed by the filter | Places lost whole (their views) | Photos per fold |
|---|---:|---:|---:|---:|---|
| landmark | 121 | 992 | 75 | 3 (15) | 28, 18, 16, 30, 29 |
| video | 445 | 4,648 | 202 | 6 (18) | 90, 87, 90, 89, 89 |
| indoor | 422 | 1,994 | 40 | 3 (4) | 95, 91, 66, 92, 78 |
| nature | 270 | 822 | 201 | 36 (79) | 56, 41, 51, 70, 52 |

| Fold | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Scored photos | 269 | 237 | 223 | 281 | 248 |
| Training views | 15,154 | 15,197 | 15,388 | 15,050 | 13,548 |

Every fold keeps the same 1,129 stop views (165 sites).

**Fold 0, stop sites, mean error in ln metres** (constant .873): DINOv2 .179, at 378 px .190, at 224 px .197, SigLIP 2 .199, V-JEPA 2 .236, MoGe-2 .139. These are not spreads at scored places.

## Time
One fold took 11.2 minutes for all six feature sets on one A4500 (112 s a set); the projection from it was 1.4 to 1.5 GPU hours. **Used: 1.36 GPU hours**, limit 2.5: heads .88, ensemble .47 with two breaks at the UniDepthV2 fault, repeat check .02.

## State: only the score is left (2026-12-23 15:05 EST)
- `check` says: 1,258 places, 150 heads, none has seen the places it is asked about. No member failed on any photo; the fewest known pixels in a photo are 4,490.
- Every ensemble map was compared with its own row: right shape in all four members. The median ln depth of map and row agree, except in a few photos whose depth has two peaks, where the median jumps between them (largest .42 for UniDepthV2 and .58 for UniK3D, both on one photo where the depth jumps between two surfaces).
- The score command was rehearsed on the real place list with **random numbers** in place of heads and ensemble errors: runs through in 3.5 s with .7 GB, refuses a second run and a missing `reviewed`. The rehearsal files are deleted.
- No share, drop, spread, correlation or verdict on real numbers has been computed or printed.
- The heads were trained with earlier copies of `x2_places.py`; `places`, `heads` and all statistics have not changed since. Later edits touch `ens`, `member`, `unpad` and one line of the self test.

## Commands
On ilab1, in `$VO/code/ra`, with W=/freespace/local/$USER/x2/K22 and O=../../results/x2/K22. GPU steps go through `sbatch --parsable -w ilab1 --mem=40G -t 01:30:00 -J x2_k22 gpu.sbatch ...`.
1. `python x2_places.py places /freespace/local/$USER/x1/K3/full $W $O` (CPU, 25 s)
2. `python x2_places.py feats $W $O` (GPU, 1 min, 3.5 GB on the card)
3. `python x2_places.py ens $W $O` (GPU, about 27 min)
4. `python x2_places.py heads $W $O 0`, then `1,2` and `3,4` (GPU, 11 min a fold)
5. `python x2_places.py check $O` (CPU, seconds): is everything there? Counts only
6. **The one look, by the lead, after the code is committed:** `python x2_places.py score $O $O/k22.json reviewed` (CPU, 4 s, .7 GB)

A stopped job can be started again: finished predictions and finished heads are skipped.

## From the lead, 14:32 EST: job 2101515 (`ens`) failed, nothing was scored
- **Where:** UniDepthV2, photo 110 of 1,258 (`ms_347/000042`, 956 x 1024), while the small depth map was being saved: `cv2.resize` got an empty target size. MetricAnything and FoundationGeo are complete (1,258 rows and maps each, none failed).
- **Checked:** no photo in the list gives an empty size by its own height and width, and the same call with 956 x 1024 ran 3,000 times on the CPU without a failure. So the photo's size is not the cause. Open: did the model return a map of another shape for this photo? (`score` resizes such a map silently, the saving step does not.) Print the shape first.
- **Trap at the restart:** the row of this photo is already in `members/unidepth_v2.jsonl`, but its map was never saved. `predict.py` skips photos that have a row, so the map would stay missing. Remove that one row first, or start this model again.
- **Rules:** no photo may be dropped, and `predict.py` is not changed (other tests use it). If a map really has another shape, write down for how many photos and models this holds, because the row's error was then computed on a resized map.
- No error value was read for this note.

## Rule for a photo that a model cannot predict (lead, 14:39 EST, before any score; replaces "no photo may be dropped" above)
The amendment has no rule for this case. It is fixed now, while no score exists:
1. **Find the cause first and repeat the photo** with the same settings. If the repeat gives a map, that map is used.
2. **A usable map of another shape** is resized with nearest neighbour to the photo's size, as `score` in `predict.py` already does. Print for how many photos and models this happens.
3. **No usable map after the repeat** (empty, or under 50 valid pixels against the truth): the place is left out for ALL heads, controls and the ensemble alike. Never an average of three members. Print the number by family and part.
4. **More than 1% of the places of a family left out:** stop, no score before a written ruling. The mark "at least 250 places" stays.

## From the lead, 14:50 EST: job 2102474 stopped at the new shape check, nothing was scored
Two maps of UniDepthV2 are left over from the first run, before the repair: `ms_257/000144` and `ms_315/000388` (765 x 1024), stored as 384 x 1. Remove these two rows and maps and predict them again with the repair. All other 3,772 maps of the three finished members have the expected shape (own count). No error was read.

## From the lead, 14:57 EST: one question for the builder and the reviewer (job 2102822, nothing scored)
"Map against row, median ln depth" differs by up to .58 for UniK3D and .42 for UniDepthV2 (`ms_074/000109`, 766 x 1024). Say how many photos differ by more than .05 and why (two depth layers with the median between them, or a map and a row from different runs). If a map and its row are not from the same prediction, redo that photo. Look at depth maps only, not at any error of a head.

## Added by the lead, 15:18 EST, before the score
Reviewer's GPU job 2103322: .09 GPU hours. Total about 1.45 (limit 2.5).
