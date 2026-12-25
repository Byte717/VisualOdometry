> **STOPPED BY THE OWNER, 2026-12-24 (D131). NEVER REGISTERED, NEVER RUN.** The published laser depth of both sets does not lie exactly on the photos (dry run, D112, D117); a repair of our own was planned and halted before any new scene (D129, D130). No depth model has seen the two sets. The text below is the plan as it stood; it is kept unchanged as a record.
> **DRAFT, NOT REGISTERED.** Written by the independent judge, filed by the lead 2026-12-23 12:47 EST. No depth model may see a fresh photo before every SLOT is filled and the word "REGISTERED" with a date stands here in a commit of its own.
> **Lead's choice (D46):** this text is the plan. The driver's second form (`context/driver/X6_ideas.md`, 2.3) is not used: its bar was .10, and two lines cannot carry its sentence about further lines. Claim 2 is not registered. Its numbers are printed without a mark (section 9a).
> **Lines, confirmed by the last judge on ancestry, not on results:** see section 2.
> **Changed 13:21 EST by the last judge's exact text (D56):** sections 1, 2, 3, 6, 7, 8, 9, 9a, 11. Section 5 follows its own judges (13:31 EST, D59, `RULER_SCENES_RULING.md`; open words settled 15:05 EST, D84, `RULER_READINGS_FINAL.md`). Wanderland photo sizes, ruler list and levelling: 15:09 EST, D85, `PHOTO_SIZES_FINAL.md`. Nothing has been measured, no model has seen a fresh photo.
> **Changed 19:07 EST by the lead after two reviews of the code (D97, D99); no mark moved, one limit added, one easing named (section 11):** settings named (section 2), missing scored places (3), the photo's time (4), places for two hashes (5), a wrong or empty map (7), rows named (9), limits (11). Nothing has been measured on a fresh photo.
> **Lead's rule, set before any τ is known (D56):** if τ_total is above .025 in either set, there is no run, and the lead asks the owner before anything else. The run uses up both fresh sets.

# Claim 1: size errors shared by two model lines

Fill every SLOT and commit this text before any depth model sees a fresh photo. Then it is frozen.

## 1. Question and claim
Do two model lines misjudge size at the same places, in the same direction, and what does that cost averaging?

**Claim:** "With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) share part of their size errors from place to place, in sign and size, on two laser-measured sets that the model papers we could read do not name. The root mean square error of their average therefore lies only __ to __% (Wanderland) and __ to __% (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean."

The *pooled error* is √((mean a² + mean b²)/2). It is not the error of either line. The claim does not say that averaging beats the better line; on the ten exposed sets it did so on one (section 9 prints both comparisons).

The claim has two halves. **Half 1:** the errors rise and fall together from place to place (M1, M2). **Half 2:** averaging therefore gains less (M3). Half 1 can be true and half 2 false, when the set averages of the lines point in opposite directions. Exposed KITTI looks like this. The claim needs both halves.

We claim no cause: all four models in the marks start from DINO image encoders (DINOv2) and share public training data. We do not write "same mistakes", "today's best models", "stops" or "ceiling".

## 2. Models
A line is a set of models that share a depth model's weights or a maker. A shared image encoder does not count.
- **MoGe line:** MoGe-2, MetricAnything (point map; its weights start from MoGe-2).
- **Uni line:** UniDepthV2-L, UniK3D-L (same makers).
- **Apart, in no mark:** FoundationGeo-1.1. It starts from DINOv3, not from MoGe, but uses MoGe's decoder, losses and camera solver. DIMED (2611.20518) counts it in the MoGe family.

Each model gets only the photo, with the settings of `code/models.py` (pinned by its hash). They are not all the makers' defaults: UniDepthV2 and UniK3D run at `resolution_level = 9`, the highest; MoGe-2, MetricAnything and FoundationGeo run in full precision and without their own mask (`use_fp16=False`, `apply_mask=False`). Our own runs on exposed sets had the same settings (D97). A padding fault in UniDepthV2's code is repaired (D79). A line's error is the mean of its two models' errors. Nothing is fitted. Checkpoints and code of all five: SLOT (hashes).

## 3. Sets and units

| Primary set | One value per | Drawn for intervals | Minimum of drawn units |
|---|---|---|---|
| Wanderland, 166 picked scenes (169 without group g008, D49, and without two scenes tagged `pose_scale`) | 60-minute capture group; scenes averaged first | group, 104 | 60 |
| MAN TruckScenes, not motorway | place, over 1 km apart, 75 (78 without the three whose files a format check had read, D57) | 5 × 5 km map cell (UTM, grid from 0), 55 | 30 |

A place that loses all its photos through the truth rules of section 4 leaves the list before registration, before any model runs. Then places, groups and map cells are counted again. A scored place whose files are all missing for a reason of section 5 leaves the list at the same time, and these are counted before registration. If more than 5% of a set's units are lost this way (over 3 of 75 places, over 5 of 104 groups), nothing is registered and the owner is asked.

Below a minimum the test is not run. Nothing is pooled. A third set may join only before registration, under decision D41 and with its own ruler bound; it must then pass too.

## 4. Photos and truth
- **Photo:** centre cut, 65° wide, 4:3, not enlarged.
- **Wanderland:** three photos per scene, cut from the raw fisheye files as stored, with their lens terms. The makers store them in three sizes: the 65° cut is about 1516, 760 or 380 pixels wide (45, 71 and 50 scored scenes, counted again after the truth rules). No photo is enlarged or reduced to match another, and no scene is left out for its size. The lens centre c goes to the stored size as s·(c + .5) − .5, where s is stored width / 3040. The makers' straightened versions of the same photos are reported only (D55). One fixed detector masks people and vehicles (Grounding DINO base, revision 12bdfa31, box threshold .25, text threshold .20, then SAM 2.1 large, revision 665f8e2a; words: person, bicycle, motorcycle, car, bus, truck). It gets every 65° cut reduced to 380 pixels wide, and its mask is enlarged to the cut.
- **Which three photos:** the first, the middle and the last whole left-camera photo in the first 30 MB of the makers' archive of straightened photos (`wander_fetch.py`), for scored and ruler scenes alike. They lie close together: a median of 33 seconds from first to last.
- **Makers' warning:** scenes tagged `pose_scale` in the public scene list (v1.3) are in neither list, scored or ruler. The makers do not explain the tag.
- **Trucks:** the two front cameras at the picked key frame. Truth comes only from the laser in the same corner module. Each point is moved by its own time stamp to the time of the photo's middle row; the photo's own time stamp is taken as that time. Cabin and trailer are masked. The detector also finds people and vehicles in truck photos. There it serves only the fit of section 5 (b); truth cells on vehicles stay.
- **Range:** 0.5 to 30 m on foot, 2 to 80 m on trucks, minus bands cut in section 5.
- **Pixels:** a grid of 48 × 36 cells. In each cell the laser point nearest to the camera counts; the prediction is read at its pixel. A photo needs truth in 10% of its 1,728 cells, over the full range and again over the bands left after section 5. This holds for scored, ruler and motorway photos. Wanderland scenes with points over 50 mm apart (median) are dropped. This is asked once per kind of cut, over the full range, after the see-through rule and before any band is cut.
- **See-through:** the strict filter of section 5 (a) is run on every photo: scored, ruler and motorway. If it changes or empties half or more of a photo's truth cells, the photo has no truth. If it does so in one distance band, the photo has no truth in that band. This is done once, over the full range, before the 10% rule and before any band is cut. It uses the laser only. The photos, bands and places lost this way are printed for each set, scored and ruler apart. The claim does not cover places seen mostly through plants or fences, and the paper gives their number.
- **Error:** e = median over cells of ln(predicted / true depth along the camera axis), then the mean over a place's photos.

Photo lists, masks and counts are committed first and never changed.

## 5. Ruler error
A wrong ruler moves all models together and looks like a shared mistake. We measure it without depth models on scenes that are never scored; their places are often scored ones. Only part (a), which needs nothing but the laser, is also read from the scored photos. There it can only raise τ.
- **Trucks:** all 125 unpicked non-motorway scenes, 26 places.
- **Wanderland:** 50 scenes in 31 capture groups (`groups/wanderland_ruler50.json`). These are the 40 of `groups/wanderland_ruler40.json` without the two tagged `pose_scale`, plus 12 scenes added by one rule, applied once: where a lens set's share of the ruler groups is under half its share of the scored groups, all its unpicked v1 scenes join. Only lens set 1191.57 has any left. All 31 groups count equally. Nine hold this lens set (29%, against 27% of the scored groups).
- **What the ruler on foot cannot see:** a wrong scale. If cloud and camera path are both 3% too long, parts (a) and (b) give the same values as for a right scan. No second laser exists on foot.
- **Gap that stays:** the 14 quarter-size scored scenes of lens set 1189.72 (10 groups) have no ruler scene of that size. This scanner is measured on half-size and full-size photos only.

Per scene (median over cells, mean over photos), take the change of ln depth when
- (a) a stricter see-through filter is used. f is the share of a photo's truth cells for which this filter picks any other point, however near, or none. Counted is .10 · z(.5/(1 − f)), with z the point of the bell curve: how far these cells could pull the median away from the other cells, if all of them lay on the same side and the other cells scatter by 10%. 3% gives .004, 13% gives .019. Cells are counted at their distance before this filter, so an emptied cell stays in its band. The see-through rule of section 4 keeps f under one half, so there is always a limit. No cap is used, and no photo is left out here that would be scored;
- (b) the cloud is shifted, turned and timed to fit photo edges best. Edges on or beside people and vehicles are left out of the fit in both sets, because these may have moved between laser and photo;
- (c) trucks only: roof lasers replace the side laser, up to 40 m. They are rated 35 m on dark surfaces. Over the whole range this is read in two ways: from the roof cells up to 40 m only, and with every truth cell from 40 to 80 m added at the photo's 20 to 40 m value. τ is computed with each, and the larger one counts. A photo with 20 or more truth cells beyond 40 m but no 20 to 40 m value has no (c) in the second reading. The band 40 to 80 m alone takes the 20 to 40 m value, also when the band 20 to 40 m is cut. The paper says that no second laser checks the truth there.

**Cells and masks:** a photo's median, over the whole range or in a band, needs at least 20 cells; for (a) they are counted before the strict filter. Ruler photos get the same masks as scored photos; without masks nothing is measured.

**Value:** per part, average the squares inside a place (or group), then over places, all equal. Add the parts, take the root. For τ_place, first subtract the average over places of (b) and of (c). Nothing is subtracted from (a). Its cells can pull the median down at one place, because their truth is too far, and up at another, where a model looks through as well. So (a) itself is the widest spread it can cause, measured against the cells that both filters trust. All averages are taken again in every redraw.

**τ** is the larger of two upper 95% bounds; n is the smallest number of places (groups) behind any part.
1. value²/q · n/(n−1); q is the 5% point of the value in 2,000 redraws of whole places (drawn as multinomial counts), with seed 0 of numpy's `default_rng` and the places in order of name. No other seed is tried. All places with a value for at least one part, in the band or range in question, are redrawn together; each part uses the places that have it.
2. value · √(n/k); k is the 5% point of chi-square with n (τ_total) or n−1 (τ_place) degrees of freedom. For n=26: 1.30 and 1.33. For n=31: 1.27 and 1.30 (rounded up).

The limits .03 and .025 are compared with unrounded numbers; exactly at the limit passes. A bound that cannot be read (no data, no limit, or a value of exactly 0) counts as not passed.

**Bands:** on foot .5, 1, 2, 4, 8, 16, 30 m; trucks 2, 5, 10, 20, 40, 80 m; the lower edge belongs to the band. Bands with τ_place above .03, with a bound that cannot be read, or with n under 10 are cut once, before registration: SLOT. Then τ is computed on the rest, from photos that still have truth in 10% of their cells. If any band is cut, the claim and the abstract name the distances that are left.

**(a) at the scored places:** the mean square of (a) is also computed over the scored photos and the bands left, scenes averaged first and places equal. If it is larger than at the ruler places, the difference is added to τ_total² and to τ_place². It is never subtracted, never fills a gap in n and never decides which band is cut. The motorway rows do the same with the scored motorway photos.

- **τ_total:** SLOT (Wanderland), SLOT (trucks).
- **τ_place:** SLOT, SLOT.

**No run** if, in either set,
- n is under 20 over the whole range, or again over the bands left;
- no band is left, or on trucks none under 40 m, because then no second laser checks the truth;
- the bands left hold less than half of the truth cells of the scored photos (share per photo, scenes averaged first, places equal);
- τ_total is above .025, or a bound cannot be read;
- too many scenes are missing (next paragraph).

Motorway scenes, scored places or other data may not fill a gap.

**Missing scenes.** A listed scene may be missing only for one of these reasons: a file cannot be read, also after it was fetched again once; the poses do not cover the laser sweep or have a hole over 50 ms; there is not exactly one key frame; the 65° cut leaves the photo; the photo's shape differs from the maker's table; the maker's tables hold no pose or lens for the photo. These limits are not changed. A crash of our own code is repaired and is no reason. The scenes are listed with file and message in `groups/ruler_missing.csv`, which is committed before τ is computed, even if it is empty. No scene is named afterwards. Photos of a named scene that can be measured still count. If more than 1 of the places of a set (26 on trucks, 31 on foot) loses all its scenes, or more than 5% of its counted scenes are missing (over 6 of 125, over 2 of 50), no τ is computed. Missing motorway scenes are listed and stop nothing. Scored scenes may be missing for the same reasons only.

**Printed beside, in no bound:** the 40 motorway places, with their measured value and their upper bounds τ_total and τ_place, by the same formulas, over the bands left; each part, area and band; (c) beyond 40 m with its share of cells; the three largest places; places without a value, with their speed; photos, bands and places lost to the see-through rule and to the 10% rule after the cut, by area; (a) over the scored places; Wanderland by stored size and by lens set; part (b) once more after the larger photos are reduced to the 380 × 285 cut; the change of truth if the lens centre were s·c; the two scenes tagged `pose_scale`, with the words "these values cannot show a scale error".

**Dry run,** on four scenes that are in no list: the three in `groups/truck_dropped.txt` and the one Wanderland scene marked as seen; nine photos in all. It prints only crashes, time, memory, sizes, file counts, and yes or no for:
- at least 10% of cells have truth;
- each part has 20 cells;
- before any fit, the laser's outlines lie on photo edges at least 1.1 times better at the given place than when the cloud is moved by 30 cm (left, right, up, down) or turned by 4° (both ways about each axis);
- trucks: the median change in (c) is under .10;
- Wanderland: the photo is upright within 20°.

The laser is drawn on these photos. Two readers, who do not see each other's answer, write right or wrong for each photo before any value is opened. No change, no share of changed cells, no fit value and no τ is printed or kept. If a check says no or a reader says wrong, the values of that photo may be opened to find the fault, and this is written down. If a reader says wrong and no fault is found, nothing is measured and the owner is asked. If only a check says no and no fault is found, this is written down and nothing is changed. After the dry run only a crash or a wrong assumption about files or geometry may be repaired, with a made-up test and a new review. No limit, filter width, band edge or rule may change. The four scenes never enter τ, a score or the paper's evidence.

**Order**
1. This text, the reviewed code, the scene lists, the name of the seen Wanderland scene, and the detector with version, threshold and classes are committed. Which Wanderland photo carries the marks is settled before this step.
2. The dry run.
3. Masks, cuts and full-range truth are made for ALL photos: scored, ruler, motorway, wide originals and straightened, with one version of `code/x6_truth.py`. No depth model runs. Only the code opens the scored files; nobody looks at a photo or a value. Only counts, names of lost photos and error messages are printed. A crash may be repaired, with a made-up test and a review; then all of this is made again.
4. The cells of (a), (b) and (c) are made for the ruler photos. Nobody opens them. The list of missing scenes and the SHA-256 of every mask, truth and cell file are committed.
5. τ is computed once. The output file has one fixed name and is committed whatever it says. The .025 rule is applied to τ_total after the bands are cut and after (a) of the scored places is added. There is no second round of cutting, and part (a) is not switched back.
6. The cut bands are taken out of the stored truth files, the 10% rule is asked again, and places, groups and map cells are counted again (section 3). `code/x6_truth.py` is not changed after τ. If it must be, there is no run before the owner has been asked.

**Hand-over.** The slots hold τ, the cut bands and the SHA-256 of the output file of `code/x6_tau.py`, `ruler_tau.json`: SLOT. SHA-256 of the photo table: SLOT. No model starts if one of the two is not in this text. `code/x6_score.py` stops if hash, verdict, any τ, the cut bands or the detector differ from that file, or if the scored photos were made with other cut bands or another version of `code/x6_truth.py` than the ruler photos.

## 6. Statistics
a and b are the two lines' errors at a place.
- **c** = 2·mean(ab) / (mean a² + mean b²). 0 means unrelated, 1 identical.
- **c_place:** the same after subtracting each line's set average.
- **Rank correlation** of a and b over places.
- **Gain** of averaging = 1 − √((1 + c)/2): how far the root mean square error of the average lies below the pooled error √((mean a² + mean b²)/2). In print it is called "cut", never "gain over a model". c = 0 gives 29%, .15 gives 24%, .50 gives 13%. A ruler error raises c and makes the gain look too small. So the gain is printed twice: from c, and from the smallest of the three values in M3.

Intervals: 95%, 2,000 draws of the units in section 3, seed 20261223 (fixed 15:12 EST, 2026-12-23, before any number; no other seed is tried). Corrections are recomputed in every draw. σ is the root mean square of the line errors, for c_place without set averages.

## 7. Marks, all needed in each primary set

| Mark | Lower bound ≥ .15 of | Guards against |
|---|---|---|
| **M1** shared place by place | (√c_place − τ_place/σ)², zero if negative | one common offset; ruler errors tied to model errors |
| **M2** not a few places | rank correlation | a few bad rulers |
| **M3** averaging gains less | all three: c − τ_total²/σ²; c after adding τ_total to every error; c after subtracting τ_total from every error | lines with opposite averages; a ruler that is off by the same amount everywhere |

**Photo size, Wanderland only.** One common offset can hide in the groups with poor photos as it can in a whole set. So every mark must hold twice: as measured, and after levelling. Levelling: in every draw, each line's mean error over the groups that have only quarter-size photos (SLOT, now 29) is set to its mean over all other groups. Refutation is read as measured, without levelling.

**PASS:** all three marks in both sets.

**REFUTED:** in either set, the upper bound of c_place (half 1) or of c (half 2), *without* ruler correction, is below .25. If a set holds all marks and is also refuted, refuted counts.

**Otherwise: not shown.** Without every τ there is no run. A set is not read if over 5% of its places lack a prediction from one of the four models in the marks. A cell missing in one of these four is dropped for all; then the 10% rule of section 4 is asked once more on the cells that are left (it can only lose a photo). FoundationGeo never removes a cell or a photo from the marks.

**A wrong or empty depth map** (wrong shape, or no usable value in the whole photo) halts the run. Nothing is scored and no error is looked at. The owner chooses once, for this and every later such map: the run ends without a result, or the photo is taken out, in that input only, for all models (for FoundationGeo alone if the map is its own). A place left without a photo counts as lacking a prediction (5% rule). The second way needs a reviewed code change and a new registration commit that changes only hashes and date; all predictions are then made again, unopened. This is the only exception to sections 4 and 10. No setting of a model is changed.

## 8. Split results

| Result | We may write |
|---|---|
| Both pass | the claim, naming both sets and cameras |
| One passes, the other is not shown or not read | that set's result, with the other outcome in the same sentence, and: "The claim needed both sets, so it is not shown." |
| Either refuted | first: "the general claim is refuted", with the half and the set. Then what held, for that set only |
| In a set, M1 and M2 hold, half 1 is not refuted, and M3 fails or c is refuted | **not a pass, even if it happens in both sets.** "The lines agree from place to place; their set averages are __ and __; the root mean square error of their average still lies __% below the pooled error" |
| In a set, only M3 holds, refuted or not | possibly one common offset on this camera |
| In Wanderland a mark that holds on all groups fails without the scenes stored at quarter size, or a half is refuted only without them | The result stays. Directly after it stands, word for word: "In Wanderland, without the scenes whose photos are stored at quarter size (__ of __ groups left), [M1, M2, M3] no longer holds [or: half 1 / half 2 is refuted]. Leaving out as many random groups instead does the same in __% of 1,000 tries." |
| Anything else | "not shown", with the numbers |
| A set is not read | "not judged, because __% of its places lacked a prediction". None of its numbers is printed |
| Run ended after a wrong or empty depth map | "not judged: a model gave no usable depth map for a photo". No score is printed |
| No run | the reason, one or more: a ruler bound above .025 or not readable; the ruler checked at fewer than 20 places; no distance band left, or on trucks none under 40 m; the distances left hold less than half of the truth; too many ruler scenes missing; over 5% of a set's places or groups lost through missing files; a set under its minimum of units. Nothing about what the test would have shown |

"The same" means all that is named. The seed is that of section 6. A mark that holds only without these scenes stands in the table of section 9 and nowhere else. The sentence is not printed if Wanderland is not read or there is no run.

**After the run nobody explains.** No reason is given for a failed or mixed result. Every row of section 9 goes into one table of the supplement, for both sets, whatever it shows. The wording for every outcome stands in `reports/PAPER_ENDINGS.md`; that file and the paper draft are frozen in the commit that registers this plan. A sentence about the test written later may stand in the results section only and begins with "Added after the result:".

## 9. Reported only
True camera given (beside the main result); each line's set average and the gap between them; the gain around the set averages, 1 − √((1 + c_place)/2); wide originals, with the τ of the 65° cut (say so if they change a mark); Wanderland without the scenes stored at quarter size (now 116 scenes, 75 groups), with the marks and the same τ; those scenes alone (now 50 scenes, 31 groups): c, c_place and set averages, no marks; the marks as measured, before levelling; the makers' straightened photos, all cut to 508 × 381, with the marks and the τ of the raw cut (say so if one changes); Wanderland with whole recording days drawn instead of groups (SLOT, now 54 blocks, joined under both readings of the clocks), same group values (say so if a mark changes); for both sets, the largest τ_total at which M3 would still hold and the largest τ_place at which M1 would still hold, in steps of .001 up to .10; FoundationGeo against each line, and inside the MoGe line; lines without MoGe-2; all ten model pairs; the average against each of the two lines alone, in root mean square, with intervals; gain over each single model; motorway (blocks of three neighbours, built from the westernmost free place on); indoor and outdoor (no list exists, so this row will read "not done"); distance; trucks without 40 to 80 m (say so if this changes a mark); split into set, place and photo. Motorway rows use the upper bounds τ_total and τ_place of the 40 motorway places (section 5), with the measured value and the number of places beside them. If a bound cannot be read, the motorway rows are not printed and the text says so; this never stops the run. A motorway bound above .025 stops nothing either, but the text says so beside the rows. None of these may replace the main result.

## 9a. Reported only: size gains beside two controls
**No mark, no pass, no refutation.** This was proposed as claim 2 and is not registered as a claim. It cannot change claim 1, and it cannot become a claim after the run.

**Question.** How much of a model's size gain over MoGe-2 is left (A) when MoGe-2 also gets one constant, and (B) when both models get the true camera?

**Fixed now**
- **Constant:** +.0407, added to MoGe-2's error e. It comes from C1's 165 stop sites. It is not fitted again, and no other constant is tried.
- **Models:** MetricAnything (point map), FoundationGeo-1.1, UniK3D-L, UniDepthV2-L, each against MoGe-2. Depth Pro 2 giant is left out: its weights need Apple's research licence, which has not been accepted.
- **Photos, cells, places, draws, seed:** as in claim 1.
- **Size error** = mean |e| per photo; photos equal in a scene, scenes in a place, places in a set.
- **Gain** = 100 × (1 − model's error / reference's error). **Change** = gain with camera minus gain without, in plain percentage points, same draws.

**Table, one per set, never averaged over the two sets**
1. MoGe-2 plus .0407 over MoGe-2: without camera, with camera, change.
2. Each model over MoGe-2: without camera, with camera, change.
3. Each model over MoGe-2 plus .0407, without camera.
4. Average e of every model, without and with camera.

Every row is printed with its 95% interval, whichever way it falls, and three times: as measured, and with the truth moved by τ_total nearer and farther.

**Expected, written before any photo is seen**
- Without the camera the constant lowers MoGe-2's error; with it, the constant raises it.
- MetricAnything's gain shrinks with the camera.
- On ten exposed sets the constant gave −8% to +20% without the camera. The result will mostly show how far MoGe-2's average is off on these two cameras.

**We may write:** "On these photos the gain was __% [__, __] without and __% [__, __] with the true camera." We may add "above zero" or "below zero" only if the interval says so in all three versions. Otherwise: "open".

**We may not write:** "confirmed", "shown in general", "the gains vanish", "lens repair", "recent models", or anything about other cameras. If Depth Pro 2 giant is left out, the text says so and gives its result on seven exposed sets: +23.7% [17.2, 29.4] without and +8.8% [−6.0, 21.0] with the camera.

**Already known.** DIMED (2611.20518, Table 3 and App. F) shows on seven sets that several leads over MoGe-2 shrink or turn with the camera, and that most of MoGe-2's too-near average goes away. We found no earlier use of one constant, fitted elsewhere, as a control for general depth models (about 14 searches).

**Not a second test.** C1 and K42 used the same constant on the same seven sets. This table does not change C1's FAIL, and the three are not counted as separate evidence.

## 10. One run
The run waits for X5.2 (or K44's STOP) and for complete files of both sets. A candidate method that has passed mark F by then is frozen and scored in the same run. All predictions are stored and hashed, then scored once. After a crash only missing predictions are made again, with the same code. No second run.

## 11. Said beforehand
- These marks were written after seeing exposed photos. There, with the lines of section 2 and no camera, c / c_place were: iBims-1 .69 / .73, DDAD .61 / .50, HAMMER .60 / .77, FIORD .60 / .41, ZEDD .55 / .71, NYUv2 .40 / .77, DIODE .30 / .14, ETH3D .09 / .20, RELLIS-3D −.24 / .35, KITTI −.32 / .69.
- **Chance of a pass, both sets:** about .20 at τ = .02, .10 at .025, .03 at .03. Even at .01 it is only .28. At least one set is refuted in about half of the runs. Method: exposed sets redrawn as fresh ones, 4 road-like and 6 on foot, all equally likely. Neighbours inside a map cell are not modelled, and some exposed sets have only 4 to 10 places, so the true chance is probably lower. With lens errors half as large: about .12 at τ = .02. If trucks behave like KITTI: no pass, and refuted.
- All four models in the marks learned, directly or through starting weights, from A2D2: same camera maker and region as TruckScenes.
- **Easier than the driver's text:** the marks "averaging saturates" and "four beat one by 10%" are gone; line averages raise c on DDAD-like roads (.40 to .58); M1 replaces the fixed .10 limit on the ruler correction. **Harder:** M1, M2, map cells, line averages on KITTI-like roads, refutation at .25 instead of .15. **Direction unknown:** the 65° cut.
- **Changes by the last judge.** *Harder:* M3 must also hold when all errors move by τ_total, because the old form missed a ruler that is off by the same amount everywhere. *Easier:* the 5% rule and the cell rule look at four models, not five; places emptied by the truth rules, and up to 5% of places whose files are missing, leave the list instead of counting as lost. *Lines without FoundationGeo:* on redrawn exposed sets the chance of a pass at τ = .02 goes from .28 to .35 on roads (easier) and from .62 to .56 on foot (harder), for both sets from .17 to .20. No bar was moved because of KITTI.
- **What the ruler rule means, written before any ruler number exists.** τ is about 1.3 times the measured value, so the .025 rule needs a measured value of about .019 or less. In made-up truck worlds the run is allowed in about 95% of cases at a true ruler error of .015 (64% with a few bad places), but only in about 35 to 45% at .02, and almost never at .03.
- **What τ does not cover.** It covers the true value in only about .8 of made-up worlds if a few places are bad, and in about .63 if residential scenes are much worse than the rest (3 ruler scenes in 2 places, against 13 scored places). M2 is the guard against a few bad rulers. 31 of the 75 scored truck places have no ruler scene within 5 km. On trucks an error of the side lasers that is common to all places, such as one wrong calibration, shows in τ_total and hardly in τ_place. An error that side and roof lasers share is mostly not seen: in made-up trucks, all lasers 2% too long gave τ_total .012 against a true error of .020, so the bound was too small; all lasers 50 ms late gave .007 against .002 (covered). Both runs were allowed. Nothing stands guard against such a scale error (`REVIEW_code.md`). On foot τ_total shows a shifted or turned camera, but not a wrong scale: a scale error of the scanner shows in neither. The makers tag five of 293 v1 scenes `pose_scale`; the four on our lists were left out. Whether others have the fault is not known.
- **Changes by the ruler judge.** *Harder:* part (a) now counts how far changed cells could pull the median, because the old form stayed at 0 until half of the cells changed; places, not scenes, are the unit; the larger of two bounds counts; fewer than 20 places means no run. *Rejected because it would have been easier:* letting τ vary inside each redraw (M1 from .17 to .33 at a true error of .02).
- **Open words of section 5, settled before any ruler number existed.** *Harder:* nothing is subtracted from (a) for τ_place; (a) of the scored places can raise τ; scored photos must pass the see-through rule; the larger of two readings of (c) counts; ruler photos must keep truth in 10% of their cells after the cut; no run on 40 to 80 m alone or on less than half of the truth cells; masks are required; missing scenes are named before τ, with a limit. *Easier:* a photo with half of its cells changed has no truth, in the ruler and in the score, and no longer cuts every band it touches (a median has no limit there); edges on people and vehicles do not enter the fit of (b) (it would measure the car); an unreadable motorway bound does not stop the run; a distance band that is evenly see-through is cut instead of raising τ_total, because it also leaves the scored photos.
- **What this costs.** In made-up truck worlds with a true sharing of .5 and 10% changed cells at every place, M1 holds in .38 instead of .68 of worlds; with 3% changed cells it is .67 and .68. How many cells change on real photos was not known when this was written.
- **One line has a sharp edge.** One ruler photo with 45 to 49% changed cells at a place with one scene can still stop the run; with 52% it is dropped and does not. The same line holds for scored photos.
- **What (a) does not cover.** It is measured against the cells both filters trust. Against the right truth in every cell, a photo's error can move by up to 2·(a), if the models are wrong in the same cells. If that happened in every photo, the real error would lie above τ_total in about half of the made-up runs at 3% changed cells and in all of them at 10%. Counted against the trusted cells, it lay above τ_total in 0 to 7% of allowed runs with 1 to 10% see-through photos or places of each of three kinds; without (a) of the scored places it would be 9 to 72%. What the strict filter misses is seen by no part. A vehicle at 25 m/s moves .3 m in 12.6 ms; this error in its own cells is in no part.
- **Wording changed by the lead after the review of the paper draft (13:45 EST, D61); no mark moved.** The gain is named for what it is: a cut against the pooled error of both lines. On the ten exposed sets (no camera, places equal) the average beat the better line on one, and lost on nine, clearly so on iBims-1 only. Over the ten sets it had .131, the MoGe line .145, the Uni line .163.
- **One passing set is weak evidence.** In redrawn exposed sets at least one of the two passes in about 7 of 10 runs at τ = .02 (6 of 10 at .025; computed with 78 truck places). On the ten exposed sets as they are, without ruler correction, all marks hold on four (NYUv2, iBims-1, DDAD, ZEDD), and two (KITTI, RELLIS-3D) would refute the claim.
- **Section 8 completed by the lead after two readers checked the pre-written endings (13:49 EST, D62); no mark moved.** Added: rows for a set that is not read and for no run, the case of half 1 refuted beside M1 and M2, and the ban on explanations after the run.
- **Photo sizes, ruled before any photo was used (D70, D73).** 29 of the 104 groups on foot have only quarter-size photos. In made-up runs with a true c_place of .35 (τ .02, spread .10) all marks hold in .03. If small photos push both lines by the same 10%, it is .30 without levelling and .01 with it. If the push differs from group to group, levelling does not see it: .36, and the added sentence of section 8 is then printed in .94 of these passes. The real push is not known. *Harder:* if size does nothing, levelling lowers the chance that all marks hold on foot from .54 to .52 on six redrawn exposed sets (NYUv2 .33 to .26). The added sentence then still appears in 0 to 24% of runs.
- **Scanner.** One lens set covers 27% of the scored groups but had only 2 ruler groups. If it is twice as bad as the others, the bound covers the part of the ruler error that (a) and (b) can see in .96 of made-up worlds, against .71 without the 12 scenes. If quarter-size scenes are twice as bad for another reason: .85, against .56. At a true error of .02 the run is allowed in about .43 of made-up worlds instead of .35 if all scanners are alike (*easier*), and in about .3 instead of .7 if this scanner is twice as bad (*harder*).
- **Lens centre.** The makers do not say how the photos were made smaller. A wrong choice moves the truth of a quarter-size photo by about .001 to .002 in made-up rooms, corridors and squares and by about .005 on open ground, always the same way there.
- **Clocks.** Six lens sets (20 of the 104 groups) seem to run 12 to 13 hours slow. If so, four pairs of groups are really one group each.
- **Model settings.** They matter for small photos. On 32 exposed photos the makers' defaults gave nearer depths than our setting at 380 pixels width: UniK3D by .086 on average in ln depth, UniDepthV2 by .035. At 816 pixels the averages differ by −.012 and +.002, at 1516 pixels not at all. The three MoGe-type models change by at most .0033 (root mean square). The result holds for the settings named in section 2. Whether they make a pass easier or harder is not known.
- **Where the exposed errors behind the odds come from.** ZEDD, RELLIS-3D and FIORD are our own runs with these settings. The errors on the other seven sets are published ones (DIMED). One comparison on 215 TUM photos agrees to .0007 (median), which speaks for equal settings there; it was not checked on small photos.
- **Second reading of (c), brought to the words of this plan in the last review (D99):** every truth cell from 40 to 80 m enters at the photo's 20 to 40 m value, also if there are fewer than 20. In made-up worlds this moved τ by at most .00013.
