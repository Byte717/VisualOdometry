# K2: how much do models trust the size of an object? Open choices

Written 2026-12-23 at the build stage, before any scoring. Specification and marks: `context/driver/X1_ideas.md`, section 4, K2 (fixed). Code: `code/x1_size.py`. Amendment 1 of the same day is built in (items 32 to 40); it still needs the independent review that it asks for. Choices 2, 5, 6, 8, 11b and the contrast rule in 20 were set after looking at pictures and counts, before any model saw a pair.

## What the text leaves open, and the reading taken

**Donor photos**
1. *K1 donors*: K1's own rule (`x1_swap.pick`): 600 frames a family, one per site before the second of any site, order sha256 of `x1:<id>`, photo large enough for the canvas. TartanAir has only 345 such frames.
2. *MetricScenes people*: 1,200 more MetricScenes frames (photo and video part, same order), used for the word person only. Persons are taken from the video part only: the four kept from the photo part were statues, and one from Hypersim was a small mannequin (seen by eye).
3. Role `train`, full view, C1 filter. `read()` asserts the role on every file it opens.

**Objects**
4. All 16 words in one Grounding DINO prompt; a box takes the word with the best token score (mean over the word's tokens), threshold .35, boxes with IoU of .7 or more merged, at most 25 a photo. Same weights as `b1_ruler.py`.
5. Largest connected piece of the mask, at least 64 px tall, 3 px from every picture edge. SAM masks run a few pixels over the edge. So the object's depth is read in the mask shrunk by 1.5% of its height (at least 3 px), and edge pixels 5% or more behind it are cut off. Masks that vanish when shrunk are refused.
6. *5% in front, except at the bottom*: a thin ring around the mask without the lowest 20% of its height. The median of the ring's known depth is 5% or more behind the nearest object pixel, and at most 5% of the ring is 5% or more in front of it (else something hides part of the object). Under 50 known ring pixels: refused.
7. *Meets the ground within 3%*: a plane is fitted to the depth at and below the foot point (object left out). The plane's depth at the foot point and the object's depth in its lowest 7% differ by at most 3%. "Ground" is any level surface, so a bottle may stand on a table.
8. *Level*: at least 60% of the patch within 2% of the plane, and its normal within 40 degrees of the picture's up direction. Gravity is not in our files. The first build used 50 degrees, as `b1_ruler.py` does. The contact sheet then showed objects on walls and facades at 42 to 49 degrees and none below 40, so 40 was set (pictures only, no model had run).
9. *Foot point*: middle of the lowest 3% of the mask's rows.
10. Height = mask rows x median mask depth / f, literally. A tilted camera changes this by some percent; that error sits in sigma_H.
11. *Classes with 15 or more objects*: the same object seen in two frames of one site counts once (same word, same site, heights within 5%). Smaller classes are not used at all.
11b. *Person*: standing, that is at least twice as tall as wide. Seated people and people cut off by a table are left out.

**Placing**
12. Host canvas as in K1: crop around the principal point to the nearest C1 shape, one even resize, never enlarged. MoGe-2 with one token per 14 px patch; the other four with their usual settings. All five without a known focal length.
13. 60 pairs a family, one pair a photo, at most 2 a site. Donors from any family, never the same site.
14. The last 3 sites of each family (hash order) are pilot sites. They are never scoring hosts.
15. *Viewing row within 4 degrees*: the angle of the foot point's ray to the optical axis. The two ground normals must also agree within 10 degrees, else the object would lean.
16. The object stands on measured level ground, is at least 10% of the picture height at k = 1, and lies inside the picture for k up to 1.41.
17. *No nearer host surface*: at most 1% of the known host pixels under the mask are more than 3% nearer than the object, for every dose; at least half of the pixels under the mask have known depth. At dose k the object's own depth profile is stretched k times.
18. Order of tries: the class with the fewest pairs so far, then the least used object, then hash. One object serves at most 3 pairs.
19. Doses are .5, 1/sqrt 2, 1, sqrt 2, 2. A pair needs the first four; k = 2 is dropped where it would enlarge pixels, leave the picture or go behind something.
20. Paste: averaged over the object's own pixels, soft only where a pixel is partly covered, no colour change, no shadow. A pair is refused if the object at k = 1 changes the picture by less than 20 grey levels on average (a black object in a black street cannot be read).

**Controls**
21. *Phase-scrambled*: random phases (same for the three channels), object's mean and spread per channel kept; scrambled once in the donor photo, then resized like the object.
22. *Re-paste in its own photo*: same place, k = 1, through the same code. The text gives no limit for it. It is reported, and no mark depends on it.

**Measure**
23. Pixels: known host depth, outside the masks of all doses together, 7 px away from them. Same pixels for every dose and for the scrambled control.
24. Shift = median over these pixels of ln(prediction) - ln(prediction on the untouched host). beta = -least-squares slope of the shift on ln k over .71, 1, 1.41.
25. Average: pairs within host site, sites within family, families equal. 2,000 draws of host sites.
26. sigma_m per model: weighted sd (mean taken out) of the median log error of the untouched hosts.
27. sigma_H per class: the plain sd (n - 1) of ln height over the different objects of the class. **Changed 2026-12-23 12:22, before any score:** the build used half of the 16-84% range. The text says "object-size sd", and the reviewer found that the half range made beta* 28 to 33% higher, which makes PASS easier. The half range is now only shown and decides nothing.
28. beta* of a model = the average over the pairs of sigma_m^2 / (sigma_m^2 + sigma_H^2), with the class of each pair and the same weights.
29. Marks are read on the point values of beta_net and beta*, intervals only where the text says "interval". If two marks could hold at once, the order is: not run, not read, kill, pass.
30. A pair counts only if all five models give a finite number for it. 150 pairs and 5 classes are counted after that.
31. *Host badly wrong*: the third of hosts with the largest |e| outside the mask, for each model.

**Amendment 1**
32. *Own-photo arm, which objects*: every different object of a used class, in its own photo. A pair here is one object with its photo.
33. *Shrink the photo first*: the photo is shrunk until 1.42 photo pixels fall on one canvas pixel. Where the C1 shape is too large for that, the canvas gets smaller in steps of 14 px (down to about 600 patches instead of 1,200). MoGe-2 still gets one token per 14 px patch.
34. Doses 1, 1.19, 1.41. The picture at k = 1 is the object re-pasted through the same code, so all three doses are pastes. The slope uses these three points, for the object and for the scrambled one.
35. *Uncovered*: the share of the object's canvas pixels (cover above one half at k = 1) that lie outside the enlarged object, at 1.19 or at 1.41. Above 1%: dropped. Three rules of the cross-photo arm apply here too: inside the picture, at least 10% of the picture height, no nearer surface under the enlarged part.
36. *ln(Z / predicted focal)*: shift of ln Z minus shift of ln f. f comes from the predicted horizontal field of view, in pixels of the picture. sigma_m for this readout is the sd of the error of ln(Z/f) on the untouched photos.
37. *beta\* of the own-photo arm*: same formula with the own photos as hosts and the classes found there. Its families are those of the object's photo, so MetricScenes video takes the place of MetricScenes photos.
38. *PASS*: a model counts only if beta_net <= .5 beta* in all four places at once (cross-photo and own photo, both readouts); 3 of 5 models are needed. This is the strictest reading. "Above 0 in 2 models", "not read" and KILL stay on ln Z in the cross-photo arm, as first written.
39. *Paste disbelieved*: low on both readouts in the cross-photo arm in 3 models and above 0 in 2, but not low in the own photo in 3. Low on ln Z only (size use hidden in the focal): inconclusive.
40. *Report-only slope*: median log error of the untouched photo on (ln height - class mean), family means taken out, sites equal, families equal, on all different objects of the used classes. Shown for both readouts.

## Limits to keep in mind when reading the result
- **The scrambled control keeps the object's outline at the wrong size.** If a model reads size from the outline alone, both arms move and beta_net comes out too small. This leans toward PASS. The score therefore also prints object and scrambled slopes separately.
- sigma_H holds posture, camera tilt and mask errors, not only true size. Larger sigma_H lowers beta*, which leans toward KILL.
- beta* assumes that the pasted object is the only size evidence. The host's own objects also speak, so even a perfect model would stay below beta*. This leans toward PASS.
- **The own-photo arm is small** (see Pilot). The amendment names no lowest number of objects for it, so none is built in. Its intervals are printed.
- In the own photo the model has already used the object's true size. Its sigma_m is then smaller, and so is beta*, which makes a PASS harder.
- Lamp and potted plant have a very wide spread of heights (sigma_H .94 and .68). Their beta* is near 0, which pulls the mean beta* down and brings the .5 and .8 marks close together.
- MetricScenes hosts stand on 13 sites only but weigh one fifth.
- "Bin" gives no object: the detector never prefers that word.
- No shadows and no reflections (said in the specification).

## Self test (made-up rooms, objects and models)
`python x1_size.py selftest <scratch dir>`, last run 2026-12-23 14:02 on ilab1 with the final code (after the change in item 27). All six cases came out as they must (made-up beta\* .72):

| made-up models | true beta (cross-photo; own photo) | verdict |
|---|---|---|
| use size too little | .22; .22 | PASS |
| use size well | .72; .72 | KILL |
| ignore size | 0; 0 | NOT READ |
| in between | .47; .47 | INCONCLUSIVE |
| use size, but answer with the focal | .22 on ln Z, .65 on ln(Z/f) | INCONCLUSIVE |
| distrust pastes only | .22; .65 | PASTE DISBELIEVED |

Every beta_net was within .04 of the truth. Also checked: the paste geometry on the pictures (rows 0.0 to 2.8 px too many, from soft edges; height x depth / focal right to .1% in the middle), the enlarged object in its own photo (0.5 to 1.6 px), the known slope of the report-only part, refusal of a gate site, refusal of a second look, pilot and main sites apart, the "not run" rule. Heights from tilted cameras come out 3% short in the middle (item 10).

## Pilot (no deciding number was computed)
- **Detection**: 3,945 donor photos in 30 minutes (0.45 s each). Role `train` only.
- **Objects**: 468 kept, 423 different ones in 11 words. Six classes have 15 or more: person 201, chair 59, stool 45, potted plant 33, bottle 26, lamp 23. Too few: toilet 13, bench 12, monitor 8, suitcase 2, refrigerator 1. None: bin, backpack, washing machine, bicycle, car.
- **sigma_H (ln)**, plain sd: person .19, chair .30, stool .30, bottle .44, potted plant .68, lamp .94 (half of the 16-84% range, not used: .18, .22, .26, .33, .67, 1.02).
- **Cross-photo pairs**: 256 (300 wanted, 150 needed), 39 to 46 a class. ARKitScenes 60, Hypersim 60, PanoInfinigen 60, TartanAir 60 (36 sites), MetricScenes 16 (13 sites, from 1,634 photos tried). 150 objects from 121 donor sites. 34 pairs have k = 2. 94 pairs have a donor of the same family.
- **Own photo**: 387 objects, 38 kept. The 1% rule for the uncovered outline drops 298, the picture edge 23, the size rule 18, a nearer surface 10. Kept: bottle 15, person 11, stool 6, chair 4, potted plant 2, lamp 0. Sites: Hypersim 14, MetricScenes video 10, ARKitScenes 3, TartanAir 3, PanoInfinigen 2. With families equal, 8 sites carry three fifths of the weight.
- **Models on pilot photos** (16 pilot pairs, and 25 own photos that the arm dropped): depth finite everywhere outside the objects. Re-paste in the own photo at k = 1 moves the median depth by .001 or less in the middle and .007 at most. Predicted focal / true focal: median 1.00 to 1.11, all between .79 and 1.35.
- **Time a picture**: MoGe-2 .14 s, MetricAnything .47, FoundationGeo .33, UniDepthV2 .12, UniK3D .12. The scoring run needs 3,499 pictures a model, together about 70 minutes on one GPU.
- **Pictures looked at**: objects of all six classes, 56 random placements, the 48 on the steepest ground (first build), 24 of the 38 own-photo objects. Masks and feet look right. The rule asks for level measured ground, not for a floor, so some places are odd (a plant in a wash basin, a lamp in a pool).
- Lists: `pairs_main.jsonl` (md5 dae9e430...) and `pairs_own.jsonl` (md5 90050e2c...) in this folder. Pictures are on ilab1 only, node-local.

## Stage 3 (run), written before scoring
- 12:22: the one blocking point of the review was confirmed and fixed: item 27, `score()` in `code/x1_size.py`. Nothing else in the script changed. The pictures and pair lists do not depend on it.
- The reviewer checked all parts of Amendment 1 in the finished code, so its hold ends with this fix and a new self test.
- How the result will be told, set before scoring (no mark depends on it): the distance to each mark in standard errors; the raw object slope divided by beta* if PASS comes out; the own-photo interval next to its mark if PASTE DISBELIEVED comes out.
- The cluster login was closed from 12:12 to 13:50.
- 14:02: self test on ilab1 with the final code (md5 7b1e1ceb...): all six cases as they must. Pair lists have the same md5 as at the review. No model output existed at that time. The run is submitted after this line was written.
- 15:16: scored once (after the job ended with exit 0 and 643 lines a model). Result: `RESULT.md`. Nothing above this line was changed after the score.
