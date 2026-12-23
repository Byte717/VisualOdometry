# X10: is the idea queue really empty? Four fresh proposers and one judge (2026-12-23 14:37 EST)
> **Lead:** asked after the driver advised to end the method search (D74). The proposers and the judge were not told about that advice. Each proposer had one angle: physical cues, data and training, structure of the error, newest papers. Result: **six ideas, none worth a kill test as a new single-photo method; the judge calls the queue empty.** The lead reran the judge's recount of the lens idea (same numbers). Decision: D76.

## The judge's verdicts
| Idea | New | Verdict | Chance |
|---|---|---|---|
| One lens per camera: pool the models' own lens guesses over other photos of the same camera | no | only as explanation | 3% |
| Teach one photo the camera's mean guess: same-camera lens targets for a small lens reader | no | dead on paper | 1% |
| Flash shadow as a ruler | yes | dead on paper | 0.3% |
| Lens blur as a second vote (K7 read again) | no | already tested | 0.5% |
| Buyers' photos with the maker's dimensions | yes | dead on paper | 1% |
| Scan judge: a 3D encoder trained on scans in metres checks the size | no | dead on paper | 0.5% |

### One lens per camera: pool the models' own lens guesses over other photos of the same camera
The effect is real on the exposed photos, but this is not a single-photo method, and its core was already tested and killed.

**Recount.** My own code, with leave-one-place-out and correct places, gives 13.5% [9.5, 17.2] on ten sets, so the 13.4% holds. The proposer's code counts every DDAD and NYUv2 photo as its own place (1,000 and 654 instead of 50 and 157); this hardly matters here. It is not a trick with one constant per set: after both sides get their own set constant, the gain is about 19%.

**What weakens it**
- **Already tested.** It is camera-1, Test A (round 3): each focal error replaced by the mean over other scenes of the same camera. 'Missed its bar by .2 points' leaves out the checker's less noisy version, which gave 1.9% [-2.8, 6.3]. ARKit video gives .2% [-5.0, 4.8].
- **Driving carries much of it.** DDAD 56%, KITTI 44%. Without them 8.5% [3.9, 13.0]; also without FIORD (4 places) 6.7% [2.5, 10.8].
- **'Beats the true lens' rests on two sets,** HAMMER and RELLIS-3D. On the other eight the true lens is better: 25.2% against 18.5%. A phone photo normally stores its lens.
- **It needs other photos.** X9.2 was dropped for that reason. Sharing one focal over frames is common in video work.

**Odds.** About 45% that the bare gain on new cameras is 5% or more. About 3% that it ends as a new method that meets the goal as written.

**Amended test:** **Step A0, 0 GPU hours, CPU minutes, report only.** Use Block B's stored `e_ens` and `ln_f` on the cluster: dev half, ten sets, 330 photos. New error = e + .65 x (mean ln_f over other places of the same camera - own ln_f). Split sets that hold several cameras. Print it with and without DDAD and KITTI, beside the true lens. Below 5% on ten sets: stop.

**Step A1, about .2 GPU hour (2,640 predictions at an assumed 4 a second), report only.** Same photos, `predict.py` regime S, one focal file per member. Two arms: the pooled guess, and **the photo's own guess given back as if known**. The second arm is missing in the proposal. It must repeat the no-camera error to within .01, or the gain is partly the change of mode.

**Step B, new cameras: not now.** Only if the owner widens the goal to 'one photo plus a few unlabeled photos from the same camera'. The proposed marks are weak: with 8 groups they pass in .57 to .69 of draws if the full effect holds, and in about .42 at 60% of it. The 8 groups are also only 5 sources: ACME has 1 to 3 places per camera, and M3ED and OctoSense are both in Philadelphia.

Corrected marks for B: at least 12 camera groups from at least 8 sources, otherwise not run. PASS: gain at least 5% with its lower end above 0, and at least 5% without driving. KILL: below 2%. If it is not better than the true lens, call it a stand-in for a missing lens record. Power: .84 at the full effect, .76 at 60%.

### Teach one photo the camera's mean guess: same-camera lens targets for a small lens reader
It is a close variant of camera-1's training half and of X2.12, with a fixed target in place of a spread loss.

- **The bar is too high for a small reader.** A 4.8% gain needs a quarter of the lens scatter removed. That means explaining about 44% of its variance on cameras never seen (1 - .75 squared).
- **Nothing here has come near that.** C1's corrections follow the needed ones away from home with a slope of .11. K5's frozen features gained in 0 of 7 families.
- **A far stronger reader already fell short.** Depth Pro 2's focal network, trained on about 92 million photos, gave 4.3% [-1.8, 10.2] when borrowed (K40).
- **One point in its favour.** The scatter is partly tied to the photo: between members it correlates .18 to .54 inside a set. So it is not pure noise, but that does not make it readable on new cameras.

**Amended test:** None. Reopen only if step B of the pooling idea passes on new cameras, and then with a trained trunk and at least 60 camera groups, not with frozen features.

### Flash shadow as a ruler
The cue is new against the repo: X2.17 was about flash brightness, not shadow position. One web search found no paper that does this. The pixel arithmetic is right (14.6, 7.3 and 3.6 px). It still fails on paper.

- **Coverage.** None of our sets is known to hold flash photos, so on ordinary photos the gain is zero.
- **Shape sets the limit, as in K7.** The size is read from differences of 1/depth at depth edges, where the models are weakest. By my arithmetic for things at 2 and 3 m, relief 10% too flat gives a size wrong by .15, and 20% gives .32. The reference itself is off by about .1 to .2.
- **Stage 0 is a dropped test in new clothes.** It makes perfect shadows from true depth and reads them through the model's shape. That is close to K10d, which the judges dropped because K7 had already answered it.
- **Soft edges.** A lamp 4 mm wide blurs the shadow edge by about a quarter of the shadow's width.
- **No data for a claim.** No public flash set with measured depth in many places is known.

**Amended test:** None. It would need a new set of flash photos with laser distances in at least 150 places, and a predicted shape clearly better than today's.

### Lens blur as a second vote (K7 read again)
This is X1.15. K7 was the easiest version (true aperture, true focal and a second sharp photo) and it was killed. The method is also published.

The question about independent errors is fair, but the proposed mark is faulty.
- **The mark can pass for the wrong reason.** The blur reads on average +.145 too far, while the ensemble on ZEDD is on average .16 too near (46 scenes). Averaging cancels the two offsets. In my simulation, with an assumed -.10 for the ensemble on the 18 scenes, the 10% mark is met in 56% of draws even at correlation .6, where the true gain without offsets is 4%. That is one constant per data set again.
- **18 scenes cannot decide.** Even at a true correlation of 0, both marks pass in only about three of four draws.
- **No use on ordinary photos.** Most are sharp everywhere, and phones hide or paint blur.

**Amended test:** No test. If someone opens K7's `score.json` on the cluster anyway, they may print one descriptive number: the correlation of the two errors with each average removed, and its interval. No mark, no step 2.

### Buyers' photos with the maker's dimensions
The source is new and it is the only proposal with new metres. The principle is MAGE's and X1.6's.

- **The data is not open.** The dataset's maintainer says on its public page that they are not in a position to assign a licence. The photos belong to the buyers and show private homes. Under our rules this ends it now.
- **The label is one ruler at one spot.** It inherits the shape error that K13c is meant to measure. Wrong variants, package sizes and hidden parts come on top.
- **It must travel.** Rooms and table tops hold about .63 of the error, so it needs about 8% there to give 5% overall. C1 gained 3.2% as a fifth member, and only .7% once set averages were made equal.
- **Its Gate 0 is weak as written.** K2's slope mixes six classes. Lamps and potted plants are 56 of 387 objects but carry about 62% of the spread in height, so they largely decide the slope.

Side note: the Amazon Berkeley Objects page now states CC BY 4.0, not CC BY-NC 4.0 as in our notes. That helps X1.6, which is already in the list at under 1%.

**Amended test:** No new test. K2 prints the slope anyway. If its score has not been read yet, commit one extra report-only line first: the same slope for chairs and stools, and for people outside MetricScenes, without lamps and plants.

It can only close things: if the interval lies wholly above -.10, close X1.6 and this idea. A steeper slope opens nothing without an open licence and K13c.

### Scan judge: a 3D encoder trained on scans in metres checks the size
The encoder is new to the repo, the idea is not. physics-1 already planned a learned network that sees only shape as its step 1, on condition that step 0 worked. Step 0 lost 8.1%, and size from shape correlated .60 with the ensemble's error.

- **Its own marks allow a useless pass.** I assume the ensemble spreads .10 in rooms, and rooms hold .40 of the error. A judge with spread .15 then lowers the error of all photos by 6.7% at best if its errors are fully independent. At the allowed correlation of .3 it is only 2.7%, below the 5% goal.
- **.15 is optimistic.** METRIC-GS reports 16.6% mean error with whole rooms and many photos. One view shows part of a room, and here the shape comes from the ensemble itself.
- **It does not explain much either.** The K46 ruling applies: a trained reader's error is only a bound from above. A weak result would not show that shape holds no size.

**Amended test:** None. If it is ever wanted for the paper, step 0 must beat simple numbers (plane heights, room extent) by at least 10% on both left-out families and reach a spread of .10, not .15. It may then only be worded as 'this encoder reads size to x'.

## What the judge would still run
As a kill test for a method: none.

As explanation for the paper, in this order:
1. **Pooled lens guess, step A0:** 0 GPU hours, minutes of CPU on Block B's stored errors. It shows how much of the error inside a set is a lens guess that jumps from photo to photo.
2. **Pooled lens guess, step A1:** about .2 GPU hour, only if A0 gives at least 5%. It needs the added control: the photo's own guess given back as if it were known.
3. **K2's slope:** already planned. At most add the split by class, committed before the score is read.

None of these should delay claim 1, and the pooled lens should not get a mark in that plan. Both primary sets have one rig each, so they cannot decide a claim about cameras.

**One question for the owner:** does 'one photo plus a few unlabeled photos from the same camera' count? If yes, step B of the pooled lens, with the corrected marks and at least 12 camera groups, is the only proposal here with a fair chance of a 5% gain (about 45%). Its novelty would be weak, and a recorded lens does the same job on most phone photos. If no, it stays an explanation.

## The judge's summary
Six ideas came in and none deserves a kill test as a new single-photo method. The queue of ideas with a chance above about 5% is empty for the goal as written.

- **Pooled lens guess: explanation only.** I recounted it with my own code and correct places: 13.5% [9.5, 17.2] on ten exposed sets. But it needs other photos from the same camera, and it repeats camera-1, Test A, which was killed. Without the two driving sets it falls to 8.5%. Where the true lens does not hurt (eight of ten sets), the true lens is better: 25.2% against 18.5%.
- **Lens reader trained on those means: dead on paper.** It would have to explain about 44% of the lens scatter on unseen cameras. Nothing we tested comes near that.
- **Flash shadow: dead on paper.** The cue is new, but it covers no ordinary photo. The model's shape spoils it, as in K7.
- **Lens blur again: already tested.** The proposed mark can pass just because two set averages have opposite signs.
- **Buyers' photos: dead on paper.** It is the only new source of metres, but its maintainers say they cannot assign a licence.
- **Scan judge: dead on paper.** Even if it passes its own marks, it may bring only 2.7% over all photos.

The training-data angle proposed nothing, and I agree with its reasons. Two proposers disagreed on the licence of Amazon Berkeley Objects: its page now says CC BY 4.0, so our notes should be corrected after a look at the licence file.

**What could change this:** the owner accepting a few extra photos per camera as part of the goal. K22 and the other running tests are separate, and I did not judge them.

**Limits.** I read the state file, the ledgers and the rulings I cite in full, and mostly the opening parts of X1 to X9. I did not read sections 6 and 7 of the final report. All numbers come from photos already exposed. The simulated odds rest on assumed effects and spreads. Papers were not read; the two licence answers came through a page-reading tool. No model was run, no data was downloaded and no repo file was changed. Scripts: code/x10_judge/r.py, code/x10_judge/p.py and code/x10_judge/q.py.

# The proposals as given

## Angle: physics
Two ideas, both narrow, about 1% each for a 5% gain on new places. For ordinary photos I have nothing worth a test.

1. Flash shadow as a ruler. New against our records: X2.17 killed flash brightness, not shadow position. The flash sits a known number of millimetres from the lens, so its shadows are a small stereo pair in one photo: 14.6 px at 1 and 1.5 m, 7.3 px at 2 and 3 m on a full-size phone photo. The first test needs CPU only and data we have. It helps only photos taken with flash (about 8% chance there, zero elsewhere).

2. Lens blur as a second vote. This is a variant of X1.15, not a new cue. K7 was killed on an absolute limit (.252 against .20), but the reference itself spread .218 on the same scenes, and K7's files on this Mac do not say whether the two errors are independent. If they are, averaging them would cut the spread by about 24%; at correlation .3 by 13%, at .6 by 4%. The number should follow in minutes from K7's stored per-scene file on the cluster. K7's published interval speaks against a correlation of .8 or more and does not settle anything lower. The method is already published, so a pass would be a finding, not a new method.

Main lesson from the arithmetic: cues with a real length in them (lens opening, flash distance) are read through differences in the model's own shape, so the shape sets the limit. The cues that need no shape are too weak at room and street distances.

**Dropped or missing:** For ordinary photos I have no idea worth a test. I went through every cue of my angle, and none is at once common, strong enough and unused. Both ideas above work only on special photos: flash fired, or a wide lens opening with file data. If only gains on ordinary photos count, my answer is 'none'. The one thing I would do in any case is step 1 of the second idea, because it takes minutes and corrects a gap in how K7 was judged.

Cues dropped on paper:
- Haze: even perfectly clean air changes the blue/red ratio by .02% at 10 m, .1% at 50 m and 2% at 1 km, and real haze varies many-fold.
- Sun shadows and sun angle: only angles, the size cancels. A shadow edge can be many pixels wide and still says nothing.
- Exposure and noise: they give the brightness of the scene in absolute units, not a length. A lamp of known strength would give distance to about 25 to 30% at best (my estimate), and lamps are rarely visible, unsaturated and of known type.
- Under water: red light is absorbed at a nearly fixed rate, so red against green falls to 51% at 3 m and 32% at 5 m. This is the strongest physical ruler I found. But I expect 20 to 30% error per photo because surface colours are unknown. UniDepthV2-L already has AbsRel .09 to .12 on FLSea in a published test, and the other public set (SQUID) has 57 pairs at four sites. Too narrow and too few places.
- Water drops, ripples and folds in cloth: gravity sets lengths of 2.7 mm, 1.7 cm and a few cm. They are rare, or vary too much between materials, and lasers do not measure water.
- Shapes set by gravity (thick or thin trees and beams): size is about the third power of slenderness, so a spread of .2 in shape becomes .6 in size.
- Texture grain: K6 killed it up to 1,024 px. Full-size photos remain open, but our records already say so, and only about ten open ETH3D scenes would test it.
- Close-range lens effects: the focal length grows by about .5% when a phone focuses at 1 m, far below what one photo can show.
- File data: autofocus distance, including the iPhone tag, was already proposed (distillation-1, weak-supervision-1). Flying height only helps from the air and is published.

### Flash shadow as a ruler (own estimate 1%, 1 GPU h)

**Idea.** In a photo taken with flash, the light sits a few millimetres or centimetres beside the lens. Every near thing then throws a thin shadow on what is behind it. The width of that shadow is focal length x lens-to-flash distance x (1/near depth - 1/far depth). That is a stereo pair inside one photo, with a baseline in real millimetres. Method: find the shadow strips beside depth edges, compare their widths with the jumps in 1/depth of the reference model, take the robust ratio as the size, and average it with the reference in ln. Focal length and 'flash fired' come from the file data. The lens-to-flash distance comes from the phone or camera model.

Arithmetic, own calculation (the lens-to-flash distances are my assumptions). Phone, 15 mm, 4,032 px wide, focal 2,912 px: 44 px per 1/m. Shadow width is 14.6 px for a thing at 1 m before a wall at 1.5 m, 7.3 px for 2 and 3 m, 3.6 px for 3 and 4 m. One pixel of error is 7, 14 and 27% per edge, so about 20 edges give 2 to 6% random error. At 1,024 px the same shadows are 3.7, 1.9 and .9 px, so full-size photos are needed. Flash on top of a camera, 150 mm, 1,538 px focal: 77, 38 and 19 px. The limit is the model's shape, not the shadow: 10% too flat a shape gives 10% wrong size.

**Why it could add true size.** The metre comes from the camera's body, not from knowing what things are. So its error has no reason to follow the models' shared error about object sizes. As far as I know no present model is told that a flash fired or where it sits. A network that shrinks a phone photo to about 1,000 px also loses most of the width. It works best from .5 to 3 m, where our errors are largest (ZEDD .25, HAMMER about .2).

**Differs from.** X2.17 (flash, killed on paper) used flash BRIGHTNESS, which mixes with surface colour and room light. This uses the POSITION of the shadow edge. X1.17 (sun shadow edges, killed) had no length in it, because the sun is only an angle; here the lens-to-flash distance is a length. K7 (lens blur) used an opening of 18 mm and lost the sign at the focus distance; here there is no fold and no focus to find. It keeps K7's weak point: it also reads size from differences of 1/depth in the model's shape.

**Kill test.** Stage 0, no download, CPU, under 1 hour. Take the exposed dev-half indoor photos that have dense true depth and stored reference maps. Compute perfect flash shadow widths from the TRUE depth at depth edges with both sides under 5 m, for the phone case. Add 1 px noise, 10% width noise and a 5% error in the lens-to-flash distance. Read the size through the reference's own shape. The reference gets the true focal too, so the comparison is fair. This is the easiest case, so a failure ends the idea.

Stage 1, only after a pass: real shadows in the MIT Multi-Illumination set. It has 1,016 scenes in 95 rooms of 12 buildings with one fixed lens. In 7 of the 25 light directions the flash lights the scene directly. A chrome and a grey ball stand in every photo. Flash distance and ball size are unknown to me, so size can be checked only up to one constant for the whole set.

**Marks.** Stage 0 PASS needs all four: at least 50% of photos have 20 or more shadow edges of 4 px or more; spread of the ln size error at most 1.2 times the reference's; signed correlation with the reference's error at most .3; the equal average in ln lowers mean |e| by at least 15%, 95% interval over places above 0. KILL: correlation above .5, or gain below 8%, or coverage below 25%. Anything between: not shown, no second try. Stage 1 PASS: after one constant, spread of shadow size against ball size at most .15 over at least 60 rooms, and at least 10% lower spread for the average than for the reference alone. KILL: spread above .20.

**Data.** Stage 0: exposed dev photos already on the cluster. Stage 1: MIT Multi-Illumination, JPG test part 190 MB and training part 6.6 GB; the project page says CC-BY. Whether the balls stand at a different distance in each scene must be checked first: if they are fixed to the tripod, the check is worthless. For a real claim we would need new flash photos with a laser distance in 150 or more places. I know of no public set like that.

**Closest work.** Not found in three searches: metric size of a single photo from the camera's own flash shadow. Near it: a US patent on endoscopes with a light set apart from the lens, which reads a tool's shadow (12560799, search summary only); Roll2Depth (NeurIPS 2026, abstract read), which gets metric depth from a flickering light and the rolling shutter, by light and shade and not by shadow position; LightDepth (ICCV 2023), which uses the fall of light with distance in endoscopes; multi-flash cameras that find depth edges (2004, from memory).

**Likely failure.** Coverage. Few photos are taken with flash today, and to my knowledge none of our benchmark sets have it, so on ordinary photos the gain is zero. On a test made only of flash photos I would say about 8%. There the likely failure is the model's shape at depth edges, as in K7 (spread .088 with the laser's shape, .252 with the model's). Next: weak phone flash in a lit room, shadows hidden behind the object, and mistaking other shadows for the flash's.

### Lens blur as a second vote, not as a replacement (variant of X1.15, not a new cue) (own estimate 1%, 0 GPU h)

**Idea.** K7 was killed because the blur size alone spread .252 against a fixed limit of .20. But on those same 18 scenes the reference itself spread .218. The blur is only 1.16 times wider than the reference, well inside the 1.5 that Block B allowed. What decides its use is whether its errors are INDEPENDENT of the reference's. I found that number in neither K7's result file nor its notes. First read it from the stored per-scene file. If it is low, build a single-photo version: aperture and focal from the file data, the sharp zone found in the photo itself, no answer when nothing lies behind the sharp zone, and an average with the reference.

Arithmetic, equal average of the two in ln, own calculation: the spread falls by 24% at correlation 0, 13% at .3, 8% at .45 and 4% at .6. Blur of a far background when the lens is focused at 1, 2 and 5 m: phone (3.2 mm opening, 4,032 px wide) 9.3, 4.6 and 1.9 px; the same at 1,024 px 2.4, 1.2 and .5 px; ZEDD's 50 mm lens at f/2.8 47, 24 and 9 px. So a phone helps only at full size and below about 3 m.

**Why it could add true size.** The lens opening is a length in millimetres. Models that see a shrunk photo without its aperture cannot use it. K7 has already shown that the blur is measured well: spread .088 with the laser's shape.

**Differs from.** Same cue as X1.15 and K7, so do not count it as a new idea. The question differs. K7 asked whether blur is precise ALONE, against an absolute limit. This asks whether it adds to the reference, the rule used for the three Block B sources. The single-photo step also finds the focus distance from the sharp zone and refuses one-sided scenes. Refusing them was suggested by two failures seen after K7's score, so on those scenes it is not a fair test.

**Kill test.** Step 1, minutes, no new run: read K7's stored per-scene errors on the cluster (results/x1/K7/score.json) and print the signed correlation with the reference's error and the mean |e| of the equal average. No fitting, all 18 usable scenes, the two bad ones included. Step 2, only after a pass, CPU, about 1 hour: the same 23 dev scenes with ONE photo each (f/2.8), without the sharp f/16 frame. The judge half stays closed.

**Marks.** Step 1 PASS: correlation at most .3 AND the equal average lowers mean |e| by at least 10%. KILL: correlation at least .6 or no gain. Between: closed as not shown. A PASS is a description of exposed scenes and only buys step 2. With 18 scenes the look is weak: in my simulation it passes in 54% of draws if the true correlation is 0, 23% at .3 and 2% at .6. Step 2 PASS: gain at least 10% with its interval above 0, answers on at least half the scenes, correlation at most .3. KILL: gain below 5%.

**Data.** ZEDD, exposed, already on the cluster. For any claim: full-size photos from several cameras with aperture and focal recorded and measured depth. We have no such set with enough places.

**Closest work.** Defocus-Informed Metric Depth (2612.12140): one shallow-focus photo with known camera settings, a trained model. Marigold with defocus (2505.17358): two captures. FocusAnchor (2611.32970): a focus stack. The method itself would therefore not be new; at most the measurement 'blur errors are independent of the errors that models share' would be.

**Likely failure.** The blur size is read through the reference's own shape, so the two errors may move together. Without the sharp second frame the blur is measured much worse, and phones sharpen edges or paint false blur. On photos where everything is sharp, which is most benchmark photos, it says nothing.

## Angle: data
No new idea. These numbers may help the other angles.

1. What more places would bring (my judgement, not a fitted curve).
- The repo has no clean learning curve. From Block D (849 sites, 2 families, -40.1% against MoGe-2) to C1 (2,295 sites, 7 families, +11.1%), the number of kinds and the training changed too.
- On kinds MoGe-2 already knows, hundreds of places taught almost nothing: the gate slope is .09 on ARKit (381 homes) and .13 on Hypersim (175 rooms). It is .50 on MetricScenes and .55 on PanoInfinigen.
- In MAGE's ablation (one seed), 50 times more old frames changed nothing (12.64 to 12.62), while a new kind of label gave 14% (10.88). Its own data curve is reported as best near 100K of 461K frames.
- I therefore put more of the same at 1% or less per doubling. Going from 2,295 to 100,000 places is 5.4 doublings: at most about 5% for the single branch and about 1 to 2% as a fifth member. Quantity alone does not reach the goal.

2. How good a new signal must be. I simulated a corrector that explains a share of the variance of the ensemble's error.
- If it acts on set and place offsets, a 5% gain needs about 30% on the dev half and about 10% on the Gate 1 sets.
- If it also acts on single photos, it needs about 20% and 10%.
- Set offsets alone cannot do it on the dev half: a perfect set constant gives 4.1% there, and 19.9% on Gate 1. (The repo's own figures are 7.0% and 20.7%. I did not trace the dev difference; my dev figure uses the mean offset per set, not the best constant.)
- C1 gains 3.2% as a fifth member, but only .7% once set averages are made equal. So most of what travelled was set offset.

3. A free reading to watch. K2 already plans a report-only slope of the untouched photo's error on how far an object's height is from its class mean.
- If that deviation explained a share q of the squared size error, perfect learning could cut the error by at most about 1 - sqrt(1 - q): 5.1% at q = .10 and 7.8% at q = .15.
- Below q = .05, or with a slope interval that includes 0, I would close every idea based on the exact size of an item, X1.6 included.
- The reading will be weak: the main pair list has only 150 different objects in six classes.

4. A licence point for D20. The Amazon Berkeley Objects page now states CC BY 4.0. Our notes and pages about the 2021 paper say CC BY-NC 4.0. The owner should check the licence file before relying on either.

**Dropped or missing:** I have no idea worth a test from the training and supervision angle.

My best candidate was to train the size branch on real catalogue photos, with the listed size of the exact item shown as the label (Amazon Berkeley Objects). I dropped it for four reasons.
1. It is a close variant of X1.6. That idea pastes the same products at listed size and already compares listed with shuffled sizes. Using real photos instead of pasted models is the only change.
2. MAGE (2612.17342) already does part of it. For a recognised product it centres a narrow size distribution on the listed size.
3. It covers mostly furniture and table tops. As a fifth member at weight 1/5, a model that helps one kind of scene can gain at most 20% of that kind's share of the error: 8% for rooms and 4.6% for table tops, even if it were perfect there.
4. My own chance that it ends in a 5% gain on new places was 1 to 2%.

The other directions I weighed and dropped on paper:
- More measured places of the kinds we have: too little gain, see the estimate in the summary.
- Thousands of photo albums, with people and objects as rulers averaged over each album: averaging does not remove the offset. Block B3's object ruler repeats the ensemble's set offset, usually larger and with the same sign (DIODE -.159 and -.268, FIORD -.166 and -.384, ZEDD -.304 and -.660, DDAD +.065 and +.118). HAMMER and RELLIS are the exceptions. It is also close to X5.3 and to the crowd idea in ideas_agents.json.
- Street maps and satellite pictures: they cover streets only (driving is .20 of the error, so a cap of about 4%). Three of the four members already trained on Mapillary's GPS metres. Metric scale from satellite pictures is published for multi-view models (2606.08205).
- Building rules, door and ceiling sizes: this is a class-typical size again, as in MAGE and B3.
- Landmark heights: far range only, and WildMoGe-type data gave nothing on the standard sets.
- Country or location as an input: my guess is a 5 to 10% size difference, which is a small part of the set offset.
- Phone room scans from public 3D collections: more places of a known kind, plus a render gap. I could not confirm their licences or true scale.
- Training on the average of the models: it adds no metres.

## Angle: error
Main finding: much of the error inside a set is a lens guess that jumps from photo to photo although the camera is the same. Averaging each model's OWN lens guess over other unlabeled photos of that camera cuts the ensemble's size error by 13.4% on ten exposed sets (interval over places 9.5 to 17, over sets 5.8 to 24.6). Ten pooled photos give 12.0%, three give 9.1%. The worst set loses 3%. The true lens gives -3.1% on the same photos, because on RELLIS-3D and HAMMER a wrong lens and a wrong size cancel; pooling keeps that balance.

How far to trust it:
- The ten-set number is an approximation from stored runs. A version that uses no truth at all agrees with it where the models' own focal is stored: 11.5% against 10.1% (ETH3D indoor and outdoor, ARKit video, Argoverse 2, equal weight). ARKit video alone gives nothing (.2%).
- It was found after many cuts on exposed photos. Only cameras never scored can decide it.
- It is a relative of camera-1, killed at 4.8% against a bar of 5 on two of these data sources. This is a request to reopen it, with new evidence and a different use.
- It needs a few other photos from the same camera, so it is not strictly one photo. Pooling a focal is common in video work, so novelty is weak to moderate.

Idea 2 tries to teach the same thing to a model that sees one photo. My chance is 5%.

For the lead, urgent: the claim 1 plan is not registered yet, and our own notes say a candidate near the mark should be scored in that same run. If idea 1 passes step A, decide before registration whether it gets a line there. Both primary sets are one-rig sets, and it would need one more run per member.

Please have someone else recount the 13.4% before anything is built on it.

**Dropped or missing:** Two ideas, not three. Idea 1 is worth a test at once. Idea 2 only makes sense if idea 1 holds.

Looked at and dropped, with numbers from stored errors (exposed photos, found after looking, so descriptions only):

1. Let pooled weak rulers tell the set constant. The ceiling is high: the true lens AND the set's constant together give 24.7% [17.5, 30.9] on ten sets, while the lens alone gives -3.1% and the constant alone 7.3%. But the constant must be known to about .05 to clearly beat idea 1. The stored readings, averaged per set, miss it by .11 (real objects, 1 to 6 photos per set), .25 (inserted rulers) and .50 (photo comparisons). Saying nothing misses by .135. With the true lens, the real objects bring 3.6% at best. Without the lens they make things worse (-15% at half weight). For these numbers I guessed the depth response to the lens as .65.

2. Learn from walking nearer and farther (shared-bias-2, never tested). The effect is real: with the true camera, error falls with distance inside one place, slope -.14 [-.19, -.08] on ARKit video and -.15 [-.20, -.02] on ETH3D, but about 0 on Argoverse 2. Yet removing it perfectly, with the truth in hand and no camera given, gains only about 2.5% on average over five sets (7.1, 1.6, -.1, -.4, 4.3). I suggest closing it on paper.

3. Let the model say when it is wrong. The spread between models does not rank the errors: rank correlation -.29 to .38 per set. The gap to the true lens does (.18 to .63 on 8 of 10 sets), but it needs the lens. Used through a pool of photos, that is idea 1.

### One lens per camera: pool the models' own lens guesses over other photos of the same camera (own estimate 40%, 2.5 GPU h)

**Idea.** Each member guesses a lens for every photo. Photos from one camera must share one lens, but the guesses scatter from photo to photo. So: take a few unlabeled photos from the same camera at the same zoom, of any places, with no overlap needed. Average the member's own ln focal over them. Give that average back to the member as its known focal. At use time this is one photo plus one stored number per camera. The true lens, EXIF data and measured depth are never used. NOTE: this is not strictly one photo. It is the 'few unlabeled photos from the same camera' case of the angle.

**Why it could add true size.** New information: that several photos share one lens. No member sees this. My arithmetic on stored errors, ten exposed sets, sets equal, ensemble |e| .1185:
- On average about 40% of the error's variance inside a set moves with the photo-by-photo lens guess (76% on DDAD, 1% on HAMMER).
- Pooling the guess over other places cuts |e| by 13.4% (95% interval over places 9.5 to 17, over sets 5.8 to 24.6). The seven sets give 16.0%, the three Gate 1 sets 9.7%. The worst set loses 3%.
- 3 pooled photos give 9.1%, 10 give 12.0%, 30 give 13.1%.
- The TRUE lens gives -3.1% on the same photos, because it breaks RELLIS-3D (-149%) and HAMMER (-36%). There a wrong mean lens and a wrong mean size cancel. Pooling removes only the scatter and keeps that balance.
- Control: the scatter of another photo of the set makes things 10.5% worse.
- Without the two driving sets 8.6% is left.

**Differs from.** A close relative exists, and I say so plainly. The same-camera half of camera-1 (round 3) was killed at 4.8% [-0.6, 9.6] against a bar of 5, on ETH3D and ARKit only. What is different:
(1) Ten sets instead of two.
(2) Used at test time, not as a training loss.
(3) The mean guess is kept on purpose, because it balances the size error. Nobody had noted that it beats the true lens.
(4) It goes in through the model's own known-focal input.
It is not X4.3/K40, which borrows a focal from another model. It is not X9.2, which pools the sizes of several photos of one place. If the lead counts it as the same idea, it is a request to reopen a kill that missed its bar by .2 points.

**Kill test.** Step A, implementation check, exposed data. My ten-set number is an approximation: it takes each photo's response from stored runs with the true camera. Run the real thing. Pool each member's predicted focal over 10 random photos from OTHER places, then run predict.py with --focal and regime S (already in the code). Use the ten sets plus ARKit video and Argoverse 2. This only checks the arithmetic, since I have seen these errors.
Step B, the deciding look: cameras that were never scored. About 8 camera groups, 100 photos each: OctoSense (Philadelphia side), ORAD-3D, M3ED car and robot dog, EventKitchen (two cameras), ACME (up to three, rough calibration). Three runs per member: no camera, pooled guess, true camera.
Report the true camera and a pool taken only from the same clip beside it.

**Marks.** Step A: at least 8% lower mean |e| than the ensemble on the ten sets, and no set more than 5% worse. Below 5%: kill.
Step B, camera groups equal, interval drawn over camera groups: at least 8% lower |e| than the frozen ensemble, lower end above 0, at most one group more than 5% worse. KILL below 5%. Between: not shown.
Also fixed now: if the true lens beats the pooled guess in every new group, it may only be called a stand-in for missing EXIF data.

**Data.** Step A: in hand. Step B: OctoSense (MIT), ORAD-3D (Apache 2.0 by its README), M3ED (CC BY-SA 4.0), EventKitchen (CC BY 4.0), ACME (CC BY 4.0). Our dataset file marks them open and not named in the five model papers. They are listed as TRAINING, and I found no training on them so far. The lead would have to move them to test for good. Take single frames, a few GB. Member weights stay non-commercial.

**Closest work.** CalibAnyView (arXiv 2605.14615, page read through the fetch tool): shares one focal over the frames of a sequence and reports better calibration; it does not test metric depth. MegaSaM (2412.04463, search summary only): starts from the median UniDepth focal over a video. So pooling a focal is common in video work. I found no paper in four searches that shows single-photo size gains from it, or that the models' own mean guess can beat the true lens. Novelty: weak to moderate.

**Likely failure.** On new cameras the scatter may be small, or one clip may share one wrong guess. On ARKit video the gain is .2% [-5.0, 4.8]; on ETH3D indoor it is -4% with five scenes. A pool from very mixed places also moves toward the true lens and loses the balance: the ten-set gain is 10.1% if half of the mean lens error goes, 4.9% if three quarters go. Most likely objection: 'phones store the focal, and this is no longer one photo'. I give only about 1 in 10 that it is accepted as a new single-photo method. The 40% is for the 5% gain alone, and I found the effect after looking at many cuts.

### Teach one photo the camera's mean guess: same-camera lens targets for a small lens reader (own estimate 5%, 1.5 GPU h)

**Idea.** The strict one-photo version of idea 1. Collect unlabeled photos in groups of one camera over many places. The target for each photo is the group's mean ln focal guess of the frozen ensemble, not the true focal. Train a small lens reader on it. At use time it reads one photo and gives the ensemble its lens. No measured depth and no recorded focal is needed, only 'same camera'.

**Why it could add true size.** The target holds something no single photo shows its model: what the same camera looked like elsewhere. It teaches which content fools the lens guess. It adds no metres; it removes a part of the error that is not forced by the photo. Dose from stored errors, ten sets: removing a quarter of the scatter gives 4.8% [3.9, 5.8], half 8.7% [6.8, 10.5], all 13.4%. It also avoids what stopped C1-type training: depth sources are few (17 counted, 25 wanted), while groups of unlabeled photos from one camera can come from very many cameras.

**Differs from.** camera-1's training half, never trained: that was a spread loss that needs dolly-zoom pairs so it does not collapse. Here the target is a fixed number, so nothing can collapse and the balance with size stays.
distillation-2, dropped: its teachers saw the TRUE focal, which hurts on RELLIS-3D. Here the target is the ensemble's own mean.
X2.12 and X4.3: focal learned or borrowed from photos that record it.
The Gate 2 student: size labels from overlapping views.
K5 and S9: tried to foresee the size error itself, which needs measured depth.

**Kill test.** Only after idea 1 passes step A. Take 4,000 C1 training views, grouped by camera, with at least 20 places per group. Run the four members once to get their lens guesses. Target: guess minus the camera's mean guess. Fit K3's small head on K3's stored features (DINOv2, SigLIP 2). Test on the exposed dev half of ten sets, whose cameras it never saw: subtract the predicted scatter times .65, the response fixed from the earlier dev half, and score the ensemble's |e|. Control: the same head trained with camera groups shuffled.

**Marks.** PASS: at least 5% lower |e| than the ensemble on the dev half, interval above 0, at least 3 points better than the shuffled control, no set more than 5% worse. KILL: under 2%. Between: no prototype.
Prototype after a pass: at least 60 camera groups, trained trunk, same marks. Then new cameras as in idea 1, step B.

**Data.** Kill test: in hand (C1 training views, K3 features, exposed dev half). Prototype: ordinary flat photos from Panoramax, grouped by contributor and camera model (CC BY-SA 4.0 or Licence Ouverte 2.0 by our notes), about 5 GB, no login by our notes. Contributors must differ from those of K11.

**Closest work.** Depth Pro 2 (2611.26603, from our notes): an own focal network trained on about 92 million photos with recorded focal. CalibAnyView (2605.14615) for shared lenses. FUMET (2312.04530): one constant per camera, there its height, as a training signal in driving. I did not find a target made from a model's own mean guess per camera, in one search aimed at it.

**Likely failure.** Averaging four models already took out the easy scatter, and what is left may not be visible in one photo. Frozen features have failed to carry over every time here (S9, K5). A focal network trained on 92 million photos gave only 4.3% [-1.8, 10.2] when borrowed at half weight (K40). A kill would speak about frozen features only.

## Angle: papers
The newest public work holds no ready answer. I found one new source of true size and one new way to check size, both with low odds.

1. **Buyers' photos with the maker's dimensions (3%).** This is the only idea here that brings in new metres, from many homes and phones. Its first check costs nothing: K2 already prints the slope it needs. Everything after that waits for the owner, because the photo set states no licence.
2. **Scan judge (1%).** A 3D encoder trained on scans in metres says whether the ensemble's shape looks too large. It costs 1 GPU hour on data we have. It is worth running mainly for the paper, since it measures how much size shape alone holds.

The strongest published hint is MAGE: with the same start and the same photo count, better size labels helped and more old labels did not. That favours new sources of metres over new networks.

**My advice:** read K2's slope first. If it fails the mark, drop idea 1 without asking the owner for anything. Neither idea is a reason to delay the paper.

**Dropped or missing:** I give two ideas, not three, because I found no third one worth a test. The newest public work offers these other routes, and I reject each:

- **Generated video as a clock (gravity, walking pace).** Generated objects fall too slowly (2512.02016), and generated clips run at a wrong hidden frame rate (2603.14375). The clock itself is unreliable.
- **3D box detectors such as WildDet3D (2604.08626).** It has 3.7 million checked boxes, but the depth behind the candidate boxes comes from MoGe-2, and the size ranges come from a language model. That repeats errors we already share.
- **MAGE's agent used directly at test time.** It accepts only 7.1% of single photos. Over all photos it scores 13.93 against 14.36 for MoGe-2, about 3%.
- **Size from satellite pictures (2606.08205).** It needs a satellite picture of the place, so it is no longer a single photo.
- **Size from lens blur, new versions (2611.26072, 2611.32970).** They need a second photo or a focus series.
- **Larger models of the same kind.** MoGe-3's own page gives 15.0 for the large model and 15.8 for the giant one (relative error, lower is better).

### Buyers' photos with the maker's dimensions (own estimate 3%, 19 GPU h)

**Idea.** Shoppers post phone photos of a product in their own home, and the shop page gives that product's exact length, width and height. Use these pairs as size labels for training.

Label chain:
1. Find the product in the photo with an open mask model, using the listing title and the catalogue picture.
2. Measure it in MoGe-2's map before the size number is applied.
3. Divide the stated sizes by the measured ones. The result is the photo's size number S.

Train the C1 size branch on S only. Leave out the product's own name and text, and leave out photos with faces.

**Why it could add true size.** The metre comes from the maker. It does not come from a depth sensor, a depth model or a language model's guess. No model paper I read uses it.

- **Many sources.** Every photo is another home and usually another phone. The label varies inside the set because products differ, so a network cannot explain it with 'this looks like data set X'. That shortcut is what sank C1.
- **Right distance.** It covers rooms and table tops, which hold about .63 of the ensemble's error on the dev half (X5, section 4.3).
- **Outside support 1.** MAGE used the same start and the same photo count. Object-size labels cut its error from 12.64 to 10.88, while more of the old labels did nothing (repo notes on 2612.17342).
- **Outside support 2.** On catalogue photos, vision-language models miss the longest side by 8 to 19 cm. Knowing only the product type misses by 26 cm (2611.39015). So a photo does show more than the type.

Limit: S fixes the size part only. The focal error stays.

**Differs from.** - **MAGE and B3:** there a language model names the thing and gives a size range. Here the exact product and its size are on record.
- **X1.6:** catalogue products are rendered into measured rooms. Here the photos are real.
- **X3.9 (printed rulers) and X7.1 (dig rods):** flat close-ups, or one kind of scene with a rod. Here it is ordinary homes, at far larger number.
- **X2.4:** a few regulated things. Here any product counts.
- **X5.3:** it was parked for lack of 25 sources. This may offer thousands of phones.
- A search of the repo for review photos, marketplaces and sellers found nothing.

**Kill test.** **Gate 0, no download, 0 GPU hours.** Read the slope that K2 already prints as report-only: error of the untouched photo against (ln object height minus class mean). It asks whether models treat a big chair as an average chair that stands closer. If they do not, exact sizes have little to teach.

**Gate 1, about 2,000 photos and .4 GPU hour, only after the owner's yes.** Take 800 products, each photographed by at least two different buyers.
- (a) Label noise without any truth: compare the ratio of two sides in the map with the stated ratio.
- (b) d = ln(product size in the ensemble's metric map / maker's size). How much of the spread of d repeats between two buyers' photos of the same product? Only an error tied to the thing can be learned from the thing.
- (c) Forecast d from frozen features on product types left out of the fit.

**Marks.** **Gate 0 PASS:** mean slope over the five models at most -.25, upper end of the interval below -.05. **KILL:** the whole interval lies above -.10. In between: no support, stop.

**Gate 1 PASS, all three:**
- side-ratio spread at most .12;
- repeated share of d at least .30, lower end at least .15;
- forecast at least 5% better than one constant on left-out product types, interval above 0.

**Gate 1 KILL:** ratio spread above .20, or repeated share with its upper end below .15.

**Prototype:** mark P2s, and at least 3% better than the same photos with the stated sizes shuffled inside each product type. **After that:** mark F.

**Data.** **Gate 0:** K2's own output, in hand once K2 is scored.

**Main source:** Amazon Reviews 2023 (571.5 million reviews, 48 million items). Reviews carry links to buyers' photos. Item records can carry 'Product Dimensions'. The share of items with dimensions and of reviews with photos is unknown to me.

**Licence is the main obstacle.** Neither the project page nor the data card states a licence. The photos belong to the buyers. The image server's robots file shuts out two AI crawlers by name (GPTBot, CCBot), though not others. So the owner, and perhaps the university, must say yes first. Nothing may be fetched before that.

**Fallbacks:**
- Amazon Berkeley Objects, CC BY-NC 4.0, also waiting for the owner. Catalogue pictures only, so good for checking the chain.
- Open Food Facts images, CC BY-SA, no account. Mostly close-ups of packs, so weak.
- A later outdoor arm: VMMRdb (291,752 user photos of cars with make, model and year; no licence found) with Transport Canada's open vehicle dimension tables.

**Closest work.** - MAGE (arXiv 2612.17342): objects of known size as labels, found by a language model with web search, about 1.44 dollars per image.
- Sizing Up Vision-Language Models (2611.39015): size guesses on catalogue pictures.
- EMMa (2305.14352): product listings with dimensions, used to predict mass.

Two searches found no work that trains metric depth from buyers' photos with stated dimensions. That is weak evidence of novelty. The principle, objects as rulers, is published. Only the source is new.

**Likely failure.** First, permission: I give it about an even chance that the photos may not be used.

If they may, the likely death is that the branch learns products at arm's length and the gain does not carry to rooms and streets, as with C1 and WildMoGe. Label noise adds to that: half-hidden products, wrong size variants, and package sizes given in place of product sizes.

Hours: kill .4, label making about 7 for 40,000 photos, prototype 6.4, full run 5.

### Scan judge: a 3D encoder trained on scans in metres checks the size (own estimate 1%, 9 GPU h)

**Idea.** Some new encoders learn from 3D scans, not photos: Sonata, Concerto and Utonia. Feed the ensemble's own 3D point cloud to such a frozen encoder at nine sizes from half to double. A small head says how many times too large the cloud looks. Its answer corrects the ensemble with a weight fixed on training places.

**Why it could add true size.** These encoders were trained on about 140,000 indoor scans (Sonata's count). Concerto's example code cuts the cloud into cells of .02 units, so 2 cm if the cloud is in metres. The Utonia authors say scene size was jittered by only 10% in training. A chair or door 25% too large should therefore look odd to the encoder.

No ensemble member looks at its own shape in metres: MoGe-2's size head never sees the map it multiplies.

The judge acts on the ensemble itself, so the 1/5 cap of a fifth member does not apply. Rooms hold .40 of the error on the dev half.

**Differs from.** - **physics-1:** plane heights set by hand (-8.1%). Here the sense of size is learned from scans.
- **PMCN:** scored candidate sizes by surface texture. Here only 3D shape is used.
- **X2.8 metre loop:** feeds metre numbers into MoGe-2's photo features. Here the encoder never learned from depth photos.
- **X1.9:** other photo encoders. This one reads points.
- **K46 room reader:** needed hand-drawn boxes and class names, and was closed. This needs neither, and its step 0 answers part of the same question: how much size does shape alone hold?
- The repo does not mention any of the three encoders.

**Kill test.** **Step 0, perfect shape, .4 GPU hour.** Take the measured or rendered depth of indoor training places (Hypersim, PanoInfinigen, ARKitScenes, indoor MetricScenes) and turn it into clouds. Multiply each by a random factor from half to double. Train the head to name the factor, with one family left out each time. Judge on Hypersim and PanoInfinigen, which are not in Sonata's scan list; ARKitScenes is. Run with and without colour.

**Step 1, the ensemble's shape, .6 GPU hour.** Same head, one look at the rooms of the exposed dev half, using Block B's stage 1 rule.

**Control:** the same head on simple numbers (plane heights, areas, room extent).

**Marks.** **Step 0 PASS:** spread of the named factor at most .15 on both left-out families, and at least 10% lower than the control. **KILL:** spread above .20 on either. If perfect shape fails, stop there.

**Step 1 PASS:** spread at most 1.5 times the ensemble's, correlation with the ensemble's error at most .3, and at least 80% of the room photos answered. **KILL** otherwise.

**After that:** the correction with its fixed weight must cut the error of all dev photos by at least 5%, interval above 0, and still do so after both sides get their own constant.

**Data.** All photos and depth are in hand. No new dataset is needed.

Weights to fetch: Concerto (39, 108 or 208 million parameters), code Apache 2.0, weights CC BY-NC 4.0, so non-commercial like MoGe-2's. Sonata is the second choice; its weight licence must be checked.

Utonia is a poor fit: it rescales every cloud to a common grain, which works against absolute size.

**Closest work.** - METRIC-GS (2611.06020): finds the size of an indoor reconstruction from doors, furniture and ceiling height. Mean error is 16.6% on 47 ScanNet++ scenes, using whole rooms and many photos.
- AMB3R (2511.20343): a light head that predicts size inside a many-photo model.
- Any3D-VLA (2602.00807): feeds model-made clouds to Concerto for robots and mentions size drift, but does not measure it.

Two searches found no test of whether a scan encoder can tell a wrong size, and none for a single photo.

**Likely failure.** Shape alone is weaker than the photo. One view shows only part of a room, and METRIC-GS needs whole rooms to reach about 17%, while the ensemble is already near 7 to 12% on indoor sets.

The predicted shape is also imperfect, which killed K7. Rooms only, so nothing is gained outdoors.

I would run step 0 mostly for what it tells the paper: how much size shape alone holds, without K46's data problem.

Hours: kill 1, prototype 3, full run 5.
