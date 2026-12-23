# Idea track, batch 2 (X2). Research driver, 2026-12-23

I ran no experiments. Marks are fixed before any score. C1/C2 rules, marks and verdict are untouched, and C1/C2 jobs go first. The common rules, the prototype mark **P** and the full-run mark **F** are those of `X1_ideas.md`, sections 4 and 5.

**Words used**
- e = ln(predicted depth / truth), median per image. S = the one number that turns a relative depth map into metres.
- *Size part* = error in metres per pixel (Z/f). *Focal part* = error in the camera's focal length f. Together they make e.
- [O] = I opened the page through the fetch tool. [S] = seen in a search result only. [N] = our own notes. [M] = from memory, check before use. No paper was read end to end.

---

# 1. First: corrections to batch 1

**Status: adopted by the lead as Amendment 1 (commit 53f5918), before any score.** The boxes in `X1_ideas.md` are the rule. This section gives the reasons, one correction of mine, and one new test.

**The two tests most likely to mislead: K3 (false KILL) and K2 (false PASS).** K1's mark Q2 needed one more line of analysis.

## 1.1 K3 can kill a true idea
A weak frozen head has a noisy error, and noise alone hides shared error. Made-up numbers: 300 photos, ensemble spread .12, of which a .08 part is shared by head 1 and not at all by head 2. The PASS mark is a drop in correlation of .15.

| Spread of the heads' error | Heads do not shrink toward the mean | Weak heads also shrink |
|---:|---|---|
| .17 | drop .32, met in 98% of draws | .29, 94% |
| .23 | .23, 84% | .18, 68% |
| .29 | .18, 66% | .13, 39% |

**Correction.** I first wrote that such a trunk "cannot pass" at .29. That was too strong: it *often misses*. The lead's simulation and mine agree once shrinkage is set equal. Real weak heads usually do shrink, so expect the right column.

**The new KILL rule has low power with 300 photos.** The lead is right. Three ways to raise it:

| Way | Standard deviation of the drop in share, head spread .20 |
|---|---|
| 300 photos, the two heads' noise independent | .14 (KILL needs about .10) |
| 300 photos, 60% of the noise shared, because both heads see the same photos and labels. A paired bootstrap uses this at no cost | .09 |
| **1,300 sites** (simulated), noise independent | **.06** |
| 1,300 sites, 60% shared | .04 |

K3 itself has 330 dev photos from only 198 sites, so its real power is below the 300-photo rows.

More seeds help little: they remove training noise, not what a photo hides from the head.

### K22, new: the same question with several times the sites (X1.9)
> **K22: `experiments/X2/K22/AMENDMENT_1.md` rules wherever it differs from this text.**

> **LEAD'S DECISION, 2026-12-23 10:08 EST, before K3 is scored: agreed**, as a counted second look. X1.9 gets a prototype only after a PASS in K3 or here. Supply in the source index: 865 PanoInfinigen scenes; 857 MetricScenes entries before the MegaDepth part and duplicates are taken out. An independent check of this test is running; its amendments, if any, come before any code is scored.
- **Photos.** One full view per `train` site of PanoInfinigen and of MetricScenes *without its MegaDepth part*. No ensemble member lists these for training (`code/train_overlap.md`). **Count unknown to me:** the records here give only 2,280 training sites over all seven families. By subtraction I expect about 1,000 for these two. Count them first. At 1,000 the standard deviation should be .05 to .08, still enough for KILL.
- **Step choice** on the stop sites, as in K3. They are not scored. No dev or gate photo is opened.
- **Heads.** K3's heads and cached features. Five folds by site, so every photo is judged by heads that never saw its place. The other families stay in every training fold.
- **Ensemble.** Run the four members once on these photos: about 4,000 predictions, .3 GPU hour at an assumed 4 a second.
- **Statistic.** Drop in share, within family, paired bootstrap over sites, against both DINOv2 controls.
- **Not read** if the control's spread is above .20, the MoGe-2 control's interval includes 0, or fewer than 250 sites remain in either family.
- **PASS:** drop ≥ .20 with its lower end ≥ .05, in *both* families, and spread ≤ 1.15 × control.
- **KILL:** upper end below .20 with both families pooled.
- **How it combines with K3.** K3 PASS stands alone. If K3 is "not read" or "not resolved", a K22 PASS lets X1.9 have its prototype and a K22 KILL closes the encoder ideas. If the two disagree outright, X1.9 stays parked.
- **This opens a second door to X1.9, so it needs the lead's yes**, and it counts as a second look. Fix it before K3 is scored.
- **Limit.** New places, but known families. It is weaker evidence than K3 on that point.

## 1.2 K2 can pass for the wrong reason
Low use of a pasted object may only mean the models do not believe pastes. And with an unknown camera, a model can answer a bigger object with a longer focal length, which hides size use in ln Z. Hence the own-photo arm and the second readout on ln(Z / predicted focal). The lead's extra rule, to drop a pair if more than 1% of the old outline stays uncovered, is right.

The report-only slope on untouched photos is biased by about 4% if depth noise is .02 and heights spread by .10.

## 1.3 K1, mark Q2
If every model simply flattens depth steps, their errors agree and nothing interesting is shared. With 20% flattening and private noise of .08 the raw rank correlation is .41 to .54, above the .30 mark, and 0 once the step is taken out.

## 1.4 K6, report only
The detail gain on held-out training sites separates "does not transfer" from "no size information".

---

# 2. One ranked queue, X1 and X2 together

Ranked by new size information × my guess of success ÷ cost. Owner's idea stays first.

| # | ID | Idea | Kill test | GPU h: kill / prototype / full | Status |
|---|---|---|---|---|---|
| 1 | X1.1 | Border-matched swaps between measured photos (owner) | K1 | 2-3 / 9 / 18 | amended, review |
| 2 | X2.8 | **Architecture:** the network sees its own answer in metres and corrects it | K16 | 1 / 8 / 24 | **ready** |
| 3 | X2.2 | 360° street walks with GPS metres | K11 | .2 + CPU / 4 / 18 | **ready** |
| 4 | X2.1 | Photos from one fixed rig: metres up to one unknown constant | K10 | .5 / 3 / 18 | part a **ready**, part b owner |
| 5 | X1.12 | Inertial metres from phone-AR video | K8 | .3 / 3 / 18 | owner |
| 6 | X1.9 | **Architecture:** scale trunk outside the DINO family | K3, K22 | 2.2 / 7 / 20 | amended, review; K22 needs a yes |
| 7 | X1.4 | **Architecture:** region vote head with wrong-size swaps | K2 | 3 / 8 / 24 | amended, review |
| 8 | X2.9 | **Architecture:** unit-typed scale network | K16 | shared / 8 / 24 | **ready** |
| 9 | X1.11 | Throw-away offset per dataset | K5 | .5 / 3 / 9 | building |
| 10 | X2.4 | Things with a regulated size in open photos, with recorded focal | K13 | .5 / 4 / 18 | **ready** |
| 11 | X2.10 | **Architecture:** windows cut in metres, not pixels | K17 | 1.5 / 8 / 24 | after K6 |
| 12 | X2.6 | Audit the metre of rendered worlds | K15 | 0 / 3 / 9 | after K2's detection |
| 13 | X1.10 | **Architecture:** memory of measured region sizes | K4 | CPU / 2 / 6 | after K3 |
| 14 | X2.13 | Swap twins: train on the *change*, not the level | K20 | 0 / 9 / 18 | free with K1 |
| 15 | X1.6 | Catalogue products pasted at listed size | K2 | 0 / 6 / 18 | K2 and owner |
| 16 | X2.11 | **Architecture:** vernier, many-peaked scale from repeated parts | K18 | CPU / 2 / 4 | **ready** |
| 17 | X1.14 | **Architecture:** native-resolution detail branch | K6 | 1 / 4 / 12 | building |
| 18 | X1.13 | Robot-arm and stereo metres (DROID) | K9 | .3 / 3 / 18 | owner |
| 19 | X2.12 | **Architecture:** scale computed from two separate trunks, size and focal | K19 | 3 / 4 / 12 | ready, needs 20 GB |
| 20 | X1.3 | Choose swaps by the models' output (owner) | in K1 | 0 / 3 / with X1.1 | building |
| 21 | X1.2 | Learned swapper (owner), design in section 5.2 | in K1 | 0 / 10 / 30 | gated |
| 22 | X1.5 | Swap tokens and swap back | after K1 | .5 / 3 / 9 | waits |
| 23 | X2.5 | Free surface scans with listed width | K14 | .5 / 2 / with X2.10 | **ready** |
| 24 | X1.7 | Pasted internal standard at test time | in K1 | 0 / .5 / 1 | building |
| 25 | X1.15 | Lens blur with an aperture prior | K7 | CPU / 1 / 3 | building |
| 26 | X2.7 | Gravity: a flying ball gives metres per pixel | K21 | .2 / 3 / 18 | needs video |
| 27 | X1.16 | Home floor-plan metres | paper | 0 / 3 / 18 | owner |
| T | X2.3 | **Test data:** survey photos with a scale stick | K12 | CPU | **ready** |
| - | X1.8, X1.17, X2.14 to X2.17 | size titration; shadow edges; sound; haze; rain and snow; flash | - | - | killed on paper |

**Count for this track:** 34 proposed (17 + 17), 0 tested, 6 killed on paper, 28 live. X2.6, X2.7 and X2.11 pick up earlier untested ideas (contrarian-2, an opening in our review notes, physics-3). X2.12 is the untested "next gate" of round 3.

**What I expect.** Most fail. Best chance of new size information without the owner: X2.2, then X2.4. Best cheap look at a new way to compute scale: K16.

---

# 3. Where else can metres come from?

**A useful fact.** A ruler in a photo gives metres per pixel, not depth. MoGe-2 multiplies its whole point map by S, sideways lengths included. So a ruler's length in the map gives S directly, **without knowing the focal length**. The focal part of the error stays, unless the photo records its focal.

| Source | What fixes the metre | Label for one photo | Error I expect | Verdict |
|---|---|---|---|---|
| Fixed-lens stereo phone | lens spacing, 12 mm | the photo's S up to one constant for the whole set | 3 to 6% | **X2.1** |
| 360° street walks | GPS track | S from reconstruction scaled by GPS | 2 to 4% | **X2.2** |
| Survey photos with scale stick | printed feet | size at the stick; carried to the same view without it | 1 to 3% | **X2.3** |
| Signs, plates, keyboards, balls | regulation or standard | S from the thing's length in the map | 2 to 5% | **X2.4** |
| Free surface scans | width listed by the maker | metres across a texture crop | 5 to 10% | **X2.5** |
| Repeated tiles, panels, bricks | building modules | S from the pitch | 2% when it works | **X2.11** |
| Flying balls | g = 9.81 m/s² | metres per pixel = g / (pixel acceleration) | 5% | **X2.7** |
| Robot wheels, FrodoBots-2K | wheel radius, unknown but fixed | as fixed-lens stereo | 3 to 6% | second source for X2.1 |
| VR180 video | lens spacing near 63 mm, assumed | S | 5 to 10% | **already in our training** (Stereo4D part of MetricScenes) |
| National laser survey (France) | survey | check on X2.2; from the air it sees fronts of houses badly | - | check only |
| Sports pitches | rules of the game | camera and ground plane | 1 to 2% | held: open sets are mostly broadcast football |
| Stairs | 2 risers + 1 tread is about .63 m [M] | S from step shape alone | 4% | held: too rare |
| Iris, about 11.7 mm across [M] | biology | S for close portraits | 5% | held: portraits only |
| Walking pace | step length | S for walking video | 8% | held: weak-supervision-2 |
| Digging photos with ranging rods | printed bands | as scale stick | 2% | no open set found |

## X2.1 One fixed rig: metres up to one constant
- **Idea.** Some sets have a perfect ruler with an unknown length: the same lens spacing or the same wheel in every recording. Train on them with one learnable constant per rig, thrown away afterwards; measured sets supply the absolute metre.
- **How it becomes a label.** Take a stereo pair with disparity d. If the ensemble's depth is Z_ens and its error is e, then `d = (f·B·exp(e)) × (1/Z_ens) + c`. Fit slope and offset. **ln(slope) = ln(f·B) + e.** So each pair gives the ensemble's own error, up to one constant for the whole set. The free offset c absorbs the phone's per-photo re-centring. Measure d as a share of picture width, since the set has two picture sizes.
- **Source.** Holopix50k: 49,368 stereo photos taken by phone users, mostly on one phone model with 12 mm rear and 5 mm front lens spacing; the camera app re-centres each pair [O, [2003.11172](https://arxiv.org/abs/2003.11172)].
- *Example.* With f about 1,000 px (assumed): 12 px at 1 m, 4 px at 3 m, 1.2 px at 10 m. A scene from 1 to 3 m has 8 px of relief; .2 px of matching error is about 3%. Good near, useless far. Near is where our errors are largest.
- **Closest work.** "Camera Height Doesn't Change", [2312.04530](https://arxiv.org/abs/2312.04530) [S]: constant camera height plus car sizes, driving only. Training on web stereo up to scale and shift, [2306.02878](https://arxiv.org/abs/2306.02878) [S], throws the scale away. Not found: keeping it up to one constant per device.
- **True size.** Yes: thousands of new places whose size order does not come from how things look.
> **K10a: `experiments/X2/K10a/AMENDMENT_1.md` rules wherever it differs from this text.** K10a is dropped.

- **K10a, on data we have, CPU.** K5's cached features and ridge. For each pair (hidden family u, test family h): (i) train without u; (ii) with u in metres; (iii) with u multiplied by an unknown constant and a free offset. **PASS:** (iii) keeps ≥ 60% of (ii)'s gain over (i). **KILL:** < 30%. **Not read** if (ii) itself gains under 3%.
- **K10b, 1,000 pairs, .5 GPU h, after the owner's yes.** Usable = fit residual ≤ .3 px and disparity range ≥ 4 px. Separate rear and front pairs by the two clusters, .88 apart in ln. **PASS:** usable ≥ 40%; the same number from two halves of the pixels agrees with sd ≤ .06; its spread over photos ≥ .10. **KILL:** usable < 25%, or half-to-half sd > .10.
- **Prototype 3 h, full 18 h.** Marks P and F. Report near-range sets alone.
- **Danger.** One phone is one camera. Use C2's virtual cameras on it, and cap its share of training at one family.

## X2.2 360° street walks with GPS metres
- **Idea.** Panoramax is an open street-photo collection. Reconstruct 360° photo tracks, take the metre from the GPS track, and cut virtual photos with any lens and tilt from them.
- **Why 360° matters.** Our multi-view labels failed partly because the focal length found from driving video was wrong on about half the logs [N]. A full 360° photo has no unknown focal.
- **Source.** The search interface answered without login. The samples I read carry GPS, camera model, field of view, a track number and licence (CC BY-SA 4.0) [O]. Wikipedia gives over 105 million photos in May 2026, and Licence Ouverte 2.0 for the French mapping agency's part [O].
- **Closest work.** Mapillary Planet-Scale Depth (ECCV 2020) [S]: GPS-scaled reconstruction for 750,000 street photos. UniDepthV2 trained on it [N]. So the recipe is published; the new part is 360° tracks, virtual cameras and a set anyone can open.
- **True size.** Yes, for outdoor places seen on foot or by bike. The ensemble's |e| is .136 on ETH3D outdoor and .148 on DIODE, against .026 on driving data it knows.
> **K11: `experiments/X2/K11/AMENDMENT_1.md` rules wherever it differs from this text.**

- **K11, CPU plus .2 GPU h.** 120 tracks, at most 2 per contributor, at least 8 camera models. 60 to 120 photos a track, spherical camera model. Mark P1: ≥ 50% of tracks place ≥ 80% of their photos. P2: scale from the odd and even GPS points, and from the two halves of the track, agrees with sd ≤ .04. P3: the ensemble's |e| on virtual views ≥ .10 with spread ≥ .08. **PASS:** all three. **KILL:** placed < 30%, or sd > .08, or |e| < .06.
- **Prototype 4 h, full 18 h.** Marks P and F. Control: the same virtual photos labelled by the ensemble instead of GPS.
- **Missing.** Indoor. This does nothing for near range.

## X2.3 Survey photos with a scale stick: use as test data
- **Idea.** United States building surveys photograph many buildings with a marked stick in view. The Library of Congress search returns **3,419 hits for "with scale"** and 580 for "scale stick" [O]. Some captions say the photo repeats another one "with a scale added" [O], and the survey's rules ask for a front view with and without the stick [S].
- **Why it matters.** The view *without* the stick is an ordinary photo with a known size. It is black and white, on large film, from hundreds of places. It is in no training list I read.
- **My advice: keep it for tests, not training.** Fresh test places are our scarcest resource. It scores the size part only, since the focal is not recorded.
- **K12, CPU, no model is run on it.** 150 random photos, which are then used up; the rest stay closed. **PASS:** stick ≥ 40 px and readable in ≥ 50%; two parts of the stick agree with sd ≤ .03; ≥ 15% have a twin without the stick; ≥ 400 usable places projected. **KILL:** usable < 30% or < 150 places.
- Also check on *training* photos that turning them grey moves MoGe-2's scale by ≤ .02 (median) and the ensemble's by ≤ .02.

## X2.4 Things with a regulated size, photos with a recorded focal
- **Idea.** Use only things whose size is fixed by rule or standard, in freely licensed photos that record their focal length. Such things include stop signs, number plates, computer keyboards (19.05 mm per key [M]), sports balls and shipping containers.
- **Why it may work where B3 failed.** B3 guessed typical sizes and used the ensemble's focal, whose error moves with its depth error (.70). Here size is known to about 1% and the focal is recorded. Rulers are used for *labels only*.
- **Closest work.** MAGE, [2612.17342](https://arxiv.org/abs/2612.17342) [O, first part]: a language model picks objects and sizes, focal is estimated, photos come from five video sets. Number plates for ranging, [2607.00319](https://arxiv.org/abs/2607.00319) [S]. New part: exact standards, recorded focal, thousands of cameras. Moderate at best.
- **True size.** Yes, over many cameras and countries.
> **K13: `experiments/X2/K13/AMENDMENT_1.md` rules wherever it differs from this text.**

- **K13, .5 GPU h.** *Chain test on data we have:* stop signs in Argoverse 2 training sites. The US rule is 30 inches, or 36 facing several lanes [S], so sizes should pile up at .762 and .914 m. **PASS:** ≥ 60 signs; spread inside each pile ≤ .04; S read from the sign through MoGe-2's map agrees with laser S, sd ≤ .08. **KILL:** sd > .12. *Supply:* metadata of 3,000 Wikimedia Commons photos from ten categories. Need ≥ 15% with focal and camera model and ≥ 60 camera models. In one sample of 10 files, 2 had a focal [O].
- **Prototype 4 h, full 18 h.** Marks P and F. Control: same photos with sizes shuffled between classes.
- **Privacy.** Measure plates, never read or store their text.

## X2.5 Free surface scans with listed width
- **Idea.** Scanned materials come with their real width. They teach "how many metres does this patch of wall cover?" with no camera and no dataset look attached.
- **Source.** MatSynth: over 4,000 materials, CC0 or CC BY, but only **358 with a physical size** [O]. ambientCG is CC0, yet only 1 of the 13 entries I could read had a size [O]. Poly Haven lists sizes and its files are CC0, but its site terms forbid data mining without permission [O], so do not pull from it.
- **Closest work.** Scale from surface texture in bridge inspection [S].
- **Against it.** PMCN's texture ruler did not carry over to new sets [N].
- **K14, .5 GPU h.** Train a crop → metres network on rendered scans. Test on flat patches of measured training photos. **PASS:** within-family rank correlation ≥ .25, and ≥ .10 above the same network trained on shuffled sizes, in ≥ 3 of 5 families. **KILL** otherwise.
- **Prototype 2 h:** as pre-training for X2.10 or X1.14; must add ≥ 3%.

## X2.6 Audit the metre of rendered worlds
- **Idea.** A rendered room is exact in its own units, but a designer chose how tall its doors are. Measure standard things in our rendered training families and correct their labels where they are off.
- **Why it matters.** Four of C1's seven training families are rendered, and K2 covers three of them. In MoGe-2's own mix, rendered metric sets hold 39% of the weight [N].
- **For it.** Our checkers already found one TartanAir world 1.1 to 1.3 times too large and left it out (`experiments/R4_final/PROTOCOL.md`, Amendment 3). I found no record of a check of the others with standard things.
- **Against it.** With true focal, MoGe-2's bias is within .013 on six of seven sets [N].
- **K15, no extra GPU.** Reuse K2's detections and measured heights, adding the word "door". Offset b = median ln(height in rendered family / height in ARKitScenes and MetricScenes), per class, then over classes with ≥ 15 objects on both sides. **PASS (act on it):** |b| ≥ .08, interval off 0, in ≥ 1 of Hypersim, PanoInfinigen, TartanAir. **KILL:** |b| < .05 in all three.
- **Prototype 3 h.** C1 recipe with corrected labels. Pass P, *and* beat simply dropping the bad family.

## X2.7 Gravity
- **Idea.** A ball in free flight falls at 9.81 m/s². Metres per pixel at its distance = 9.81 / (its acceleration in pixels per s²), with no focal needed. The label goes to a frame of the same fixed shot *before* the ball appears.
- **Closest work.** Person height from free fall, [1909.02211](https://arxiv.org/abs/1909.02211) [S]; [2108.08844](https://arxiv.org/abs/2108.08844) [S]. Not found: as labels for a depth model.
- **K21, .2 GPU h.** 40 open-licence clips with basketballs (a second ruler, 24 cm [M]). **PASS:** the two rulers agree with sd ≤ .08 in ≥ 50% of clips, and ≥ 1,000 fixed shots can be found. **KILL** otherwise. I doubt the supply.

## Killed on paper
- **X2.14 Sound.** Sound covers 11 m in one video frame, so delay helps only far away. Room volume from speech is good to about a factor of two [S, [Genovese 2019](https://www.microsoft.com/en-us/research/?p=582358)], which is ln 2 / 3 = .23 in length, and a photo shows only part of the room.
- **X2.15 Haze with weather-station visibility.** At 20 km visibility, 50 m of air removes 1% of the light. Only useful over kilometres.
- **X2.16 Rain and snow streaks.** Fall speed varies several-fold with drop size [M].
- **X2.17 Camera flash.** Brightness falls with distance squared, but the room light and surface colour are unknown, so no metre comes out.

---

# 4. Architectures that change how scale is held or computed

**What MoGe-2 does now.** One token goes through a small network and gives one number, S (`v2.py`, `scale_head(cls_token)`). **That head never sees the point map it multiplies.** It cannot notice that its answer makes a door 2.9 m tall.

| ID | Scale is ... | Can express, MoGe-2 cannot | Our result that argues against it |
|---|---|---|---|
| X2.8 | a fixed point: the answer that needs no more correction | "at my current answer this chair is too big" | PMCN, which scored candidate scales: .157 against .118 untouched |
| X2.9 | a ratio of learned metre constants to lengths in the picture | exact rule: map × c gives S ÷ c; every metre sits in a table one can read | B3: object sizes repeat the ensemble's error (.79); S7 |
| X2.10 | which window size "looks right", with the input cut in metres | the same chair at 2 m and 8 m is the same input | PMCN's rectified ruler; crop fusion; zoom consistency |
| X2.11 | a curve with many sharp peaks | "either .30 or .60 m per tile, nothing between" | MAGE accepts rulers in 7.1% of photos; B3 coverage .32 |
| X2.12 | computed: size part × focal part, from trunks with different data | errors in one cannot hide in the other | an outside focal made NYUv2 worse; true focal hurt RELLIS-3D |

**Why PMCN does not settle X2.8 and X2.9.** It had 84 groups, texture spectra and a head of about 5,000 weights. C1 has 2,295 training sites, and here the evidence is what things *are* plus their size. If K16 fails, that excuse is gone and I would close the family.

## X2.8 The metre loop
- **Idea.** Give every image token its distance, width and height above the lowest surface *in metres at the current guess*, then predict a correction to the guess. Start from a random guess (sd .5 in ln), repeat four times, and train every step to land on the truth.
- **Closest work.** Iterative scale refinement with motion sensors, [2509.19713](https://arxiv.org/abs/2509.19713) [S]; ScaleDepth, [2407.08187](https://arxiv.org/abs/2407.08187) [S]; scale from captions, [2410.02924](https://arxiv.org/abs/2410.02924) [S]. Not found: a loop that restores a disturbed global scale from one photo.
- **True size.** Uses size evidence better; no new metres.
- **Prototype, 8 h.** Copy of the encoder with the metre codes fed in at layer 12 of 24, against the same network with the codes set to 0. Pass P and beat that control by ≥ 3%. **Full, 24 h,** mark F.

## X2.9 The unit-typed network
- **Idea.** Split features into unit-free ones and lengths. Lengths may only be scaled, compared and divided. Metres enter only through 256 learned constants, and S is a content-weighted median of (constant ÷ length).
- **Closest work.** Exact units equivariance, [2204.00887](https://arxiv.org/abs/2204.00887) [S], for physics problems. Not found for depth.
- **True size.** It cannot answer "this looks like dataset X" without choosing a constant for a visible thing, and the table shows which one it chose.
- **Prototype 8 h, full 24 h.** Marks P and F. Control: same size, free arithmetic.

## K16: one test for X2.8 and X2.9, 1 GPU hour, data we have

> **Lead, 2026-12-23:** `experiments/X2/K16/AMENDMENT_1.md` rules over the text below. On hold until X5.2 has a verdict.
- **Input.** Frozen MoGe-2 patch tokens on an 8 × 8 grid, plus cell depth and cell width from MoGe-2's own map. Save the grid tokens; K5 keeps only their mean.
- **Arms, equal size, five seeds:** A tokens only; B tokens and lengths as plain numbers; C the loop; D unit-typed; A′, B′, C′, D′ = lengths taken from another photo of the same family.
- **Target.** S from C1's training sites.
- **Score.** (1) Leave one of the seven families out in turn. (2) Exposed dev half. One look each.
- **PASS, for C and D separately:** ≥ 5% lower |e| than A in both scores, intervals above 0; the gain is gone with another photo's lengths; dev |e| no more than 10% above MoGe-2's.
- **KILL:** < 2% better than A in both. **If B does as well as C and D,** only the plain version goes to the prototype.
- **Limit.** Frozen tokens may be too weak (S9 failed on them). If arm A's |e| is above 1.5 × MoGe-2's in both scores: not read.

## X2.10 Windows cut in metres
- **Idea.** Cut windows .25, 1 and 4 m wide at the current guess, flattened along the surface, and ask an encoder how many times too large each one looks. Repeat with the corrected guess.
- **Closest work.** Learned patch sampling at any size, [2309.13353](https://arxiv.org/abs/2309.13353) [S], without depth. PMCN and the texture ruler [N].
- **True size.** The network no longer has to relearn every object at every distance and lens.
- **K17, 1.5 GPU h, after K6.** Guess offset by −.7 to .7 in ln. All windows are blurred to the coarsest one in the photo, or blur would give the answer away. Control: K6's pixel windows, same encoder and head. **PASS:** photo-level spread ≥ 15% lower than the control, interval above 0, and Block B's Stage 1 rule. **KILL:** < 5%.
- **Prototype 8 h, full 24 h.** Marks P and F.

## X2.11 The vernier
- **Idea.** Hold scale as a curve over 128 steps of ln S. Repeated parts (ceiling panels, tiles, bricks) multiply in a comb of narrow peaks at standard sizes; everything else gives one broad hill. The product picks a tooth.
- **Closest work.** Flattening repeated patterns, [1907.11539](https://arxiv.org/abs/1907.11539) [S], gives shape, not metres. MAGE names bricks among its rulers [N].
- **True size.** Yes, to about 2% where it works.
> **K18: `experiments/X2/K18/AMENDMENT_1.md` rules wherever it differs from this text.**

- **K18, CPU, data we have.** True depth and true focal on real training families and the dev half. Flatten large planes, find pitches with ≥ 5 repeats that beat scrambled copies. Fix the size list before looking. **PASS:** ≥ 12% of photos have a pitch, and pitches within 2% of the list are ≥ 2 × as common as a smooth curve predicts, interval above 1.3. **KILL:** < 6% of photos, or ratio < 1.3.
- **Danger.** 300 and 330 mm are only .095 apart, about the size of the ensemble's error.
- **Prototype 2 h, full 4 h.** Judged on covered photos by Block B's Stage 1 rule, then F.

## X2.12 Two trunks, scale computed
- **Idea.** One trunk learns metres per pixel from depth data. A second learns focal length from photos that only record their focal, which exist in far greater number and variety. Depth = product.
- **Closest work.** Depth Pro, [2410.02073](https://arxiv.org/abs/2410.02073) [S], trains its focal head on separate photo sets; Depth Pro 2 on about 92 million [N]. **Novelty is weak.** I list it because the focal part is the largest removable part we know: 17 to 25% with the true focal on exposed sets.
- **K19, 3 GPU h, 20 GB.** 40,000 photos, ≥ 300 camera models, focal from Panoramax or Commons records; [FlickrExif](https://huggingface.co/datasets/CTU-OU/FlickrExif) lists 356,459 more [O]. **PASS:** added to the ensemble's focal at equal weight it cuts mean |ln focal error| by ≥ 25% *and* |e| by ≥ 5% on the dev half, intervals above 0. **KILL:** focal gain < 10%.
- *Why the bar is hard.* If the ensemble's focal error is .06 and the new trunk has the same error with correlation .3, averaging gains 19%. It needs about .05.

---

# 5. Patch swapping, second look

## 5.1 If errors are real but models disagree about them (Q1 passes, Q2 fails)
**What it means.** The errors are private to each model. Averaging already removes private errors. So swaps can make *one* model better, up to about the level of the average, but should add little to the average itself.

**Best use: X2.13, swap twins.** Show the network two pictures of the same host:
- C = host with the donor tile;
- C₀ = the same host with its own tile and the same colour step at the border.

Train on the **change** between them, with y the predicted and z the measured ln depth:
- outside the tile: `|y(C) − y(C₀)| → 0`
- inside: `|[y(C) − y(C₀)] − [z_donor − z_host]| → 0`

Normal photos keep the level right.

**How it differs from published copy-paste**

| | Published | Swap twins |
|---|---|---|
| Target | depth or label of the pasted picture | the change between two pictures of one host |
| Dataset offset | can be learned | cancels, since both have the same host |
| Seam | hoped to be harmless | in both pictures, so it cancels |
| Size | often ignored | corrected for focal, placed by measured border depth |

Closest: cut-paste consistency for medical images, [2210.00191](https://arxiv.org/abs/2210.00191) [S]; Depth Anything's CutMix, [2401.10891](https://arxiv.org/abs/2401.10891) [S]; depth-aware pasting for face detection, [2512.11683](https://arxiv.org/abs/2512.11683) [S]. Not found: training on the change with a seam twin.

- **K20, free with K1.** D = the inside bracket above. **PASS:** spread of D in arm 5 ≥ .05 and ≥ 1.5 × its spread in arm 2. **KILL** otherwise: what is left is label noise.
- **Prototype, 9 h.** Twins; the same swaps with ordinary targets (X1.1); plain CutMix. Pass P *and* beat ordinary targets by ≥ 3%. **Kill** if not.
- **Full, 18 h.** Mark F. **I expect it to miss F** for the reason above. If it beats C1 alone by ≥ 8%, report it as a better single model and nothing more.

## 5.2 If everything passes: the swapper
Use the amended Q2. The random-swap prototype must have passed first.

| Part | Design |
|---|---|
| **Input** | Host: 8 × 8 grid of frozen DINOv2-B features and measured ln depth. Candidate: K1's list of swap numbers, donor tile feature, feature of the host ring around the tile |
| **Output** | One score for each of 64 candidates, plus "no swap". About 1 million weights. **It chooses; it never paints pixels** |
| **Reward** | \|D\| of the depth network's running average copy, minus \|D\| of the seam twin, cut off at .30 |
| **Validity** | Only candidates that pass K1's geometry, border and colour rules enter the list. Drop a donor tile if all five models disagree with its measured depth by > .10 in the same direction on the *untouched* donor: its label is suspect |
| **Seams** | Seam probe retrained at each refresh. If its AUC on chosen swaps is > .05 above random swaps, the visible ones lose their reward |
| **Against collapse** | No candidate more than 4 × as likely as under random choice. No donor photo above .5% and no donor place above 3% of chosen swaps. Batches: 50% normal photos, 25% random swaps, 25% chosen |
| **Against unlearnable swaps** | Group swaps into 50 kinds. A kind whose loss has not dropped 10% after 200 visits loses half its weight. This stops it from hunting label errors |
| **Learning** | Not a min-max game. The swapper is fitted by plain regression to the reward of logged swaps, then samples by softmax. No gradient passes between the two networks, so they cannot chase each other |

**Schedule.** 1,700 steps as in C1. Steps 1 to 300: random swaps only. Refresh at 300, 500, ... 1,500: 2,000 new random swaps, two pictures each, about 7 minutes at 10 images a second.

**Cost.** About 5 GPU hours a run (4 training, 1 refreshes). Prototype: swapper, and a swapper with **shuffled rewards** (same concentration, no knowledge); random swaps come from X1.1. 10 hours. Full: swapper and random, 3 seeds, 30 hours. This replaces the 6 and 18 hours in batch 1.

**Marks.** Beat random swaps *and* shuffled rewards by ≥ 3% on the dev half, intervals above 0. Void if the effective number of donors falls below half of random's. Then F.

**Closest work.** PAIRED, [2012.02096](https://arxiv.org/abs/2012.02096) [S], shows why a plain opponent makes unsolvable tasks and rewards the gap between two agents instead. Learned pasting, [1904.05475](https://arxiv.org/abs/1904.05475) [O].

---

# 6. What to run next

C1/C2 first, then the batch 1 tests already being built.

| Order | Test | Needs |
|---|---|---|
| 1 | K15 and K20 | nothing extra, analysis of K2 and K1 |
| 1 | K22, if you agree | .4 GPU h with the folds, K3's features |
| 2 | **K16** | 1 GPU h, K5's features plus grid tokens |
| 3 | **K11** | CPU on another allowed machine, about 15 GB |
| 4 | K18, K10a | CPU |
| 5 | K13 | .5 GPU h, K2's detector |
| 6 | K12 | CPU, 150 photos, no model |
| 7 | K17 | 1.5 GPU h, after K6 |
| 8 | K14, K19 | 3.5 GPU h, 25 GB |
| - | K10b, K21 | owner; video supply |

**All prototypes still wait for C1's result.** If C1 fails with "family averages only": X1.11, X2.13 and X2.9 first. If "right at home, wrong elsewhere": X2.2 and X2.1 first, since the need is places.

**Guard against luck.** This makes 22 kill tests on largely the same exposed photos. A pass only buys the next stage.

---

# 7. For the owner
1. **Holopix50k:** non-commercial licence, credit to Leia Inc., access can be withdrawn; the people who posted the photos keep their copyright. No form or click found [O]. Please confirm we may use it. K10b waits.
2. **Poly Haven:** skipped. Its files are free, but its site terms forbid data mining without permission. Only worth asking them if K14 passes.
3. **Video for gravity (X2.7):** I expect the supply to need video-site downloads against their terms. Not requested now.

Openly licensed, no account seen, nothing accepted: Panoramax (CC BY-SA 4.0 and Licence Ouverte 2.0), FrodoBots-2K (CC BY-SA 4.0; faces are **not** blurred), MatSynth (CC0 and CC BY), Wikimedia Commons (per file), Library of Congress (check the rights note of each item).

# 8. Requests for the dataset search
- **Training:** any large set recorded with *one fixed rig*, even if its lens spacing, wheel size or camera height is unknown. This opens many sets that were useless before.
- **Training:** 360° video or photo tracks with GPS or a laser, indoors above all.
- **Test:** near-range photos with a tape, stick or laser reading in view or on record. Photo pairs with and without a ruler are ideal.
- Keep the building-survey photos **closed** apart from K12's 150.

# 9. What I could not check
- Library of Congress numbers are search hits. I read captions, not pictures.
- Panoramax: I read two small samples. The share of 360° tracks and of walkers against cars is unknown.
- Sizes marked [M], and expected errors in section 3, are my estimates.
- Dataset and novelty searches were one or two queries each. "Not found" is weak evidence.
- The number check in section 1 used invented data and plain Python, because the shared Python environment named in AGENTS.md is not on this Mac.
- Closed from batch 1: MoGe-2's default token range in the code is 1,200 to 3,600. I did not open the checkpoint's own setting.
