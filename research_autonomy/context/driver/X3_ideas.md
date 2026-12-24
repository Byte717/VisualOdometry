# Idea track, batch 3 (X3). Research driver, 2026-12-23

> **Lead, 2026-12-23:** K25 is ruled by `experiments/X3/K25/AMENDMENT_1.md`.

I ran no experiments. All power numbers come from made-up data (section 7). Marks are fixed before any score. C1/C2 rules, marks and verdict are untouched, and C1/C2 jobs go first. Common rules: `X1_ideas.md`, section 4.

**Words used**
- e = ln(predicted depth / truth), median per photo. S = the one number that turns a relative depth map into metres.
- *Stop sites* = held-out places of C1's own training families. *Dev half* = exposed benchmark photos used for screening.
- [O] = page opened through the fetch tool. [S] = seen in a search result only. [N] = our notes or logs. [M] = from memory. No paper was read end to end.
- Every idea has the owner's five points: **1** why true size, **2** cheapest kill test, **3** pass mark, **4** data, **5** GPU hours (kill / prototype / full).

---

# 1. Read first: four fixes

> **LEAD'S DECISIONS, 2026-12-23 10:56 EST, before any prototype was trained or scored. Where they differ from the text below, this box rules.**
> - **Prototype mark P2s** replaces mark P for every idea in X1, X2 and X3. Two seeds; dev half; sites and sets equal. All must hold: (1) mean gain >= 5% over the best of MoGe-2, C1 and S0, interval above 0, each seed >= 3%; (2) the same three limits after **both sides** get their own constant, each fitted on that model's stop-site errors; (3) stop sites at most 3% worse; (4) any extra control named in the recipe. Kill: mean gain < 3% in (1) or (2). Between: "not shown", no third seed.
> - Why both sides: the driver's version gives the constant to the baseline only. In the lead's simulation (`experiments/X3_mark_simulation.py`, made-up data) a pure offset passes the old mark in 32% of draws, the driver's P2 in 0 to 3% and P2s in 0%; a true 12% gain passes P2 in 22 to 93% of draws and P2s in 93 to 95%. A true 8% gain passes P2s in only about 40%, so "not shown" is not "no effect".
> - **700-step runs and S0** agreed, after C1 has been scored. C2 goes first if C1 passes.
> - **K16's loop arm** starts from MoGe-2's own S plus noise in training and from MoGe-2's S alone in scoring.
> - **HOI4D and WildRGB-D**: judged with MoGe-2, MetricAnything and FoundationGeo only.
> - **WildRGB-D is a screening panel, never training data, never a fresh test.**
> - **K23** agreed. It runs after all five C1 runs end and after the winner is written down, on train and stop sites only.
> - **When C1 is scored**, its error spread relative to the ensemble and its correlation with the ensemble's error are printed as well. Reported only.

**1. Mark P is too easy. Please amend it before any prototype is scored.**

| Rule | A pure offset worth 8.5% passes | A useless change passes | A true 8% gain passes |
|---|---:|---:|---:|
| Old: one seed, one more if unclear | 77% | 17% | 80% |
| **New: two seeds and the constant guard** | **8%** | **8%** | **71%** |

**New mark P2**
- Two seeds. Mean gain ≥ 5% on the dev half, interval above 0, and each seed ≥ 3%.
- The gain must hold against the best of MoGe-2, C1 and the short control S0, **and** against each of these after adding its own best constant. Fit the constants on stop sites only.
- No more than 3% worse on stop sites.
- Kill: mean gain < 3%. Between: "not shown", no third seed.

**2. Runs can be shorter.** C1 is flat after about 510 steps. Use 700 steps: 1.6 GPU hours instead of 3.8. Two seeds then cost less than one long run. One shared control, S0 (section 2), serves all prototypes.

**3. K16, the loop arm: do not start from the truth plus noise.** `X2_ideas.md` says "a random guess" and does not say around what. If it is centred on the truth, the start leaks the answer: 3.7% lower error for nothing. Start from MoGe-2's own S plus noise in training, and from MoGe-2's S alone when scoring.

**4. HOI4D and WildRGB-D are old to two ensemble members.** UniDepthV2 trained on both, and UniK3D's list includes them. The ensemble's error there would look small and wrongly kill a near-range test. Use MoGe-2, MetricAnything and FoundationGeo there.

---

# 2. Recipes ready to start

**Shared settings.** `train_c1.py fit` with the C1 winner's `lr` and `new`, plus `steps=700 warm=95 hold=230 tail=30 every=100`. Batch 8 × 12 = 96, 1,200 tokens, families equal, MAGE's loss, seeds 0 and 1.
- Best step by the mean over the five families with at least 13 stop sites. CARLA has one stop town and TartanAir about four sites (my estimate), so they mostly add noise.
- Save `best.pt` and `last.pt`. No gate site, no judge photo.
- **S0, shared control:** the same call with no change, seeds 0 to 2, 4.7 GPU hours. If S0 is more than 3% worse than the C1 winner on stop sites, use 1,000 steps (`hold=325`) for everything.

## R1. X1.1, border-matched swaps (owner)
- **Code.** Apply `c2_train.patch`. Add a step to `x1_swap.py` that writes one folder per arm in the format of `c2_views.py`: the row keeps the host's family, id and scene, v ≥ 10, and e and al come from frozen MoGe-2 on the swapped picture. Then `vdirs=<arm> virt=.5`. The trainer needs no other change.
- **Swaps.** Two per training frame. Two tiles of 12 × 12 tokens or one of 16 × 16, so donors fill 21 to 24% of the picture. **Reason:** the branch gives one number per photo, so a 3% tile teaches almost nothing. Half of the donors come from another family.
- **Batch.** Half untouched, half swapped. **Loss.** Unchanged.
- **Controls.** S0, and plain CutMix with the same tiles and no border match.
- **Hours.** 1.8 for making the swaps + 2 arms × 2 seeds × 1.6 = **8.1**.
- **Marks.** P2, *and* ≥ 3% better than CutMix.

## R2. X2.8, the metre loop
- **Code.** `class Loop(Branch)`. A hook before block 13 of 24 adds a code to each patch token: Fourier features of ln depth + s, ln cell width + s, and height above the lowest surface × eˢ. s is the current guess of ln S. The map is frozen MoGe-2's, before S. Two-layer MLP, last layer zero at the start, so step 0 equals MoGe-2. New weights: learning rate 1e-4.
- **Training.** s₀ = MoGe-2's ln S + N(0, .5²). Two passes, no gradient between them, blocks 1 to 12 run once. **Loss.** MAGE's loss on both, weights .4 and .6.
- **Use.** Start at MoGe-2's S, four passes.
- **Controls.** S0, and the same network with s fixed at 0: it sees the shape but not the metres.
- **Hours.** 2 arms × 2 seeds × 2.5 = **10**.
- **Marks.** P2, ≥ 3% better than the second control, and starts at ±.5 must end within .03 of each other.

## R3. X2.9, the unit-typed network
- **Code.** `class Units(Branch)`. Each patch token picks among 256 learned constants in ln metres, spread from .02 to 50 m at the start. Vote = ln constant − ln cell width in the map. ln S = weighted median of the votes (a weighted mean in training).
- **Loss.** MAGE's loss + .2 × error of each cell against its measured metres (`x1_trunk.py cells`).
- **Controls.** S0, and a free head of the same size that gets the same lengths as plain numbers.
- **Hours.** 2 × 2 × 1.7 = **6.8**. **Marks.** P2, and ≥ 3% better than the free head.

## R4. X1.11, throw-away offsets
- **Code.** One scalar per family and camera group (picture size, view angle to 5°). In training p + off[g] − mean(off). Learning rate 1e-2, no weight decay. **Off at test time.**
- **Best step.** By the stop error *after each family's mean is removed*. Otherwise the choice punishes the method for doing its job.
- **Control.** S0. **Hours.** 2 × 1.6 = **3.1**. **Marks.** P2. The constant guard is the real test here.

## R5. X2.13, swap twins
- **Code.** The sampler sends a swapped photo C and its seam-only twin C₀ together: 4 pairs in a batch of 8. p = predicted ln S, t = its target.
- **Loss.** Half of the batches: untouched photos, MAGE's loss. Other half: |(p(C) − p(C₀)) − (t(C) − t(C₀))|, Huber at .05, weight 1, with no level loss on the pairs.
- **Limit.** This trains S only. The full depth version needs a small LoRA on encoder and point head (4 hours more), only if K20 passes.
- **Control.** R1's swap arm: same pictures, ordinary targets. **Hours.** **3.1** after R1. **Marks.** P2, and ≥ 3% better than R1.

## R6. X2.2, street walks
- **Code.** None in the trainer. Write each virtual view as an npz with photo, sparse depth and K. `train_c1.py targets` needs only 100 known points. It becomes an eighth family.
- **Data.** ≥ 400 tracks, 5 views each. K11's 120 are not enough.
- **Controls.** S0, and the same views labelled by the *ensemble* instead of GPS. **Hours.** 2 × 2 × 1.6 = **6.3**.
- **Marks.** P2, and ≥ 3% better than the ensemble-label arm.

**All of it: about 42 GPU hours with S0.** A full run is three *new* seeds of the winning arm at the same length: 5 to 8 hours, not 18 to 24. Mark F is unchanged.

## What each recipe becomes after C1

| | C1 passes | Fails: family averages only | Fails: right at home, wrong elsewhere |
|---|---|---|---|
| **Order** | R1, R2, R6, R4, R3, R5 | **R4**, R1, R5, R3, R6 | **R6**, X3.1, R1, R2 |
| R1 swaps | as written | other-family donors only | donors from new places too |
| R2 loop | as written | after R3 | only if K16 passes on *left-out families* |
| R3 units | as written | before R2: its table cannot name a dataset | as R2 |
| R4 offsets | as written | becomes the base of every other recipe | last: offsets are not the problem |
| R5 twins | after R1 | up: twins cancel dataset offsets | low |
| R6 walks | as written | add R4's offset for the new family | first, with X3.1 |

If the audit says "right direction, wrong size", start with X3.2.

---

# 3. The plateau

## What the numbers say

| Step | 170 | 340 | 510 | 680 | 850 |
|---|---:|---:|---:|---:|---:|
| Mean of a0, b0, c0 | .120 | .115 | .110 | .110 | .110 |
| Mean of all five runs | .121 | .115 | .113 | .110 | - |

- **It is not "too slow".** Run b has four times the learning rate of a and lands at the same level. The learning rate was still 82% of its top value at step 850.
- **It is not proof of a floor.** Three set-ups can share one limit, such as the same 2,280 places or the same frozen head.
- **Small changes cannot be seen.** Seeds differ by .004 to .006, and the five-run mean still fell between 510 and 680.
- **Outside warning.** WildMoGe fine-tuned MoGe-2 on MetricScenes for 10,000 steps. Error on its own held-out scenes fell from 35.1 to 26.0, but standard benchmarks stayed flat or got slightly worse (accuracy 87.4 to 84.9) [O, [2606.02379](https://arxiv.org/abs/2606.02379), table columns partly unclear]. Expect the same risk for C1.

**My bet:** mostly too few places, partly a real floor. Slow training and label noise are unlikely to be the main cause, because the rendered families have exact labels. Check their stop scores in `log.jsonl` first. It is free.

## K23. Plateau autopsy (.4 GPU hour, saved checkpoints, after all five C1 runs end)
> **K23: `experiments/X3/K23/AMENDMENT_1.md` rules wherever it differs from this text.**

It must not touch C1's choice of winner. It reads train and stop sites only. Save every prediction per photo; K26 uses them.

| Part | Measure | Reading |
|---|---|---|
| **A. Memory gap** | Error on *training* places, no augmentation, one photo each, against stop places. Both divided by MoGe-2's error on the same photos. R = train ratio / stop ratio, five big families | R ≤ .80: **too few places**. R ≥ .90: not that. Between: unclear |
| **B. Run noise** | Average the predictions of b0, b1, b2; compare with their mean error | Gain ≥ 8%: random run differences matter |
| **C. Floor** | Average C1 with the ensemble on stop places of PanoInfinigen and MetricScenes without MegaDepth | Gain ≥ 5%, interval above 0: **C1 is not at a floor**, since a perfect reader of the photo could not be improved this way |
| **D. Frozen parts** | Ridge from C1's own class token and mean patch token to the target, fitted on training places | ≥ 5% better on stop places: the **frozen head** holds it back |

**Power.**
- A: calls "too few places" by mistake 1% of the time and finds a true R of .70 in 97%.
- D: 2% false, 98% found at a true 10%.
- C: never falsely says "not a floor", but it misses about half of the real cases. So a miss in C is **not** evidence of a floor.

## K24. Do more places help? (6.3 GPU hours, only if A is ≤ .80 or unclear)
- Train on 12.5% and on 50% of the places, two seeds each, 700 steps. Score both on the *other* 50% of the training places, about 1,100, which neither saw.
- **PASS:** the 50% arm is ≥ 6% better (3% per doubling). **KILL:** < 2%.
- **Power.** Useless places pass 6% of the time. A true 8% passes in 69%, or 87% if run noise is lower on 1,100 places than on the 164 stop sites, which I expect.

## Ideas that act on the answer

### X3.1 Many places, one photo each (if A says too few places)
Use every open set for its *places*: one or two photos per place, thousands of places. Robot learning found that success grows as a power law in the number of environments, while more recordings per environment level off ([2410.18647](https://arxiv.org/abs/2410.18647) [S]).
1. **Why true size:** each new measured place is a new, independent tie between look and metres.
2. **Kill test:** K23 A, then K24.
3. **Pass mark:** K24's; prototype P2, and ≥ 3% better than the same number of *new photos from old places*.
4. **Data:** Homes of New York (216 rooms and corners, MIT), SANPO (701 walks), OctoSense (204 spots over 1 km apart), HOI4D (610 rooms), CM-EVS (374 rendered rooms). About 1,700 real new places by the authors' counts. GeoNadir has thousands more, but from the air.
5. **GPU hours:** 6.7 / 6.3 / 5.

### X3.2 Averaged weights, and halfway back to MoGe-2 (if B is large or C1 fails elsewhere)
Average the weights of the three winner seeds into one model. Also take the midpoint between that and MoGe-2. Known to help on shifted data: [2203.05482](https://arxiv.org/abs/2203.05482), [2109.01903](https://arxiv.org/abs/2109.01903) [S]. Not new, but free.
1. **Why true size:** no new metres. It removes what single runs learned by chance about their training places.
2. **Kill test, K25:** two fixed models, no tuning, dev half, after C1's own scoring.
3. **Pass mark:** ≥ 3% better than the mean of the three seeds, interval above 0, with the constant guard. **Kill** < 1%. Useless averaging passes < 1%; a true 3% passes in 50%.
4. **Data:** none.
5. **GPU hours:** .2 / 0 / 0.

### X3.3 Open readout (if D says the head) (architecture)
S now comes from one token through a frozen head trained for older features. Let a small attention layer read *all* tokens and predict a spread of ln S, with the head free to learn.
1. **Why true size:** size evidence sits in small regions; one token must squeeze it all through.
2. **Kill test:** K23 D.
3. **Pass mark:** K23 D ≥ 5%; prototype P2.
4. **Data:** C1's.
5. **GPU hours:** 0 / 3.1 / 5.
- **Against it:** S9 found no gain from new heads on *frozen* features. Here the features learn too.

### X3.4 Give back the hard photos (astronomy: selection effects)
Astronomers correct for surveys that only list bright stars. We do the same thing: training drops photos where MoGe-2 is most wrong, and MAGE's loss gives an error of .5 a weight of .37. **The network hardly sees the cases it should learn.**
- *Known already:* the filter removes 7 to 11% of the gate views in three families (Amendment 5).
1. **Why true size:** the largest size errors carry the most information, if the label is right.
> **K26 is withdrawn and X3.4 gets no prototype: `experiments/X3/K26/AMENDMENT_1.md`.**

2. **Kill test, K26, CPU, after K23:** count dropped photos per family, and the share of C1's stop error that comes from photos with |error| > .3 (K23's saved predictions, run b0).
3. **Pass mark:** share ≥ 20%. **Kill** < 12%. A plain bell curve passes 3%; one with a heavy tail passes 77%. Prototype P2: keep dropped photos in exact-label families, with constant loss weight.
4. **Data:** C1's.
5. **GPU hours:** 0 / 3.1 / 5.

---

# 4. Near range, .1 to 3 m

**What we know**
- With the *true* focal given, MoGe-2 is still 20% too far on HAMMER, and the ensemble is 6% too far on ARKit video and in ETH3D's rooms [N]. **So the near-range error is in size, not in the camera.** A ruler label needs no focal length, so it fits this gap exactly.
- On EgoDepth-Bench (.25 to 2 m, very wide lens), mean relative error is .20 for UniDepthV2, .39 for UniK3D and 2.15 for Depth Pro [O, [2611.30734](https://arxiv.org/abs/2611.30734)].
- **We cannot test near range today.** The dev half has 4 HAMMER scenes. With 4 places we would only see a cut of 58% or more. With 100 places, 12%.

### X3.15 A near-range screening panel (do this first)
Keep **WildRGB-D** (iPhone LiDAR, 46 object classes, many places) wholly for screening, never for training.
1. **Why:** it adds no size. It lets us see a 12% change instead of 58%.
2. **Kill test, K36, CPU:** 120 videos, one frame each. Compare the phone's metres with triangulated points; check distances.
3. **Pass mark:** ≥ 100 videos at .2 to 3 m that look like different places, label spread ≤ .05. **Kill** > .08.
4. **Data:** small parts of the zips. Two ensemble members trained on it, so judge MoGe-2-based models only.
5. **GPU hours:** .1.
- EgoDepth-Bench, RPX and DepthTrack stay closed as fresh tests.

### X3.5 A near-range family from many homes
Add Homes of New York (22 homes, 216 environments, **new to all five models by the lists**) and HOI4D (610 rooms) as one family. Hide the grabber tool that is always in view, or the network will use it as its ruler.
1. **Why true size:** measured metres in 800 near-range places. C1's mix has few.
2. **Kill test, K27:** 150 photos from each. Check labels against triangulated camera motion on 60 clips, and measure the error of MoGe-2, MetricAnything and FoundationGeo.
3. **Pass mark:** label spread ≤ .05, mean |e| ≥ .12, spread ≥ .10, and ≥ 70% of photos at .25 to 2 m. **Kill:** |e| < .08 or label spread > .08. Prototype P2 on K36's panel, and no benchmark family more than 5% worse.
4. **Data:** HoNY 77 GB (MIT); HOI4D (CC BY-NC 4.0).
5. **GPU hours:** .3 / 3.1 / 5.
- **Better source, owner needed:** RoboCap-10k, calibrated stereo from 1,168 head-worn devices in 11 countries, CC BY 4.0, but behind an access form.

### X3.6 Hands as the ruler, hidden from the student
In first-person video the wearer's hands are always there and never change size. Use the wrist-to-knuckle length as the ruler, average over many frames of one person, then paint the hands out before training.
1. **Why true size:** a biological ruler with about 6% spread between people, in thousands of near scenes with no depth sensor.
2. **Kill test, K28:** HOI4D, 180 clips. 2D hand points and MoGe-2's map against the depth sensor. Do *not* use HOI4D's own hand poses; they may be fitted to the depth.
3. **Pass mark:** spread within one wearer ≤ .08. **Kill** > .12. The spread between people must come from body tables, because nine wearers cannot show it.
4. **Data:** HOI4D for the test. Training video is gated: Egocentric-10K (Apache 2.0, 85 factories, about 2,100 workers).
5. **GPU hours:** .3 / 3.1 / 5.
- **Closest:** EgoForce [2605.12498](https://arxiv.org/abs/2605.12498), EgoLabel [2611.12149](https://arxiv.org/abs/2611.12149) [S]: hand scale for hand poses. Not found: as labels for scene depth.

### X3.7 Near views in rendered rooms
Take only the near photos from Infinigen2 Flying Indoors: about 4,000 rooms, random cameras, no rendering by us.
1. **Why true size:** exact metres at close range with varied lenses.
2. **Kill test, K29:** 400 rooms, one frame each: share at .3 to 2 m, MoGe-2's error, and sizes of chairs and doors as in K15.
3. **Pass mark:** ≥ 25% near, |e| ≥ .10, size offset < .08. **Kill:** < 10% near.
4. **Data:** one frame and depth per room, about 2 GB. BSD-3.
5. **GPU hours:** .1 / 3.1 / 5.
- **Against it:** same generator as PanoInfinigen, which we already use.

### X3.8 Near-range swaps (owner's patch swapping, on tables)
Robot labs have exact depth of cluttered objects but few places. Homes have many places but few measured close objects. Swap the objects from the first onto tables and floors of the second, with X1.1's border rule and K2's contact rule.
1. **Why true size:** true object sizes at .3 to 1.5 m, seen in hundreds of different rooms.
2. **Kill test, K30:** 150 host rooms from ARKitScenes and HoNY, objects from GraspClutter6D. Count valid places, then measure K1's excess error X.
3. **Pass mark:** ≥ 60% of rooms take two objects, X ≥ .03, interval above 0. **Kill:** < 30% of rooms, or X < .01. A true X of 0 passes 1%, of .04 passes 79%.
4. **Data:** GraspClutter6D (220 GB, CC BY-SA 4.0), take 10 GB.
5. **GPU hours:** 1 / 6.3 / 5.

### X3.9 Photos with a printed ruler, ruler removed
Wound, forensic and find photos often show a ruler. Read the scale, cut or paint the ruler out, train on S.
1. **Why true size:** exact metres per pixel, no camera needed, at the closest range.
2. **Kill test, K31:** 300 photos of the RulerNet set. Compare two halves of the ruler; check that the rest of the photo has depth and is large enough.
3. **Pass mark:** halves agree to ≤ .03, and ≥ 40% of photos have real relief and ≥ 70% ruler-free area. **Kill:** < 25%.
4. **Data:** RulerNet, 1,416 marked photos plus an evaluation set, CC BY-NC 4.0 [O]. Where the photos come from is not stated.
5. **GPU hours:** .1 / 1.6 / 5.
- **Weak:** flat close-ups from few places.

---

# 5. New directions

X3.4 (astronomy) is one of five from fields I had not used.

### X3.10 House-front widths from open maps (cartography)
OpenStreetMap gives building outlines. If both ends of a house front are visible, its width on the map gives S.
1. **Why true size:** a surveyed length in one single photo, no walk or video needed.
2. **Kill test, K32, CPU:** Argoverse 2 training drives. (a) 80 house fronts: map width against laser width. (b) Shift the camera position by 5 m and its heading by 10°, as with a phone: is the right front still found?
3. **Pass mark:** spread ≤ .05 (a fixed offset from roof edges is allowed), and ≥ 80% found. **Kill:** spread > .08 or < 60% found. With 80 fronts, a true .06 passes only 2%, a true .09 is killed 92%.
4. **Data:** OpenStreetMap extracts of six cities (ODbL, open).
5. **GPU hours:** 0 / 4 / 5.
- **Closest:** footprints projected into street photos, [1601.07630](https://arxiv.org/abs/1601.07630) [S]. Outdoor only.

### X3.11 Depth already stored in phone photos (sensor design)
Portrait photos can carry a small depth map from two lenses or a laser. With two lenses the metres are only relative [S, Apple documentation], but X2.1's trick needs just one unknown constant per phone model.
1. **Why true size:** each phone model is a fixed rig, used in thousands of places.
2. **Kill test, K33, CPU:** headers of 1,000 openly licensed phone originals. Count depth maps.
3. **Pass mark:** ≥ 3% with usable depth, ≥ 5 phone models. **Kill:** < 1.5%.
4. **Data:** about 1 GB of headers.
5. **GPU hours:** 0 / 3.1 / 5.
- **I expect a supply failure:** converting to JPEG usually drops the map.

### X3.12 Anchor regression (econometrics)
Fit size from features, but add a price for errors that line up with the dataset name. A setting γ moves from "ignore family averages" (K5's arm b) through plain fitting to "avoid any family-wide error". [1801.06229](https://arxiv.org/abs/1801.06229) [S].
1. **Why true size:** no new metres. It keeps only size evidence that works the same way in every dataset.
2. **Kill test, K34, CPU:** K5's cached features. γ is chosen inside the training families.
3. **Pass mark:** ≥ 4% better than K5's best arm on left-out families *and* on the dev half. **Kill:** < 1% in both. With X3.13 in the same test: useless ideas pass 1%, a true 6% passes in 76%.
4. **Data:** none.
5. **GPU hours:** 0 / 3.1 / 5.

### X3.13 Matched pairs (epidemiology)
Doctors compare a patient with a similar healthy person. Pair photos from *different* datasets that look alike to MoGe-2 but differ in true scale, and train on the difference within the pair.
1. **Why true size:** the shared look cancels, so only evidence of the size difference is left.
2. **Kill test:** second arm of K34. 3. **Pass mark:** as X3.12. 4. **Data:** none. 5. **GPU hours:** 0 / 3.1 / 5.
- **Against it:** B2's photo comparisons were far too noisy, though that was a language model asked by words.

### X3.14 The "what is it" stream (architecture; biology of size vision)
Parts of human visual cortex respond to an object's *real* size [M]. Cut each object or region out, resize it to the *same* pixel size, hide its position, and let a separate encoder say how many metres wide it is. Votes ÷ relative lengths give S.
1. **Why true size:** a vote cannot use the picture's framing or the dataset's camera, only what the thing is.
2. **Kill test, K35, after K2 and K6:** K2's masks plus generic regions; train on C1 places, score 100 dev photos.
3. **Pass mark:** Block B's Stage 1 rule, plus K4's shuffled-size control. **Kill** otherwise. A source with spread 1.8 passes 4%, one with correlation .5 passes 1%, a good one (1.3 and .2) passes 80%.
4. **Data:** none.
5. **GPU hours:** 1 / 6 / 8.
- **Differs from B3:** sizes are learned from measured objects, not guessed from words. **From K6:** objects, not random crops. **Against it:** B3's correlation of .79.

## Killed on paper
- **X3.16 Eye height (biology).** Camera height varies by .29 to .44 in ln on our sets [N]. Knowing it perfectly as an average would cut an error of .12 by only 4.9%, and the models already see the floor.
- **X3.17 Colour fringes (jumping spiders).** The spider knows its own lens. We do not know the camera's, and phones remove fringes.
- **X3.18 A census of region sizes (statistics of natural scenes).** Sizes in scenes follow nearly the same law at every scale [M]. Sliding S along such a law changes nothing. Shape-only size already failed (−8.1%).
- **X3.19 One expert per distance range.** Each expert would see even fewer places. A published version exists (DME, AAAI 2024 [S]), and our near-range curve and label-shift ideas were both killed.
- **X3.20 Weighting datasets by label noise (surveying).** Exact-label families have no noise to weigh, and it would push down MetricScenes, the family with the most varied places.

---

# 6. Queue and honest chances

**How hard mark F is.** The new model gets one fifth of the weight. r = its error spread divided by the ensemble's. For a 5% gain:

| r | Highest allowed correlation with the ensemble's error |
|---:|---:|
| 1.0 | .70 |
| 1.2 | .53 |
| 1.45 (about MoGe-2) | .38 |

**Please print r and this correlation for C1 when it is scored.** It needs no extra look and tells us how far any MoGe-2-based branch is from F.

The last column is my chance that the idea *ever* passes F.

| # | ID | Idea | Test | GPU h: kill / prototype / full | Status | Chance |
|---|---|---|---|---|---|---:|
| 1 | X1.1 | Border-matched swaps (owner) | K1 | 2-3 / 8.1 / 5 | pilot running | 2% |
| 2 | X3.1 | Many places, one photo each | K23, K24 | 6.7 / 6.3 / 5 | **after C1** | 4% |
| 3 | X2.2 | 360° street walks with GPS | K11 | .2 / 6.3 / 5 | under attack | 4% |
| 4 | X3.2 | Averaged weights | K25 | .2 / 0 / 0 | **after C1 scoring** | 1% |
| 5 | X2.8 | **Arch:** metre loop | K16 | 1 / 10 / 8 | under attack, fix 3 | 2% |
| 6 | X1.11 | Throw-away offsets | K5 | .5 / 3.1 / 5 | building | 1% |
| 7 | X3.5 | Near-range family | K27 | .3 / 3.1 / 5 | **ready** | 2% |
| 8 | X1.9 | **Arch:** trunk outside DINO | K3, K22 | 2.2 / 7 / 9 | queued | 3% |
| 9 | X2.12 | **Arch:** separate size and focal trunks | K19 | 3 / 4 / 5 | ready, 20 GB | 3% |
| 10 | X1.12 | Phone-AR metres | K8 | .3 / 3.1 / 5 | owner | 3% |
| 11 | X2.9 | **Arch:** unit-typed network | K16 | shared / 6.8 / 5 | under attack | 1% |
| 12 | X3.3 | **Arch:** open readout | K23 D | 0 / 3.1 / 5 | **after C1** | 1% |
| 13 | X3.4 | Give back hard photos | K26 | 0 / 3.1 / 5 | after K23 | 1% |
| 14 | X2.4 | Regulated-size things | K13 | .5 / 4 / 5 | under attack | 2% |
| 15 | X2.1 | One fixed rig | K10 | .5 / 3.1 / 5 | a under attack, b owner | 2% |
| 16 | X1.4 | **Arch:** region vote head | K2 | 3 / 8 / 8 | pilot running | 1% |
| 17 | X3.8 | Near-range swaps (owner) | K30 | 1 / 6.3 / 5 | after K1 and K2 | 1% |
| 18 | X3.7 | Rendered near views | K29 | .1 / 3.1 / 5 | **ready** | 1% |
| 19 | X3.12, X3.13 | Anchor regression; matched pairs | K34 | 0 / 3.1 / 5 | after K5 | 1% |
| 20 | X1.13 | DROID | K9 | .3 / 3.1 / 5 | owner | 1% |
| 21 | X3.14 | **Arch:** "what is it" stream | K35 | 1 / 6 / 8 | after K2, K6 | 1% |
| 22 | X2.13 | Swap twins (owner) | K20 | 0 / 3.1 / 5 | free with K1 | <1% |
| 23 | X1.14 | **Arch:** detail branch | K6 | 1 / 4 / 5 | queued | 1% |
| 24 | X3.6 | Hands as ruler | K28 | .3 / 3.1 / 5 | test ready, data owner | 1% |
| 25 | X2.10 | **Arch:** windows in metres | K17 | 1.5 / 8 / 8 | after K6 | <1% |
| 26 | X1.10 | **Arch:** memory of sizes | K4 | CPU / 2 / 5 | after K3 | 1% |
| 27 | X2.6 | Audit of rendered metres | K15 | 0 / 3.1 / 5 | after K2 | <1% |
| 28 | X3.10 | House fronts from maps | K32 | CPU / 4 / 5 | **ready** | 1% |
| 29 | X1.6 | Catalogue products | K2 | 0 / 6 / 5 | owner | <1% |
| 30 | X2.11 | **Arch:** vernier | K18 | CPU / 2 / 4 | under attack | <1% |
| 31 | X1.2, X1.3 | Learned swapper; own output (owner) | in K1 | 0 / 10 / 10 | gated | <1% |
| 32 | X3.9 | Printed rulers | K31 | .1 / 1.6 / 5 | ready | <1% |
| 33 | X1.5, X1.7, X1.15, X2.5, X2.7, X1.16, X3.11 | small ideas from all batches | as before, K33 | ≤ 1 each / 1-3 / 3-5 | as before | <1% each |
| T | X3.15, X2.3 | **Test data:** near panel; survey photos | K36, K12 | .1; CPU | **ready** | - |

**Chance that at least one passes F: about one in three.** Nothing in 36 earlier tested ideas has led to a method that passed. When an idea's true gain is exactly 5%, F still fails it at least half of the time.

**Count for this track:** 54 proposed (17 + 17 + 20), 0 tested, 11 killed on paper, 43 live, counting the two test panels.

**Order when the GPUs come free**
1. K23, 24 minutes. It decides which of X3.1 to X3.4 matter.
2. S0, 4.7 hours.
3. Then R1 to R6 as their kill tests pass, in the order of the table in section 2.
4. **Now, without waiting:** K32 (CPU), and K27, K29 and K36 (.5 GPU hour together).

---

# 7. Attack on my own tests

Made-up data, real sample sizes where I know them. The assumed spreads are guesses. *False PASS* = chance that a useless or poor idea passes. *Power* = chance that a good one passes.

| Test | False PASS | Power | Most likely way to mislead | Guard |
|---|---|---|---|---|
| K23 A | 1% | 97% at R = .70, 54% at .80 | training places are easier by luck | divided by MoGe-2's error on the same photos |
| K23 C | 0% | about 50% | a miss is read as "a floor" | a miss says nothing |
| K23 D | 2% | 98% at 10% | ridge penalty tuned on stop places | choose it on training folds |
| K24 | 6% | 69 to 87% at 8% | seed noise | two seeds, 1,100 unseen places |
| K25 | < 1% | 50% at 3%, ~100% at 6% | a constant shift | constant guard |
| K26 | 3% | 77% | "hard" photos have wrong labels | prototype keeps them only where labels are exact |
| K27 | < 1% (true .10 against mark .12) | ~100% at .15 | old to two members: **false KILL** | three other models |
| K28 | 1% (within-wearer .10) | ~100% at .05 | nine wearers, poses fitted to depth | body tables, own 2D points |
| K29 | 0% at 15% near | 100% at 32% | wrong furniture sizes | K15's size check |
| K30 | 1% | 79% at .04 | paste disbelieved, as in K2 | K1's seam control |
| K31, K33 | 0% at half the mark | 100% at 1.25 to 1.7 × the mark | photos from one source | count places and phone models |
| K32 | 2% | ~100% at .04 | roof edges wider than walls | a fixed offset is allowed |
| K34 | 1% | 76% at 6%, 22% at 3% | second use of the dev half | must hold on left-out families too |
| K35 | 1 to 4% | 80% | copies the ensemble | correlation limit |
| K36 | 4% (true .06) | ~100% at .04 | same room counted twice | count places by eye |

**Two weak spots remain.**
- **K24 and K34 miss small true gains.** Below about 4%, "no" means "not large", not "nothing".
- **36 kill tests share the same exposed photos.** With false-pass rates of 1 to 8%, expect one or two false passes. They only buy a prototype.

---

# 8. For the owner
1. **RoboCap-10k:** access form, reviewed in 2 to 3 days, CC BY 4.0. 127 TB in shards of about 310 GB, so we need single files, not shards. Best near-range source I found. Most footage is from India, and faces are blurred.
2. **Egocentric-10K:** log in and share contact details, Apache 2.0. Only if K28 passes.
3. Still open: Holopix50k, Objectron, Amazon Berkeley Objects, DROID, Zillow.

# 9. For the dataset search
- Near-range sets with **many homes or workplaces** and measured depth. One laboratory with 1,000 table scenes counts as one place.
- Does HoNY's phone depth hold below .5 m? Is its scale checked anywhere?
- How many different places are in WildRGB-D?

# 10. What I could not check
- C1's logs and per-family stop scores are not on this Mac. The site split by family is my estimate.
- Run times assume 3.8 GPU hours for 1,700 steps, from the protocol.
- WildMoGe's table was read by a small model that was unsure of the columns.
- Whether HoNY, SANPO or OctoSense labels are good. The dataset list gives no accuracy for them.
- Novelty rests on one or two searches per idea. For X3.4, X3.13 and X3.14 I ran no dedicated search or found nothing close; treat their novelty as unknown.
