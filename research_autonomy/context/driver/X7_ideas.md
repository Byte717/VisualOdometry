# Idea track, batch 7 (X7). Research driver, 2026-12-23

> **Lead, 2026-12-23 13:21 EST:** sections 1.2 to 1.7 and 2 are recounted and ruled on in `experiments/X6_claim1/CLAIM2_RULING.md`: claim 2 is not registered, the last column of 1.3 leaves out Depth Pro 2 giant (+8.8% [-6.0, 21.0] with the camera), and NYUv2 and DDAD used other places than `c1_score.py`. Section 3 (K46) is closed by `experiments/X6_claim1/K46/RULING.md`, with the sentences it strikes in sections 4 and 5.

All my numbers come from exposed photos and were computed after their scores were known. They are for planning. None is a claim. [S] = search summary only.
**Lines, as in D48:** MoGe line = MoGe-2 + MetricAnything. Uni line = UniDepthV2 + UniK3D. FoundationGeo is apart.
**Sign:** error = ln(predicted / true). Minus = too near.

**In short**
1. On KITTI and RELLIS-3D the two lines *do* share errors place by place. Opposite set averages hide it, and most of that is the **lens guess**.
2. C1's constant is a **lens repair**. Give MoGe-2 the true camera and the same constant makes it worse on ten of ten sets.
3. On the seven sets, the published size gains over MoGe-2 **vanish when every model gets the true camera**.
4. Claim 1 passes in about **one of five** cases if the ruler is good to .02, and one of twenty at .03.
5. **Stop the method search** after X5.2, K3 and K22. The photos with rods stay as one cheap open door.

---

# 1. Claim 2, to sit beside the claim 1 protocol

## 1.1 What I had wrong
- *"No single constant fits the three Gate 1 sets"* (X4) was true of the ensemble, not of MoGe-2. There +.0407 helps MoGe-2 by 8, 17 and 14%.
- *"One constant is worth as much as a new method"* is dead, by K42 and by my own check.
- I also tried *"most differences between models are set averages"*. Removing them lowers the spread between models only from .40 to .30. Dropped.

## 1.2 What the constant really does

| MoGe-2 plus .0407, gain % | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No camera | −8 | +20 | −7 | +12 | 0 | +11 | +7 | +8 | +17 | +14 |
| True camera | −16 | −39 | −11 | −3 | −25 | −8 | −19 | −8 | −8 | −6 |

MoGe-2 takes the lens for wider than it is, so everything comes out too near. The constant pushes it back.
**Already published:** 2611.20518 says that with the camera MoGe-2's bias is within .03 on six of the seven sets. The constant and the next table are ours.

## 1.3 Two controls that change the picture (seven exposed sets, size error, gain in %)

| Large model | Gain over MoGe-2 | Over MoGe-2 plus .0407 (K42) | Both with the true camera |
|---|---:|---:|---:|
| MetricAnything | +20.6 | +13.8 [8.4, 19.3] | **−12.2 [−19.8, −5.9]** |
| UniK3D | +11.9 | +4.3 [−5.7, 13.8] | −2.2 [−19.5, 11.1] |
| FoundationGeo | +11.3 | +3.7 [−8.3, 13.7] | −15.1 [−30.8, −1.7] |
| Depth Pro 2 (L) | +9.1 | +1.3 [−7.1, 8.1] | −4.1 [−16.9, 5.6] |
| MoGe-3 | −5.4 | −14.4 [−24.4, −5.8] | +4.2 [−1.8, 9.6] |
| UniDepthV2 | −11.9 | −21.5 [−35.0, −9.5] | −33.7 [−53.9, −17.8] |

- **Without KITTI,** MetricAnything still goes from +10.9 to −10.2. FoundationGeo and UniK3D have no gain left even without the camera (−3.5, −.2).
- **It does not hold everywhere.** On the three Gate 1 sets, with the camera, UniK3D is still 24% and UniDepthV2 38% better than MoGe-2.
- **Needs a recount by someone else.** I found the last column after looking at many cuts. The first two columns are K42's; the last uses my grouping of NYUv2 photos (82 blocks, not 157).

## 1.4 The claim, exact
> *A size gain over an older model should be shown beside two controls: the older model plus one constant fitted elsewhere, and both models with the true camera. On new laser-measured places, **(a)** MoGe-2 plus .0407 beats MoGe-2, and **(b)** MetricAnything's gain over MoGe-2 shrinks once both get the true camera.*

(a) and (b) are two statements with a mark each. Neither may rescue the other.

**The constant: +.0407, fixed now.** I rebuilt it exactly from C1's 165 stop sites (no benchmark photo): .0407 [.028, .060].

| Fitted on | Constant |
|---|---:|
| rendered families, exact ruler | +.028 [.009, .058] |
| measured families | +.059 [.039, .070] |
| single families | −.033 (MetricScenes) to +.143 (TartanAir, 3 sites) |

So it is not a law of nature: three of seven families want no constant or a negative one. .0469 and .028 are printed beside it, without a mark.

**Models:** MoGe-2 and MetricAnything carry the marks. FoundationGeo, UniK3D-L and UniDepthV2-L are printed. One size per family.
**Same as claim 1:** photos, places, 65° cut, masks, intervals, ruler section, one run. **New:** every model runs twice, without and with the true camera.

## 1.5 Marks, needed in each primary set
Mean |error|, places equal, 95% intervals over the units of claim 1.

| Mark | Passes if | Ruler guard |
|---|---|---|
| **B1 constant** | gain ≥ 3% and lower bound above 0 | must hold with the truth moved **nearer** by τ_total. A see-through ruler makes the truth too far, which would flatter the constant |
| **B2 camera** | gain without camera minus gain with camera ≥ 5 points, lower bound above 0 | must hold with the truth moved by τ_total **both ways** |

- **PASS:** both sets. **REFUTED:** in either set, upper bound below 3% (B1, with the truth moved *farther* by τ_total) or below 5 points (B2). **Otherwise:** not shown.
- **Error in the constant's own ruler** does not bias the test, because .0407 is just a number fixed before. Only *the same* error in both rulers would. Hence the guard.
- **Reported, no mark, needs no ruler:** how much nearer MoGe-2 puts things without the camera than with it.
- *Points* are 100 × differences of ln(error ratio).

**Power: poor, and I say so.** Share of made-up fresh sets that pass, averaged over the exposed sets that resemble each one (4 for roads, 7 on foot). First number: the lens errors as they are. Second: half as large, since a 65° view is ordinary.

| | Roads, 78, τ .02 | τ .03 | On foot, 121, τ .02 | τ .03 |
|---|---:|---:|---:|---:|
| B1 | .54 / .25 | .51 / .25 | .51 / .12 | .38 / .06 |
| B2 | .65 / .42 | .53 / .25 | .68 / .20 | .52 / .17 |

Wanderland has 105 groups, so slightly less. **Both sets together: about 1 in 8 for B1, 1 in 5 for B2.**

**My forecast for MoGe-2 plus .0407, before anyone looks**

| | Expected gain | Clear win | Clear loss |
|---|---:|---:|---:|
| Trucks | +2% (−10 to +20) | .35 | .15 |
| Wanderland | +5% (−15 to +20) | .30 | .10 |

Most likely: "not shown".

## 1.6 Split results

| Result | We may write |
|---|---|
| B1 passes in both | "one constant also helps MoGe-2 on these new places" |
| B1 passes in one | name the set and the other outcome in one sentence |
| B1 refuted in one | "the constant worth 7.9% on the seven sets does not carry to __" |
| B2 passes in both | "part of this gain is lens, also on new places" |
| Both open | only the seven-set tables, labelled "exposed, description" |

A refuted B1 also makes a good sentence. So the direction is written here: **we claim that the constant wins.** If it loses, claim 2 (a) has failed.

## 1.7 What C1 already shows, and must not be counted twice
- C1 gained 11.1%, but only 3.8% [−1.3, 8.4] over the constant. That is **one method of ours on exposed sets**. It gave us the idea and the number .0407.
- It is not a test of (a), not a second case beside K42, and not evidence about published models. K42 uses the same constant on the same seven sets, so it is **not a second confirmation** either.
- C1 does not run on the fresh sets. Its verdict stands.

---

# 2. Why do the lines "share nothing" on KITTI and RELLIS-3D?

**They share place by place. Their set averages point in opposite directions.**

| Set (places) | Averages, no camera: MoGe / Uni | c | c_place | Averages, true camera | c | c_place |
|---|---|---:|---:|---|---:|---:|
| NYUv2 (82) | −.01 / +.07 | +.35 | +.84 | −.05 / +.04 | −.04 | +.85 |
| **KITTI (28)** | **−.13 / +.05** | **−.32** | **+.69** | −.02 / +.03 | −.28 | +.66 |
| ETH3D (10) | .00 / +.10 | +.09 | +.20 | .00 / +.07 | +.32 | +.51 |
| iBims-1 (100) | −.06 / −.01 | +.69 | +.73 | −.01 / +.01 | +.83 | +.84 |
| DDAD (50) | −.03 / −.04 | +.66 | +.55 | +.01 / −.07 | −.07 | +.55 |
| **DIODE (20)** | −.11 / −.04 | +.30 | **+.14** | +.02 / +.08 | −.26 | **−.52** |
| HAMMER (7) | +.05 / +.23 | +.60 | +.77 | +.20 / +.24 | +.92 | +.81 |
| ZEDD (46) | −.30 / −.02 | +.55 | +.71 | +.11 / +.15 | +.67 | +.61 |
| **RELLIS-3D (20)** | **−.04 / +.15** | **−.24** | +.35 [−.13, .83] | +.47 / +.20 | +.73 | +.62 |
| FIORD (4) | −.08 / −.08 | +.60 | +.41 | −.07 / −.06 | +.73 | +.55 |

Whole places averaged, so NYUv2 and DDAD differ from photo-by-photo figures.

- **KITTI is mostly the lens.** The gap between the lines falls from .18 to .05 with the true camera. MoGe-2 alone moves from −.20 to 0. KITTI's photos are 81° wide but only 29° high, and I suspect that shape. Not tested.
- **Your doubt about +.55 against −.28 is right.** With the camera, both errors are only .035, and offsets of ±.03 decide the sign of c. That is ruler size. Neither value should be quoted.
- **RELLIS-3D is two large errors that cancel.** With the true camera the MoGe line is .47 too far; its lens error of −.50 hides that.
- **The place part is weakest on DIODE** (+.14 [−.19, .45]), not on KITTI (+.69 [.31, .80]). ETH3D with 10 places is open.

**A rule of thumb:** with c_place = .6 and a place spread of .07, a gap of .05 between the averages gives c = .42. A gap of .10 gives .06, and .15 gives −.25. **So a gap of 10% is enough to fail M3.**

## What this means for TruckScenes (forecast, before anyone looks)
- **For a pass:** a 65° cut in 4:3 has no odd shape and no long lens. So I expect no gap as on KITTI.
- **Against a pass:** on DDAD, much of the shared error *is* lens error. With a quarter of it, DDAD passes in .14 of runs instead of .97 (τ = .02). **An easier lens leaves less shared error, and what is left is ruler size.**
- **Mount:** the cameras sit 2.1 m up, above most car cameras. If models lean on height, both lines read .01 to .04 too near. That raises c, not c_place.

| | Trucks | Wanderland, 105 groups |
|---|---|---|
| c | +.35 (−.1 to +.65) | +.45 (0 to +.75) |
| c_place | +.55 (+.4 to +.7) | +.6 (+.1 to +.8) |
| Averages, MoGe / Uni | −.03 / +.01, gap under .10 in 3 of 4 cases | −.05 / +.03 |
| Pass at τ .02 / .03 | .35 / .10 | .50 / .30 |
| Refuted | .20 | .10 |

**Both pass: about 1 in 5 at τ = .02, 1 in 20 at .03.** The judge's .8 was for the best case. **The ruler matters more than anything else you can still change.**
**Cheap rehearsal, no fresh photo:** run both lines on DDAD and Argoverse 2 photos with exactly the truck cut, .1 GPU h. It tests this forecast. It must not change the marks.

---

# 3. K46 in full: does knowing the objects give the metres?

**Why I changed it.** My old mark ("reader's error ≥ .8 of the models'") could be passed by a bad reader. The new number uses a trick: *a reader that never saw a pixel cannot copy a picture mistake.*

- **Sets.** Box labels of SUN RGB-D (10,335 photos, 64,595 3D boxes [S]). Train on the photos outside NYUv2, split by room. Score on the 654 NYUv2 test photos, where the lines' errors are stored. Exposed, so diagnosis only. **Terms are with the dataset session; nothing is downloaded before that.**
- **Facts the reader gets:** class of each box, its three side *ratios*, sizes and distances *relative* to the other boxes, room type. **Not given:** any length in metres, the photo, colour, text, brand, sensor.
- **Task:** guess the one missing factor. Its error is in the same unit as the models' size error. Compare with the models that got the **true camera**, since the boxes already know the lens.
- **Readers:** class averages; + ratios; + layout (boosted trees).

**Main number.** R = mean product (reader × two-line average) / mean product (line × line), around the averages. The line × line product is the upper bound of batch 6: at most **.056** with the camera and .067 without.

| Result | Mark, fixed now | What we learn |
|---|---|---|
| **Consistent with missing** | lower bound of R ≥ .5, *and* the reader has stopped improving | at least half of the shared error also traps someone who knows the objects but sees no photo |
| **Overlooked** | upper bound of R ≤ .5 | most shared mistakes come from the *picture*. The metres may be there. **This would be the reason to reopen the method search** |
| **Unused size** | reader's error below the two-line average | objects hold more than the models use |
| **Not shown** | anything else | only the upper bound remains |

**Readable only if** the reader beats a constant by ≥ 30% and its error is ≤ .15.
**Stopped improving:** the step from 50% to 100% of the rooms brings < 5%, upper end < 10%. An unfinished reader falls back on averages, as the models do, and that can push R up. So "missing" needs this. "Overlooked" does not.

**Scaled twins, without rendering.** A scene and camera scaled together give the same photo, so every answer stays put and only the truth moves. Multiply each room's truth by a random 5% factor. Both products must rise by .0025. In simulation they rise by .00246 (± .0006). If the code misses this, no result counts.

**Power** (real line errors with camera, made-up reader):

| Reader's error | True R = 1: "missing" | .75 | True R = .25: "overlooked" | 0 |
|---|---:|---:|---:|---:|
| .06 | 1.00 | .98 | .95 | 1.00 |
| .10 | .99 | .71 | .58 | .98 |
| .15 | .88 | .42 | .30 | .84 |

**If the two bounds do not meet:**
- *Reader worse than the upper bound:* photos hold size beyond class and proportions. The models use some of it.
- *Reader better than the models:* see "unused size".
- *Either way* we learn a limit for **this kind of knowledge**, never for photos as such.

**Cost:** 1 CPU hour, 0 GPU. **Weak points:** hand-drawn boxes, one old sensor type, rooms only.

---

# 4. One page for the owner

*Corrected by the driver on 2026-12-23 at the lead's request, after the last judge's ruling (D56). The first version gave 15, 40 and 45% and is in Git, commit 7af0f32.*

**What we have.** We tried to build a better single-photo distance model. It did not pass its own test. One fixed correction alone gives about two thirds of its gain. What is left is a paper that *measures* something. It does not offer a better model.

**What the paper asks.** Do different depth models get the size wrong together, at the same places and in the same direction? And how should people report progress, so that a small correction is not mistaken for a better model?

**How the one test on new photos can end**

| | Holds on both sets | Holds on one, the other stays open | Holds on one, the other **refutes** it | Holds on neither |
|---|---|---|---|---|
| **Chance, if the laser data are good** (error bound .02) | about 19% | about 22% | about 29% | about 31% |
| **Chance at bound .025** | about 10% | about 23% | about 25% | about 41% |
| **What we write** | "Two separate groups of models get the size wrong together, and that limits what averaging can do", with numbers | The same for one kind of place, and "open" for the other | First: "the general claim is refuted". Then what held, for that set only | "We tested this on new data and could not show it", or "refuted" |
| **What it is worth** | A solid measuring paper | A small, honest paper, more likely for a workshop | Also a small paper. A clear "no, not in general" is a result | A report on what does not work. Useful to others, hard to publish at a main conference |

- **The good case needs a good ruler.** It has a chance of 15 to 20% only if the laser data are exact to about .02 (2%). We have not measured that yet.
- **In about half of all runs, at least one set refutes the claim.** Roads are the weak point: two of our four old road-like sets always refute it.
- **The run uses up both new data sets.** They cannot serve as fresh test data again.
- **Your decision may be needed:** if the bound is above .025 in either set, nothing is run until you say so. At .03 the good case falls to 3%.
- **Where the chances come from:** we redrew ten old data sets as if they were the new ones. Real new data may differ, and the true chances are probably somewhat lower.
- **If the test fails,** the failed method, the tables on old data and the list of dead ideas remain. Except for one earlier test on 338 new photos, they rest on photos that everyone has seen.
- **No case gives a new method.** The chance that one still comes is my judgement: about one in ten.
- **A practical finding:** *telling* the models the lens cuts the four-model average's error by 18 to 49% on eight of ten old data sets. It makes two sets much worse. Phones usually store this number with the photo. It is no longer "photo only", so it is outside our rules.
- **Your swap idea** is now used to find out *why* models fail, not to train them.

---

# 5. The method side: stop, with one cheap door left open

**What a new part must deliver.** As fifth member it must cut the average's error by 5%:

| Its error, relative to the average's | 1.0 | 1.25 | 1.5 |
|---|---:|---:|---:|
| Highest correlation allowed | .70 | .50 | .36 |

| Fifth member, seven exposed sets | Relative error | Correlation | Gain |
|---|---:|---:|---:|
| MoGe-2 | 1.57 | .64 | +.9% |
| MoGe-3 | 1.61 | .59 | +1.2% |
| C1 (around set averages) | 1.26 | .75 | +3.2% |
| Depth Pro 2, L | 1.45 | .50 | +5.4% |
| Depth Pro 2, giant | 1.24 | .41 | +10.0% |

**Only another maker's model gets there.** That is a licence question, not a method.

**Three bigger bets, and why I do not name them**

| Bet | Best case | Why not |
|---|---|---|
| **A better lens reader** | A perfect one: 14% on the seven sets, but −27% on Gate 1 and −3% over all ten | The best published one is off by 1.9 to 3.9° ([AnyCalib](https://arxiv.org/abs/2503.12701), its table 2). At a 60° view that is 4 to 8%, about what the ensemble already has. K40 tests a borrowed one |
| **Our own new line** | about 6% if as good as today's lines and related at .5 | Computing is not the limit: 100 times C1 is about 160 GPU h, 20 hours on 8 GPUs. Sources are: 17 counted, 25 wanted |
| **Swaps, more heads, more losses** | under 3% | C1's corrections follow the need at home (slope .48) and hardly elsewhere (.11) |

**My answer: stop after X5.2, K3 and K22.** Let K40 run, since it is built and needs no GPU.

## The dig photos with rods (X7.1)
**Is it the first source of real metres at many hundred places from many cameras?** In our lists, yes, and no model paper we read names it. **But it is one kind of scene, one number per photo, and the rod length must be read.** So it adds places and cameras, not kinds of places.

**Why it is still worth a look:** none of the four members has trained on it as far as we know. So *their errors there are honest*, at hundreds of places. That is what K39 lacked.

1. **True size:** each rod gives the photo's scale in metres, through the model's own 3D shape.
2. **Cheapest test, K48, in three gates.** The input is always a photo **without** a rod: the twin photo, or else the rod painted out.
   - **Gate 0, ruler, 100 photos, by hand:** two rods or two bands in one photo give the same scale. *Go:* median difference ≤ .05 and the length readable in ≥ 60%.
   - **Gate 1, home, .3 GPU h, 300 digs or more:** forecast the ensemble's error from frozen features, on left-out digs. *Go:* ≥ 5% better than the ensemble with its own constant, interval above 0. *Kill:* upper end < 5%.
   - **Gate 2, carry over, CPU:** the same frozen forecast on the dev half. *Go:* the K39 return condition, ≥ 3% beyond the ensemble with its own constant, interval above 0. *Kill:* upper end < 3%.
3. **Pass mark after that:** P2s, then F.
4. **Data:** Dutch digs (DANS) for training, UK digs (ADS) closed as fresh test. **For the owner:** DANS' robots.txt forbids automatic access, so somebody must write to them first.
5. **GPU hours:** .3 / 3.2 / 5.

**What would kill it most likely:** Gate 2. Frozen features have never carried over yet (S9, K5). A kill speaks only about frozen features. **My chances:** Gate 1 .35, Gate 2 .05, mark F .02. **It does not change the odds of one in ten.** It is cheap, and it asks the right question.

**What would reopen the method search:** K46 says "overlooked"; Gate 2 passes; or 25 separate sources are counted.

---

# 6. Bookkeeping
- **Count:** 66 proposed (65 + X7.1). New test: K48. K46's marks are replaced before any data was seen.
- **Update after D45:** X4.1 no longer closes if X5.2 fails. It stays untested, and I still would not run it.
- **My last hand-back said "ten sets" for the K39 check.** The file is right: seven.
- **For X5.2:** section 1.2 supports its reason (C1's target was mostly lens). It does not raise its chance.
- **For the judge:** B1 and B2 with their low power; whether claim 2 should be registered at all, or stay a description; R ≥ .5 in K46.
- **For you:** an independent recount of 1.3, last column; the truck rehearsal; τ first of all.
- **Not checked:** intervals for places closer than 5 km; Wanderland at exactly 105 groups; whether two truck cameras count as more than one photo.
- **Scripts:** `x7_*.py` in the session's scratch folder. K42 and D46 to D49 were read before I wrote this.
