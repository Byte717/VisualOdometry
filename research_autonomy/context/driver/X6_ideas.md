# Idea track, batch 6 (X6). Research driver, 2026-12-23

> **Lead, 2026-12-23 13:21 EST:** K46 / X6.1 is closed on paper by `experiments/X6_claim1/K46/RULING.md`. It strikes abstract sentence 5 and the row "Fig. 4" in section 3, one sentence in 4.3, and points 2 to 4 of 4.4.

[T] = I read the paper's own text, the sections named. [S] = only an abstract or a search summary. "Exposed" = photos already used; nothing measured on them is a claim. All numbers of mine here were computed after the scores were known, on all photos of the exposed sets, not only the dev half.

# 0. Corrections to batch 5, and your three decisions

**Corrections**
1. **"Place by place is 46% of the error" was too high.** Many "places" had one photo, and there a place constant removes the whole error. With a constant taken from the *other* photos of the same place, on the eight sets with several photos per place, the gain is **28%** (2 to 58%). About 10 points of that are the set average.
2. **My claim 1 plan counted relatives as separate models.** Section 2.3 replaces it.
3. **K43's mark was wrong,** not only weak. See section 1.

**Decisions after D43**

| | Decision | Why |
|---|---|---|
| **(a) X4.1**, 3.2 GPU h without a cheap test | **No. Wait for X5.2.** If X5.2 passes, the outsider diet becomes one arm of its next run. If X5.2 fails, close X4.1 with the others | It uses the same photos, start and target as C1. C1 already drew about 40% outsiders, and its error link with the ensemble fell only from .770 to .754 |
| **(b) K39 on C1's trained features** | **Dropped.** X4.2 stays parked | I checked the return condition on the seven exposed sets: ensemble plus C1's correction, weight and constant chosen on the other sets, gains **+.1%** beyond the ensemble with its own constant. 3% is needed. The best weight per set, in hindsight, runs from −.50 to +.85 |
| **(c) K41 and K1b as explanation only** | **Yes, both, but they no longer hold anything up** | See below |

**On (c).** X4.4 falls to below 1% for mark F, because D5 will not start. The owner should hear this plainly: the swap idea is now a measuring tool, not a method.
- **Still worth 1.8 GPU h:** it is the only test we have that *changes* one thing in a photo. It shows whether a size mistake travels with the object or stays with the view, and whether both lines make it (Q2). 2611.20518 calls its own poster result a correlation and asks for exactly such a test.
- **One request to the judge:** print Q2 for the two pairs across lines (MoGe-2 with each Uni model) apart from the pair inside the Uni line.
- **Ruling I need:** D39 lets claim 1 wait for K1b, because K1b could have produced a candidate. It cannot any more. **Please drop K1b from the waiting condition;** X5.2 stays in it.

---

# 1. K43: dropped
**Power 13% with today's five families, 38% with eight.** The bar is 70%.

- **The mark could never pass.** I asked the slope on left-out families to rise with the number of families. In a simple linear world that slope does not depend on that number at all. More families only remove noise, which shows in the *correlation*.
- **With the right mark it is still too weak.** Per doubling of the families the correlation should rise by .03. Which families are mixed moves it by .03 to .05.
- **It also shrinks the idea.** Fitted to C1 (correlation .27 away, 27% of the variance explained at home), endless families would cut MoGe-2's error *inside* a set by about **5%**. As a fifth member that is far below mark F.
- **What this cannot rule out:** variety may teach the *set averages*. That needs many sources as data points. Seven or eight say nothing.

**Decision:** X5.3 is parked at 1%, until at least 25 open eye-level sources are counted. Infinigen2 is one more maker of rendered rooms, so it does not change this.
*Assumptions: linear, 8 or 30 independent directions, 300 worlds per case. A real network may gain more.*

---

# 2. What claim 1 rests on, read directly

## 2.1 The closest papers

| Paper | What it measured, on what, how many places | Which sentence of ours it makes old |
|---|---|---|
| **What the Averages Hide** ([2611.20518](https://arxiv.org/abs/2611.20518)) [T: 1 to 3, 5 to 9, appendix G] | 12 models in 6 families, 7 public sets, 4,406 photos. ETH3D has 13 scenes, DIODE 6, HAMMER 7. Counts *failures* (under half the pixels within 1.25×), true camera given | "Models fail on the same photos", "mostly on size", "in the same direction": **all old** |
| same, section 6.2 | 8 TUM sequences: which sequence it is explains 84% of the variation in signed size error, the model 7% | "The place decides the sign, not the model": **old**, on 8 staged sequences |
| same, 5.1 and 5.4 | Repeats its count over families, and picks hard photos without the scored model's family: they still hold 36 to 41% of the error | "It is not only relatives": **old**, for failures |
| same, G.1 | Inside a scene, models fail on the same photos (correlation .24 on HAMMER and DIODE) | "Tied to the view, not only the place": **half old** |
| **Hidden Clones** ([2603.17111](https://arxiv.org/abs/2603.17111)) [T: 1 to 4, 8] | 17 vision-language models of 8 families, 3 question sets. Error correlation .67 inside families, .53 across; 17 models vote like about 3; voting gains .4 points over the best | "Count families, not models" and "averaging hits a ceiling": **old outside depth**. Our plan is its twin |
| **Ensemble selection** ([2602.08003](https://arxiv.org/abs/2602.08003)) [T: abstract, 4.3] | A proof that endless voters with shared errors keep a fixed error; 3 text sets | The law behind our ceiling: **old** |
| **Quantifying correlations** ([2502.03937](https://arxiv.org/abs/2502.03937)) [T: 3 to 5] | Small models on 9 small sets, one of them regression (house prices). All pairs of the regression models correlate; so do fine-tuned relatives | "Similar models, similar errors": **old** |
| Theory of diversity ([2301.03962](https://arxiv.org/abs/2301.03962)) [S] | The error split for averages | cite for the formula |

**Three facts in 2611.20518 that speak against us:**
- On DIODE at least one model succeeds on 170 of its 173 shared failures. So those photos do hold the size.
- Without the camera, three of four MoGe-type models fail on HAMMER in *both* directions. Our main condition has no camera, so sharing may be smaller than theirs.
- Four models carry most single-model failures. A bad extra line can break any ceiling.

**What I did not find in the parts I read:** any average of models, any new place, any interval over many places. It names the last as a limit. A search found no paper that averages several metric-depth models and measures the ceiling. That is two searches, so "as far as we know".

**For your C1 notes:** its appendix A says MetricScenes' *completed* depth was filled in with MoGe-2's help, which sets the size of near things. Please check that C1's targets used only the measured part.

## 2.2 The narrowest honest claim that is still new
> *On laser-measured places that no tested model is known to have seen, at least __ of the squared size error of one line of metric-depth models is shared with a separately built line. So averaging, however many such lines, cannot remove more than __ of the error. Most of what is shared belongs to the single view, not to the place.*

**New in it:** (1) all photos and the size of the error, not failures; (2) new places as units, with intervals; (3) the ceiling of averaging, for depth; (4) the split into set, place and view.
**Not new, and to be said in the introduction:** models share failures, mostly size, in one direction; relatives share more; averages of related voters have a floor.
The last sentence of the claim may be used only if the fresh sets show it.

## 2.3 New form of the plan (replaces 3.1 to 3.3 of X5)
**Words.** A *line* is a set of models that share weights, a training start or a maker. Never "independent models". The label is bookkeeping against an obvious objection, not our explanation: `R2/A_RESULT.md` showed that measured error correlation predicts what a pair gains, and that the label adds nothing to it.

- **Main condition, no camera:** MoGe line (average of MetricAnything, FoundationGeo, MoGe-2) and Uni line (UniDepthV2, UniK3D).
- **Second condition, true camera:** the same plus Metric3D-v2 and DA3METRIC. Depth Pro 2 if the owner accepts its licence.
- **c** = mean product of the two line averages' errors at a place, over the mean square of one line.

| Mark | Needed in **each** primary set |
|---|---|
| **A1 related** | lower bound of c, after the truth-error correction, ≥ **.10** |
| **A2 averaging helps** | two lines beat the average line by ≥ 5% (root mean square), interval above 0 |
| **A3 it flattens** (true camera, four lines or more) | the last line brings at most half of what unrelated errors would bring (upper bound) |
| **Wording level, not a mark** | lower bound of c ≥ **.25**: only then may we write "no number of such lines can halve the error" |

**PASS:** A1 and A2 in every primary set. A3 decides only whether the word "flattens" may be used. **REFUTED:** upper bound of c < .10 in a primary set.

**Why .10.** It comes from the ruler, not from the results. The plan calls a set unreadable if the ruler's own error could create more than .10 of apparent sharing. So .10 *on top of* the correction is sharing that stays even if our bound on the ruler's squared error is off by a factor of two.
**What a reviewer learns from A1 alone: little.** Only that the errors are related. The ceiling needs .25, since endless lines leave the root of c, and the root of .25 is one half. I had seen exposed values of .46 to .58 when I wrote this, and the paper must say so.

**Power** (exposed places, 100 repeats, so up to ± .10; one set at a time):

| Set, true c | Units | c ≥ .10 | c ≥ .25 | False pass at .10 if unrelated |
|---|---:|---:|---:|---:|
| Trucks, other roads, .57 | 78 | 1.00 | .92 | .02 |
| Wanderland, .47 | 121 | .94 | .63 | .06 |
| | 85 | .91 | .47 | .02 |
| | 70 | **.70** | .38 | .02 |
| Ropedia homes, .52 | 150 | 1.00 | .96 | .01 |
| | 120 | 1.00 | .92 | .00 |
| | 70 | .95 | .73 | .01 |
| SYNS, .47 | 56 | **.65** | .31 | .01 |

- **SYNS with 56 places is reported only.** It is too small to be primary.
- **Wanderland needs at least 85 groups.** With 70 to 84, write the lower power into the plan before the run.
- **Three primary sets if Ropedia qualifies** (D41), two if not. All must pass. Its scan accuracy is unknown, so its τ decides.
- **If c is really about .28,** a set passes in only 18 to 33% of runs. A weak truth will end as "not shown".
- A2's power is not simulated. On exposed photos two lines gain 11 to 14%.

**Also report, no mark:** the split into set, place and view (section 4.1). It needs at least two different views per place. Wanderland has three photos per scene and TruckScenes four cameras. Fix the pairs in the plan.

---

# 3. Paper skeleton

**Title:** *Same Views, Same Mistakes: What Averaging Metric Depth Models Can and Cannot Fix*
If the view split fails: *How Far Can Averaging Metric Depth Models Go?*

**Abstract, five sentences**
1. Metric depth models now get shape right and size wrong, and they are known to fail on the same benchmark photos.
2. We measure how much of the size error is shared by separately built lines of models, on __ places [with / without __ homes] measured by laser, which no tested model is known to have seen.
3. Two lines share __ [__, __] of their squared size error, so averaging them helps by __% but no number of such lines could remove more than __%.
4. Of the shared part, __% belongs to the single view, __% to the place and __% to the data set, and one constant, which is worth 8.5% on the usual seven sets, gives __% here.
5. A reader that knows the class and the proportions of every object in a room, but not its size, is off by __ and errs together with the models (correlation __), which suggests that __.

| Item | Shows | Filled by | State today |
|---|---|---|---|
| **Fig. 1** | One view that fools both lines, and another view of the same place that does not | claim 1 run | waits for the run |
| **Table 1** | Sets, places, truth error τ, models, lines | dataset counts, τ measurement | τ missing; Wanderland groups not counted; TruckScenes 885 of about 3,300 files |
| **Table 2, main** | c, gain of two lines, ceiling, per set | claim 1 run, 2.3 | not registered |
| **Fig. 2** | Error against number of lines, measured and "if unrelated" | your LINES_SPEC on exposed sets; the camera condition on fresh sets | being computed; two more models to install |
| **Fig. 3** | Shared error split into set, place, view | claim 1 run; section 4.1 as a preview | exposed numbers done |
| **Table 3, warning** | One constant on the seven sets and on fresh sets, for all published models | K42; constants fixed before the claim 1 run | K42 approved, can run now |
| **Table 4, warning** | C1: 11.1% over MoGe-2, 3.8% [−1.3, 8.4] over a constant; W at home and away | C1 | **done** |
| **Fig. 4, explanation** | Error of the room reader against number of rooms; its link to the models' error | **K46** (new) | not built |
| **Table 5, explanation** | Swapped objects: does the mistake travel with the object or stay with the view, in both lines? | K41, then K1b | about one in two that K41 finds enough places |
| **Table 6, explanation** | Second opinions that failed: inserted objects .63, real objects .79, language model 3.3 times noisier | Block B; K2, K13c | first part done |
| **Appendix** | All ideas tried and how each died | ledger | current |

**Two versions.** *With Ropedia:* "homes, streets and roads", three primary sets. *Without:* "on foot in two cities and on roads in southern Germany", and no word about homes beyond Wanderland's. In both: nothing below about 1.5 m.
**Without K46 and K1b** the paper has claims 1 and 2 and no explanation. Then drop sentence 5.

**What a sceptical reviewer says first, in this order**
1. *"2611.20518 did this."* Answer: failures against size of error, public sets against new places, no averaging there. If the ceiling and the split are weak, **this reviewer is right.**
2. *"Your lines share an encoder and training sets."* True: eleven of the twelve models in that paper use a DINOv2 or DINOv3 encoder. We claim shared errors, not a cause.
3. *"Correlated errors have a floor. Textbook."* Yes. The number is the result, not the law.
4. *"The shared part is your ruler's error."* Table 1 and the .10 rule.
5. *"One truck, one scanner, two cities."* Limits section. Only more sets help.
6. *"Is the size missing in the photo, or do all models overlook it?"* Section 4. **This is the question worth a better paper.**
7. *"You chose this after your method failed."* Yes. Say it in the introduction, with the C1 table.

---

# 4. Does a single photo hold the missing metres?

## 4.1 First, where the shared error sits
Two lines, places with several photos. The trick: multiply line A's error on one photo with line B's error on *another* photo of the same place. What survives belongs to the place. What is lost belongs to the view.

| Part of one line's squared error (mean of 8 exposed sets) | Share |
|---|---:|
| Not shared: the other line does not make this mistake, so **the photo holds the answer** | **.65** |
| Shared, only in this view | .24 |
| Shared, tied to the place | **.13** (−.01 to .24) |
| Shared, whole set | −.02 |

By set, view / place: DDAD .58 / .02, HAMMER .33 / .24, NYUv2 .30 / .24, ETH3D .23 / .03, RELLIS-3D .14 / .11, FIORD .14 / .20, DIODE .12 / −.01, KITTI .11 / .17.

- **"Places with an odd size" are a small target.** Removing all place-tied shared error would cut the two-line average's error by about **10%**.
- **The view-tied part is about twice as large,** and larger than the place part in 6 of 8 sets.
- *Weak points:* errors of the truth in single photos also count as "view", and KITTI's two lines are off to opposite sides, which inflates "not shared".

## 4.2 A bound from above
Write a model's error as (what no reader of the photo could know) + (what this model reads wrongly). The first part is unrelated to anything computed from the photo. So for two lines:

> mean product of their errors = **missing part, squared** + mean product of their *misreadings*

If the two lines do not misread in opposite ways, **the mean product is an upper bound on what is missing from the photo.** Root mean square errors in ln, around the set averages:

| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two-line average, error | .071 | .062 | .121 | .122 | .115 | .172 | .232 | .285 | .090 | .121 |
| Missing part, **at most** | .067 | .054 | .085 | .114 | .102 | .085 | .221 | .262 | .074 | .093 |

- **For one model the honest answer is "the photo holds much more".** About two thirds of its squared error is not shared.
- **For the average it is "we cannot tell".** About 70% of what is left is shared: missing, or overlooked by all.

## 4.3 What could carry size and is unused?

| Cue | Could it carry the metres? | What would show within one CPU hour that it does not? |
|---|---|---|
| Sizes of known things | Yes, the main carrier | **K46.** If the room reader is no better than the models, class and proportions are used up |
| Exact products (a car model, a book) | Yes, very precisely | Count on 330 dev photos how many show one that two readers can name. Under 12%, as in K18: closed |
| Lens blur | Only with aperture and focus known | Compute the blur at network size from phone and camera data. Under one pixel: gone. [2612.12140](https://arxiv.org/abs/2612.12140) [S] trains on it, so it is not unused |
| Camera height above the floor | Only if height is known; it varies by person and rig | Already seen: 3 to 15% on EgoWalk |
| Regulated sizes (tiles, plates, doors) | Yes, where present | K13 and K18, step 0 |

**My answer: nothing that is both common and unused, as far as I can see.** The rest is rare or needs facts outside the pixels.

**A test I ran that does not decide it.** A perfect reader's error cannot be predicted from its own answer. On seven of ten sets distances vary so much more than errors that both stories give nearly the same number. HAMMER fits "missing" (slope −.02, against +.20 for added noise, but a very wide interval). ZEDD (+.22) and RELLIS-3D (+.34) fit *misreading*. Do not use it as evidence.

## 4.4 How to show that the metres are missing
**Failing models alone cannot prove absence.** "All readers fail" may always mean "all readers are poor". It takes a bound from both sides:

1. **From above, no new data:** 4.2 with four or more lines, taking the smallest product over pairs of lines.
2. **From below, by giving a reader *more* than a photo.** A photo shows less than the measured room does. So give a reader the exact boxes of all things in view, with only the unit of length removed. If even that reader stays uncertain, class, proportions and layout do not hold the metres. That is K46.
3. **Scaled twins as a check of the tools:** a rendered room and its copy, everything and the camera 20% larger, give the *same* photo. Every reader must give one answer to both. Mixed into the test, they show that 1 and 2 recover a known missing part.
4. **Then the two bounds meet or not.** If they meet within about 20%, the sentence is: *"in rooms, about __ of the size error is not in the kind of knowledge that today's models can use".* One search found no paper with such a number.

**Honest limits.** The bound from below holds only for the facts given. Brand, text and texture are left out, and could hold more. It also needs a reader that has stopped improving with more rooms. So it is a limit for *that kind of knowledge*, not for photos as such. Say this in the abstract.

---

# 5. New ideas out of point 4: two

## X6.1 The room reader *(a measurement, not a method)*
Take real photos with measured 3D boxes, divide all lengths by one unknown factor, and train a small model to guess that factor from classes, proportions and layout. Its error shows how much size "knowing what everything is" can give at best.
1. **Why true size:** it measures the main carrier of size directly. It gives claim 3 the cause it lacks.
2. **Kill test, K46, one CPU hour.** Box labels of SUN RGB-D (about 10,000 room photos). It contains NYUv2, where the ensemble's errors are stored. ARKitScenes would be worse: most members trained on it.
   - *Train* on all rooms outside NYUv2. *Score* on NYUv2 test photos, exposed, so this is diagnosis.
   - *Readers:* constant; class averages; class + proportions; + layout (boosted trees). Learning curve at 12, 25, 50 and 100% of the rooms.
   - *Label noise:* from pairs of photos that show the same object. Subtract it.
3. **Marks, fixed now.** D = best reader's error over the ensemble's, root mean square, same photos, both about their average.
   - **"Same wall":** D ≥ .8, the last doubling of rooms brings < 5%, and correlation with the ensemble's error ≥ .4 with its interval above .2. This kind of knowledge is used up.
   - **"Models leave size unused":** D ≤ .6. A ruler from objects deserves a new look.
   - **Otherwise: not shown.** If label noise is above half the reader's error: not readable.
4. **Data:** box labels only, one light download. **Please check its terms first;** I have not.
5. **GPU hours:** 0 / 0 / 0.

**Closest work:** scale from class sizes with over 900 classes, [2012.02371](https://arxiv.org/abs/2012.02371) [S]: a method for video; I saw no limit measured. **Weak points:** hand-drawn boxes, one old sensor, and rooms only. **Its power is not simulated;** the judge should do it with the real counts. **Chance of mark F: 0,** by design. Chance of a clear answer: about 50%.

## X6.2 Walk a little
Since much of the shared error sticks to the *view*, make new views: move the camera a little inside the model's own 3D shape, draw the photo again, predict, average.
1. **Why true size:** it adds no metres. It removes misreadings that belong to one viewpoint. Eight *real* photos of a place cut the ensemble's error by 21 to 29% on four sets.
2. **Kill test, K47, .3 GPU h:** ARKitScenes and Hypersim. Draw photo i from the place of real photo j, using the *true* depth. Does the model's error move toward its error on the real photo j? **PASS:** slope ≥ .5, interval above .3. **KILL:** slope ≤ .2. Then the content seen matters, not the viewpoint.
3. **Pass mark, prototype:** P2s, using the model's own shape and eight small moves; the same number of plain crops as control.
4. **Data:** none new.
5. **GPU hours:** .3 / .5 / .5.

**Against it:** averaging crops of one photo gave only +.7%, and a moved view shows the same things. **Closest work:** one search found training or tuning with drawn views, not averaging of answers. **Chance: 1%.** Worth .3 GPU h, because a KILL says that *what is seen* causes the shared mistakes.

---

# 6. Queue after D43

| # | ID | Next | Purpose | Chance of mark F |
|---|---|---|---|---:|
| 1 | X5.2 lens out of the target | K44, then prototype | method; a fail closes six ideas and X4.1 | 2% |
| 2 | Claim 1 | judge on 2.3, τ, group count | **paper, main result** | - |
| 3 | Claim 2 | K42, can run now | paper, warning | - |
| 4 | X4.3 borrowed focal | K40 | the judge expects no pass; settles X2.12 | 1%, was 5% |
| 5 | X1.9 **Arch:** start outside the ensemble | K3, K22 | method | 2% |
| 6 | X6.1 room reader | K46, CPU | paper, explanation | 0 |
| 7 | X4.4, X1.1 swaps (owner) | K41, K1b | paper, explanation | <1%, was 3% |
| 8 | X1.12 phone metres | owner, K8 | method | 2% |
| 9 | X6.2 walk a little | K47 | method and explanation | 1% |
| 10 | X1.4, X3.14; X3.2 | K2, K13c; K25 | method | 1%; <1% |

- **Out:** K43 and the new K39. **Parked:** X5.3 (1%), X4.1 (1%, until X5.2), X4.2, X2.1, X3.11.
- **At least one passes F: about one in ten,** was one in six. Most of the fall is X4.3 and X4.4.
- **So the paper now matters more than the next prototype.** Use the free CPU time for claims 1 and 2 first.
- **Count for this track:** 65 proposed (63 + 2), of which X6.1 is a measurement. My two add to the live ones; please take the closings of D43 from your ledger. Tests run to K47.

# 7. Open points
- **For the judge:** 2.3 is new since the first attack. Attack .10 and .25, "all primary sets must pass", and A2's missing power.
- **For you:** K1b out of claim 1's waiting condition (section 0); Wanderland's group count; τ for all sets; how C1 used MetricScenes; the terms of SUN RGB-D's labels.
- **For the owner:** nothing new. Depth Pro 2's licence would add a fifth line to Fig. 2.
- **The shared Python environment named in AGENTS.md was not at its path on this Mac today.** I used the system Python with its standard library only.
- **Not read:** the rest of 2611.20518's appendix, and the full text of all [S] papers.
- **My scripts** (`x6_*.py`) are in the session's scratch folder, not in the repository.
