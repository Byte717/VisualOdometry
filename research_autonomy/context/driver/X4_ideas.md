# Idea track, batch 4 (X4). Research driver, 2026-12-23

> **Lead, 2026-12-23:** the judges' rulings rule over the text below: `experiments/X4/<TEST>/AMENDMENT_1.md` for K40, K41, K42, K1b, K10c, K10d, K11b, K13c, K38, K39, and `experiments/X3/K25/AMENDMENT_1.md`. **K10d, K11b, K38 and K39 are not run.**

No model was run. I computed two things from saved error records (section 3) and simulated the new tests on made-up data (sections 1.1 and 8). C1/C2 rules, marks and verdict are untouched. No C1 gate or benchmark score was read.

**Words used**
- e = ln(predicted depth / truth), median per photo. S = the one number that turns a relative depth map into metres.
- *Mark P2s* = prototype mark, *mark F* = full-run mark (≥ 5% better when added to the four-model ensemble). Both as fixed earlier.
- *Dev half* = exposed photos for screening. *Pair correlation* = how strongly the site errors of two models move together (0 to 1).
- [R] = read through the fetch tool, main text and most of the appendix. [P] = page cut off, a part is missing. [S] = search result only. [N] = our records. The fetch tool gives a small model's summary, not the original wording.

---

# 1. What changed since batch 3

1. **The owner's main swap arm is empty.** K1's builder found **0 of 80** cases where a square tile matches the host's border but differs inside (`experiments/X1/K1/NOTES.md`). Surfaces are continuous: once the border agrees, the inside differs by only 1 to 2%. New design in section 5.
2. **C1 was not flat; I was wrong.** At step 1,700 the stop error is .1059 (a) and .1036 (b), against about .110 at step 680. So 700-step runs will probably fall under my own rule "S0 more than 3% worse: use 1,000 steps". Decide this once, on S0.
3. **Your mark simulation is right about the marks, but its gain labels are too high.** It adds private noise of .03 per site to the new model. After that, "true 8%" is a net gain of **5%**, and "true 12%" is **9%**. So P2s passes a net 5% in about 40% and a net 9% in about 94% of draws. That agrees with my 71% at 8%. P2s stays; my P2 was unfair to models with a bias.
4. **WildMoGe's table is now clear** [R]. With the true camera, error on standard sets is 13.6 before and 13.5 after; accuracy falls from 87.4 to 84.9.
5. **K7 is killed**, so X1.15 is closed. Its lesson reaches other ideas: section 1.1.
6. **The full dataset sweep** (238 entries) is worked in: section 7.2.

## 1.1 What K7 means for the other ideas
K7 measured the blur well (spread .088 with the laser's shape) and still failed (.252 with the ensemble's shape). So the predicted *shape* added about .24. How much shape hurts depends on how the metre is read. My simulation, made-up photos with depth from 1 to 3 m, gives this spread of the size error:

| How the metre is read | Relief typically wrong by 5% | by 10% | by 15% |
|---|---:|---:|---:|
| **Slope with a free offset** (K7's way) | .06 | .12 | .18 |
| One ruler at one near spot | .04 | .07 | .11 |
| Slope through zero | .01 | .02 | .03 |
| Median ratio to measured depth | 0 | 0 | 0 |

*In words:* if the model flattens depth by 10%, a slope with a free offset turns that into about 10% wrong size. K7 was worse than this table, since blur also folds at the focus distance.

| Group | Live ideas | What changes |
|---|---|---|
| **Same weakness as K7** | **X2.1 on Holopix50k** (the phone re-centres every pair, so the offset is free); **X3.11** (portrait depth maps) | X2.1: 2% to 1%, and only rigs *without* re-centring, read as a median ratio. Holopix and X3.11 wait for **K10d** |
| **One ruler at one spot** | X2.4 signs, X3.6 hands, X3.10 house fronts, X2.7 falling ball, X2.11 vernier, X1.16 floor plans | X2.4: 2% to 1%. X3.6 and X3.10: 1% to <1%. New shape check **K13c**, below |
| **Network reads metres off its own map** | X2.8, X2.9, X2.10, X1.4, X3.14, X1.10, X1.14 | Milder: many regions, and training can learn the usual error. X2.8: 2% to 1%. X2.9: 1% to <1%. K16 gets a true-shape arm |
| **Not affected** | X4.4 and X1.1, X4.1, X4.3, X1.9, X1.11, X1.12, X1.13, X2.2, X2.13, X3.1 to X3.5, X3.7, X3.8 | Labels come from measured or reconstructed depth, or from the focal |

**Changed kill tests**
- **K10d, new, CPU, before any Holopix work.** On K7's 23 ZEDD scenes with their stored ensemble maps: make a perfect stereo pair from the laser depth, add a random offset, fit the slope against the ensemble's shape. **PASS:** ln(slope) minus the ensemble's true size error spreads ≤ .06. **KILL** for all re-centred sources: > .12. I expect the kill.
- **K10b's "two halves agree" mark is void.** Both halves share the same wrong shape, so they agree and are both wrong. K10d replaces it.
- **K13c, new, CPU, with K2.** Take K2's objects with their *measured* height, read S through MoGe-2's map, compare with the true S. **PASS:** spread ≤ .08. **KILL** for one-spot rulers: > .12. K13's stop signs alone are too kind, since models know driving scenes well.
- **K32** (house fronts) gets the same check with the same marks. It tested the width only.
- **K18** (vernier) used true depth only. Repeat with the ensemble's shape; the pitch must stay within .03, because the teeth are .095 apart.
- **K16** gets one arm with the *true* shape. It cannot pass anything; it tells us whether shape or the idea failed. K7's laser line was the most useful number in its report.

**Second lesson.** K7 gave no warning on its two worst scenes: its own error estimate was .027 while the errors were .57 and .73. **Rule for all ideas:** a method may skip photos only by a test that was shown to predict *measured* error on training families, never by its own fit quality.

---

# 2. Novelty of the eight top ideas

| Idea | Verdict | Closest work, read | What would be ours |
|---|---|---|---|
| **X3.1** many places | **Partly done** | Mapillary's depth set (ECCV 2020) [P]: 100,000 photos were only slightly worse than 750,000, and far better than MegaDepth's 100,000 from 200 places. MAGE [2612.17342](https://arxiv.org/abs/2612.17342) [R]: 100K old frames 12.64, 5.02M old frames 12.62, 100K newly labelled frames **10.88**. Robot policies [2410.18647](https://arxiv.org/abs/2410.18647) [P] | A controlled curve of *places against photos* for metric size, scored on unseen places |
| **X2.2** street walks with GPS | **Mostly done** | Mapillary's set [P]: 50,000 reconstructions, 250 camera models, metres from GPS. WildMoGe [2606.02379](https://arxiv.org/abs/2606.02379) [R]: landmarks tied to geotagged street photos. AerialMetric [2606.29716](https://arxiv.org/abs/2606.29716) [P] | 360° photos (no unknown focal), virtual lenses, a check against laser |
| **X1.9** other trunk | **Open, but weak** | DepthCues [2411.17385](https://arxiv.org/abs/2411.17385) [P], 3D probing [2404.08636](https://arxiv.org/abs/2404.08636) [P], video models [2512.19949](https://arxiv.org/abs/2512.19949) [R]. None compares *errors* between trunks | Correlation of metric-size errors between trunk families |
| **X2.12** two trunks | **Already done** | Depth Pro [2410.02073](https://arxiv.org/abs/2410.02073) [R]: focal accuracy 60.0 from depth features, 74.4 with an own encoder, 78.2 with both. Depth Pro 2 [2611.26603](https://arxiv.org/abs/2611.26603) [P]: own focal network, 92M photos | Nothing in the method. See X4.3 |
| **X1.12** inertial metres | **Partly done** | SelfTune [2203.05332](https://arxiv.org/abs/2203.05332) [R]: tuned per environment. VIMD [2509.19713](https://arxiv.org/abs/2509.19713) [R]: needs the motion sensor at use time. Objectron [2012.09988](https://arxiv.org/abs/2012.09988) [R] | One general photo model trained on inertial metres, with an audit |
| **X1.1** swaps (owner) | **Partly done** | CutMix for depth [2405.17704](https://arxiv.org/abs/2405.17704) [R]: focal and seams not discussed. CutDepth [2107.07684](https://arxiv.org/abs/2107.07684) [R]: pastes depth into the photo. Geometry-correct pasting for 3D boxes [2104.05858](https://arxiv.org/abs/2104.05858) [R]. 3D Copy-Paste [2312.05277](https://arxiv.org/abs/2312.05277) [R] | Swaps between two *measured* photos, corrected for focal, with the size error read inside and outside |
| **X2.8** metre loop | **Partly done** | [2208.13241](https://arxiv.org/abs/2208.13241) [P]: a network reads its own point cloud to fix shift and focal, once, without metres. ScaleDepth [2407.08187](https://arxiv.org/abs/2407.08187) [R]: one pass | A loop that corrects the *metre* from one photo |
| **X3.5** near-range family | **Partly done** | EgoDepth-Bench [2611.30734](https://arxiv.org/abs/2611.30734) [R]: multi-view model tuned near range, .708 to .091, one seed | RGB-only, one photo, many homes, effect on far sets reported |

**Four consequences**
- **X2.2 drops.** Three of our four members already trained on Mapillary's GPS metres: MetricAnything, UniDepthV2, UniK3D [N].
- **X3.5 drops.** UniDepthV2 and UniK3D have near-range training data, yet fail on 53% and 43% of HAMMER photos. MoGe-2, without such data, fails on 24% ([2611.20518](https://arxiv.org/abs/2611.20518) [R]).
- **X1.1: light matters.** Random pasting made a detector worse (40.96 to 37.02). Correct size and place gave 41.80; adding correct light gave 43.79.
- **X2.8: small steps.** VIMD's three refinement rounds changed error from .120 to .117 in one setting and .131 to .111 in another.

---

# 3. Raising the odds

## 3.1 What our own records say about correlation
Site errors; dev half of the seven exposed sets, and the three spent Gate 1 sets.

| Pair | What they share | Dev | Gate 1 |
|---|---|---:|---:|
| MetricAnything, MoGe-2 | **starting weights**; different labels | - | **.93** |
| UniDepthV2, UniK3D | code, trunk, most data | .78 | .82 |
| MetricAnything with UniDepthV2 or UniK3D | trunk family, some data | .55 | .53 |
| FoundationGeo (DINOv3) with the other three | some data | .44 | .54 |

- **Starting weights matter most.** MetricAnything was tuned on about 20M photos and still errs like MoGe-2.
- **The trunk generation hardly matters.** That argues against X1.9.
- *Limit:* only three or four independent lines, and an error in the measured truth counts as shared.

**Mark F is hard even for today's members.** Gain from adding each one to the other three:

| Member | Dev half | Gate 1 |
|---|---:|---:|
| FoundationGeo | 9.2% | 10.1% |
| MetricAnything | 9.6% | .5% |
| UniK3D | .3% | 4.2% |
| UniDepthV2 | −1.4% | −8.0% |

Only FoundationGeo would pass 5% on both. This is a description. I do not propose to drop a member; reweighting is closed.

**What a fifth member needs** (four equal members, mean pair correlation .55):

| Its spread against a typical member | Pair correlation .55 | .45 | .35 |
|---|---:|---:|---:|
| Same | 1.7% | 4.2% | 6.8% |
| 10% smaller | 3.7% | 6.0% | 8.3% |
| 20% smaller | 5.6% | 7.7% | 9.8% |

**So being 10% more accurate is worth about as much as .1 less correlation.** A model that starts from MoGe-2 has a mean pair correlation of about .59.

## 3.2 Five choices that lower it by design

| # | Choice | Evidence | Idea |
|---|---|---|---|
| 1 | **Start outside the ensemble's weights** | the .93 above | X1.9, widened: any start that no member uses |
| 2 | **Train only on places no member has seen** | members share ARKitScenes, Argoverse 2 and others | **X4.1** |
| 3 | **Use a metre source no member has** | MAGE: same start, new labels, 12.64 to 10.88 | X1.12, X2.1, X2.4. *Not* X2.2 |
| 4 | **Aim at the ensemble's miss** | textbook method for regression; averages of regression models can gain from forced difference ([2302.00704](https://arxiv.org/abs/2302.00704) [P]) | **X4.2** |
| 5 | **Take the focal from a network with no depth training** | focal is the largest removable part [N] | **X4.3** |

For image classifiers, too, changing data and objective gave the most independent errors, and changing the seed the least ([2110.12899](https://arxiv.org/abs/2110.12899) [R]).

**K37, free, CPU, reported only.** From the published per-image results, print for all 19 models: spread, correlation with the ensemble, and gain as a fifth member (dev half). Add Block D's old model: it is the only one of ours that did not copy MoGe-2's scale branch. This shows how high mark F is.

## 3.3 The four new ideas

### X4.1 Outsider diet
Train the size branch on places that no member saw: PanoInfinigen, CARLA, MetricScenes without MegaDepth, OctoSense, EgoWalk, HoNY, KUCL, and the rendered sets of section 7.2. **Not HOI4D:** UniDepthV2 and UniK3D trained on it.
1. **True size:** new measured places. Its mistakes come from other places than the members' mistakes.
2. **Kill test, K38:** already trained. C1's run c0 had half its photos from new sites; a0 had the same learning rate without them. After C1's scoring, compare their correlation with the ensemble on the dev half.
3. **Pass mark:** correlation lower by ≥ .10, or the fifth-member gain ≥ 2 points higher. **Kill:** drop < .03. Prototype P2s.
4. **Data:** in hand, plus the open sets now downloading.
5. **GPU hours:** .2 / 3.2 / 5.
- *Limit:* c0 still starts from MoGe-2. By section 3.1 I expect a small drop.

### X4.2 Aim at the miss
Train the fifth model so that the *average of five* is right. For squared error this only moves the target: t′ = t − λ (ensemble − t). *Example:* truth 2.0 m, ensemble 2.2 m, λ = 1: the new model is asked for about 1.8 m.
1. **True size:** no new metres. It spends all its effort where the ensemble is wrong.
2. **Kill test, K39:** K5's saved features, ridge, λ of 0, 1 or 4 chosen on training families. Use only families new to the members; they have memorised the others.
3. **Pass mark:** the five-model average is ≥ 3% better than with λ = 0, on left-out families *and* on the dev half. **Kill** < 1% in both.
4. **Data:** in hand. Needs the four members' predictions on about 2,000 training photos.
5. **GPU hours:** .5 / 3.2 / 5.
- *I expect it to fail.* It works only if the ensemble's error can be foreseen, and S9 could not foresee it.

### X4.3 Borrowed focal
Use Depth Pro 2's small focal network as an extra vote on the camera, and keep the ensemble's size part.
1. **True size:** none directly. It removes focal error, which adds to depth error. It learned from 92M photos with recorded focal.
2. **Kill test, K40, CPU, no download:** the published results contain Depth Pro 2 with and without the true focal. Their difference is its focal error per photo. Give it half of the ensemble's camera vote.
3. **Pass mark:** ≥ 5% lower error on the dev half, interval above 0, no set more than 5% worse, and the constant guard. **Kill** < 2%.
4. **Data:** in hand. If it passes, the owner must accept Apple's research licence for one 94 MB file.
5. **GPU hours:** 0 / .3 / .3.
- **It also decides X2.12.** If 92M photos do not help, our 40,000 will not. So K40 goes before K19.
- *Against it:* another outside focal raised MoGe-2's NYUv2 error by 22 to 30% ([2612.32398](https://arxiv.org/abs/2612.32398) [R]), and the true focal hurt on RELLIS-3D. **Not a new method.**

### X4.4 Swaps cut along real edges (owner's idea, repaired)
See section 5.

---

# 4. Combinations

| Pair | Effect | Why |
|---|---|---|
| New metres (X1.12, X2.1, X4.1) + **X1.11** offsets | **adds** | Offsets let a set in even when its metre is doubtful |
| Any size idea + **X4.3** focal | **adds, with a risk** | They fix different parts. But focal and depth errors in the ensemble move together (.70 [N]), so fixing one alone can hurt |
| Any trained idea + seed averaging (X3.2) | **adds a little** | Removes run noise at no cost |
| X1.11 offsets + swaps across datasets (X1.1) | **cancel** | Both break the link between dataset look and size. A mixed photo has no single dataset offset |
| X3.4 hard photos + doubtful labels | **cancel** | Full weight on large errors needs exact labels |
| X3.2's midpoint to MoGe-2 + X1.9 or X4.1 | **cancel** | It pulls the model back towards MoGe-2's errors |
| X2.8 + X2.9 | **overlap** | Same evidence. K16 picks one |

**Combined recipe "Full-1"**
- **Base:** C1's winner (b), 1,700 steps, because it was still improving at the end.
- **Photos:** half from C1's seven families, half from outsider places (X4.1).
- **Metres:** one throw-away constant per family (X1.11). Families with a doubtful metre, such as EgoWalk, are left out of the "mean is zero" rule.
- **Output:** the weights of three seeds averaged, without the midpoint. The focal vote only if K40 passed.
- **Go rule:** at least two parts passed P2s alone, *and* the pair beats the better part by ≥ 3% (2 seeds, 3.2 GPU hours). Otherwise run the best part alone.
- **Cost:** 11.4 GPU hours. **Mark:** F. **My chance:** 5%.

---

# 5. The owner's patch swapping: one page from K1 to the full run

**What K1's build already tells us, before any score**

| Owner's question | Answer so far |
|---|---|
| Match only the border, let the inside differ | Hardly exists for square tiles: 0 of 80. With 20 times more places per host: 1% |
| Choose by measured depth or by the model's own output | Own output is not safe: all 7 "border matches" it found were really 16 to 69% off. **I recommend closing X1.3** |
| Large tiles | Rarely match, even with the inside equal. My recipe R1 (12 × 12 and 16 × 16 tiles) would not have enough swaps |

**The repair, X4.4: cut along real edges.** A chair in front of a wall already has a depth step at its outline. So the border needs to match only where the object *touches* a surface.

1. **Cut** an object from a measured photo. At least 60% of its outline must be a real depth edge.
2. **Place** it so that the contact points match the host's surface within 5%. Everywhere else the host must be farther away.
3. **Resize** by the two focal lengths, never enlarge. Match colour at the contact points only.
4. **New truth:** the object's own depth inside, the host's depth outside. The object must be ≥ 15% nearer than what it covers.
5. **Seam control:** the same object pasted back into its own photo with the same resizing and colour change. The prediction should not move.

K2 already has the masks, the ground rule and 256 checked pairs.

**Five points.** (1) *True size:* no new metres; breaks the link between dataset look and size. (2) *Kill test:* K41, then K1b. (3) *Marks:* in the table. (4) *Data:* C1's. (5) *GPU hours:* 1.5 / 8 / 5.

| Step | What | Rule | If yes | If no |
|---|---|---|---|---|
| **D0** | Old K1 | Main arm empty | Record "not valid", do not score | - |
| **D1** | **K41 supply**, CPU, 80 pilot cases, no model | ≥ 60% have 2 donors; contact limit loosened once to 8% | D2 | **30 to 60%:** go on, but add hosts until 240 hosts in ≥ 3 families have 2 donors. **< 30%:** stop X4.4 and X1.1 |
| **D2** | **K1b**, about 1.5 GPU h: K1 with the new arm. All marks unchanged but one: "≥ 60% of hosts have donors" becomes "≥ 240 hosts", since the number of scored hosts matters, not the share. Reviewer reads the new arm first | Seam control moves the host ≤ .01 | D3 | One blending repair, then stop |
| **D3** | Q1: is there an error beyond the controls? | X ≥ .03, interval above 0, in 3 of 5 families | D4 | Travel ≥ .30: go to D5 with S only. Else **stop all swap ideas** |
| **D4** | Q2: do models fail alike? Q3: can it be foreseen? | Amended marks of K1 | Both yes: the swapper stays possible | Either no: **no GAN, ever**. D5 with random swaps |
| **D5** | **Prototype**, 8 GPU h: 2 to 6 objects per photo, half the batch; S0; plain CutMix | P2s, *and* ≥ 3% better than CutMix | D6 | Stop |
| **D6** | **One** follow-up: swapper if D4 said yes; near-range X3.8 if near sets gained; else twins (K20) | ≥ 3% better than random swaps | Use it in D7 | D7 with random swaps |
| **D7** | **Full run**, 3 new seeds, 5 GPU h | Mark F, one look | D8 | Report as a better single model, or as a failure |
| **D8** | Fresh data, independent check | Registered first | Claim | No claim |

- **Fixed now:** ≤ 25% of the picture from donors; one donor photo ≤ 3 uses; donor and host never from the same place; half of the donors from another family, *unless* offsets are on.
- **Total if every step passes:** about 25 GPU hours with the swapper, 15 without.
- **My chance:** the prototype passes 15%, mark F 2%.

---

# 6. If nothing passes: three claims we could write

**Claim 1, the strongest. "Today's best metric depth models make the same size mistakes in the same places, so averaging helps and then stops."**

| Evidence we have | Value |
|---|---|
| Averaging four models, fresh data, scored once | 16.5% [5.2, 27.6] better than the model chosen beforehand |
| Share of the squared site error that is common to all four | .38 [.25, .46] dev half; .56 [.27, .65] Gate 1 |
| All four on the same side of the truth | 37% and 49% of photos (12.5% if independent) |
| Extra gain from *endlessly many* models of this kind | 21% [14, 35] and 9% [6, 18] |
| Attempts to recombine or rescale outputs | 26 of 33 killed |

- **Already published:** 12 models fail on the same photos, mostly on size; it contains no averaging [2611.20518]. **Ours:** signed errors, the limit of averaging, fresh data.
- **Lacks:** more fresh places (70 now, at least 150 wanted); a win over UniK3D on the fresh sets (8.1% [−8.2, 21.1]); a bound on errors in the truth.
- **Cheap next step:** K37. Then one open fresh set that is registered first. **Wanderland** is the best I see: laser, 335 scenes, indoor and outdoor.

**Claim 2. "On the public seven-set benchmark, one constant is worth as much as a new method."**
- **Evidence:** adding .06 to MoGe-2's log depth gives 8.5%. A similar shift makes the ensemble 7.8% *worse*. On the three Gate 1 sets the ensemble's bias is −.16, −.06 and +.13, so no single constant fits.
- **Lacks:** other models, and a test on other data.
- **Cheap next step, K42, CPU:** for all 19 published models, how much of the gain over MoGe-2 is left after *both* get their own constant? Then apply those constants to the three Gate 1 sets.

**Claim 3. "Asking what things are does not give a second opinion on size."**
- **Evidence:** the error of a ruler made from inserted people and doors correlates .63 with the ensemble's; that of real objects with known size ranges, .79. Photo comparisons by a language model are 3.3 times noisier.
- **Lacks:** a cause. All three tests are small, with one tool each. MAGE gets a real gain from object sizes on the 7% of photos where they are clear, so the claim must say "as an extra vote on any photo".
- **Cheap next step:** K2 and K1b. They show whether a model's size error travels with the object or stays with the photo.

**Advice:** one paper. Claim 1 as the main result, 2 as the warning, 3 as the explanation. C1 goes in whatever its result.

---

# 7. The new datasets

## 7.1 Kill tests that can run now

| Idea | Set | Test and mark | Verdict |
|---|---|---|---|
| **X2.1** fixed rig | **EgoWalk** | **K10c, CPU + .1 GPU h.** ≥ 150 walks: fitted camera height / stated height. **PASS:** spread over walks ≤ .04, *and* the ensemble's error still spreads ≥ .08 after one constant is removed. **KILL:** > .08, or < .05 | **Yes, now** |
| **X2.2** GPS metres | **OctoSense** | **K11b, CPU.** 60 drives: metres from GPS against laser, with 3 m of noise added to the GPS. **PASS:** spread ≤ .04, offset ≤ .03. **KILL:** spread > .08 | **Yes**, Philadelphia side only (222 drives). Panoramax's own part of K11 needs no owner either |
| **X2.2**, virtual views | **KUCL, THAB** | K11's third mark: MoGe-2-type error on cut-out views ≥ .10, spread ≥ .08 | Yes, .1 GPU h. KUCL is one campus and THAB nine drives, so a rough look only |
| **X3.1** many places | OctoSense + EgoWalk | K24 does not need them. Without New York they add about 360 places to 2,280, a fifth of a doubling. At K24's pass mark (3% per doubling) that is **under 1%** | **Not enough alone** |
| **X3.5** near range | none of the four | OctoSense is a car, EgoWalk is chest height, KUCL is a standing rig | **No.** K27 on HoNY and HOI4D needs no owner |

- **EgoWalk's doubtful metre does not block training.** With one throw-away constant per rig (X2.1, X1.11), only its *steadiness* matters. K10c measures exactly that.
- **For free:** fit fitted height = a × stated height + b over the walks. An offset b (shoes, mounting point) speaks for the depth; a slope a below 1 speaks against it. With 150 walks the slope is known to about .035, so a 5% error is only a hint.
- **X3.1 needs thousands of places at eye level.** Among open *real* sets only Panoramax is that large. So X3.1 and X2.2 should share one download. The rest are rendered rooms.

## 7.2 The sets from the full sweep

| Set | Use it for | Why, and the catch |
|---|---|---|
| **HSSD**, 211 houses | X3.1, X4.1. **First choice** | Copies of real houses, mostly real furniture brands, so sizes should be true. We choose the lens. We must render |
| **WMGStereo-150k**, nature part, 837 scenes | X4.1 | Rendered outdoor nature from new scenes. Metre unit not confirmed |
| **PBR-Rooms**, 1,000 rooms | X3.1 | Reject if the camera data is missing |
| **CM-EVS** (Blender part), 326 scenes | X3.1, virtual lenses | 360° views, any lens can be cut. True size unconfirmed |
| **Infinigen2** 4,000 and **WMGStereo** indoor 3,625 | X3.1's exchange test, X3.7 | Same generator as PanoInfinigen, which C1 already uses. Infinigen2 has **one** lens |
| **WristDepth-procedural** | X3.7, better than Infinigen2 | 55° to 125° lenses, exact. Number of scenes unknown; mask the gripper, or it becomes the ruler |
| **Homes of New York, HOI4D** | X3.5 | As planned. HoNY's camera data is not confirmed: check first |
| **GraspClutter6D** | **Screening (X3.15), not training** | Known accuracy (5 to 16 mm), four cameras, but probably one lab: worth one place in training |
| **GeoNadir, UAVFF3D** | nothing now | Seen from 60 m up. Aerial tuning made HAMMER worse, 26.0 to 31.7 [2606.29716]. UAVFF3D probably needs a Baidu account |
| **SANPO** | synthetic part for X4.1 | The real part has stereo labels its own paper calls noisy |

**The question that decides all of this: does a generated room count as a place?** The sets add about 9,200 rendered scenes to 2,280 places, or 2.3 doublings. If each counted fully, K24's pass rate would give 7%. But one generator draws all its rooms from the same rules, so 4,000 rooms may teach little more than 400. Four of C1's seven families are rendered already.

- **Step 1, K15 widened, CPU.** Sizes of doors, chairs and tables in all five rendered sets against real families. A set with an offset ≥ .08 gets a throw-away constant or stays out.
- **Step 2, a third arm for K24, + 3.2 GPU h.** 12.5% of the old places, filled up with rendered rooms to the same number of places as the 50% arm. Score on **real** held-out families only. **PASS** (rendered places count): ≥ 4% better than the 12.5% arm. **KILL:** < 2%. It needs about 900 frames, one per room, so fetch single archives and not the 3 TB.

**Two warnings**
1. **New York.** Wanderland (fresh test) covers homes and streets in New York and Jersey City. The rule for OctoSense must also hold for **SANPO's New York walks**, and Homes of New York needs a check.
2. **OctoSense has two labels** in `dataset_batch1.json`: "training" under driving, "fresh test" under motion. You decided training. Please correct the file, so that no later session uses it as a test.

---

# 8. Attack on my own tests (made-up data)

| Test | False PASS | Power | Weak spot |
|---|---|---|---|
| K38 | 0% at no drop, 0% at .05 | 50% at .10, 99% at .15 | c0 and a0 are one seed each; both start from MoGe-2 |
| K39 | < 1% | 25% at 3%, 91% at 5% | linear head only |
| K40 | 3% | 34% at 5%, 71% at 8%, 96% at 12% | dev half is exposed; "not shown" is likely at a true 5% |
| K41 | 0% at a true 45% | 56% at 60%, 100% at 75% | looks only at supply |
| K10d | 5% at .08 | 92% at .05; kills 80% at .14 | 23 scenes, one camera; ZEDD already gave K7's verdict |
| K24, third arm | 2 to 9% if rendered rooms are useless | 50% if each counts half, 91 to 98% if fully | two seeds; half value is a coin toss |
| K10c | 0% at .05 | 99% at .035 | walks by one person may share a mounting error |
| K11b | 1% at .05 | 100% at .03 | OctoSense's GPS is better than a phone's, hence the added noise |

K37 and K42 have no mark. They describe published numbers and choose nothing.

---

# 9. Queue

The last column is my chance that the idea *ever* passes mark F.

| # | ID | Idea | Next test | GPU h: kill / prototype / full | Status | Chance |
|---|---|---|---|---|---|---:|
| 1 | X4.4, X1.1 | Edge-cut swaps (owner) | K41, K1b | 1.5 / 8 / 5 | **ready** | 2% |
| 2 | X4.3 | Borrowed focal (known method) | K40 | 0 / .3 / .3 | **ready, CPU** | 5% |
| 3 | X4.1 | Outsider diet | K38 | .2 / 3.2 / 5 | after C1 scoring | 3% |
| 4 | X3.1 | Many places | K23, K24 with third arm | 9.9 / 6.3 / 5 | after C1 | 3% |
| 5 | X1.12 | Phone-AR metres | K8 | .3 / 3.1 / 5 | owner | 3% |
| 6 | X2.2 | 360° street walks | K11, K11b | .3 / 6.3 / 5 | **ready** | 2% |
| 7 | X1.9 | **Arch:** start outside the ensemble | K3, K22, K37 | 2.2 / 7 / 9 | queued | 2% |
| 8 | X1.11 | Throw-away offsets | K5 | .5 / 3.1 / 5 | building | 1% |
| 9 | X2.8 | **Arch:** metre loop | K16 with true-shape arm | 1 / 10 / 8 | under attack | 1%, was 2% |
| 10 | X2.1 | One fixed rig, no re-centring | K10a, K10c, K10d | .1 / 3.1 / 5 | **ready** | 1%, was 2% |
| 11 | X2.4 | Regulated-size things | K13c, then K13 | .5 / 4 / 5 | under attack | 1%, was 2% |
| 12 | X3.2 | Averaged weights | K25 | .2 / 0 / 0 | after C1 scoring | 1% |
| 13 | X3.3 | **Arch:** open readout | K23 D | 0 / 3.1 / 5 | after C1 | 1% |
| 14 | X3.4 | Give back hard photos | K26 | 0 / 3.1 / 5 | after K23 | 1% |
| 15 | X3.7 | Rendered near views, now with WristDepth | K29 | .1 / 3.1 / 5 | under attack | 1% |
| 16 | X3.5 | Near-range family | K27 | .3 / 3.1 / 5 | under attack | 1% |
| 17 | X1.4 | **Arch:** region vote head | K2 | 3 / 8 / 8 | queued | 1% |
| 18 | X3.8 | Near-range swaps (owner) | K30 | 1 / 6.3 / 5 | after D5 | 1% |
| 19 | X3.12, X3.13 | Anchor regression; matched pairs | K34 | 0 / 3.1 / 5 | after K5 | 1% |
| 20 | X3.14 | **Arch:** "what is it" stream | K13c, K35 | 1 / 6 / 8 | after K2, K6 | 1% |
| 21 | X2.12 | **Arch:** two trunks | **K40 first**, then K19 | 3 / 4 / 5 | waits for K40 | 1% |
| 22 | X1.13 | DROID | K9 | .3 / 3.1 / 5 | owner | 1% |
| 23 | X1.14 | **Arch:** detail branch | K6 | 1 / 4 / 5 | pilot running | 1% |
| 24 | X1.10 | **Arch:** memory of sizes | K4 | CPU / 2 / 5 | after K3 | 1% |
| 25 | X2.9 | **Arch:** unit-typed network | K16 | shared / 6.8 / 5 | under attack | <1%, was 1% |
| 26 | X3.10 | House fronts from maps | K32 with shape check | CPU / 4 / 5 | under attack | <1%, was 1% |
| 27 | X3.6 | Hands as ruler | K13c, K28 | .3 / 3.1 / 5 | data: owner | <1%, was 1% |
| 28 | X4.2 | Aim at the miss | K39 | .5 / 3.2 / 5 | after K5 | <1% |
| 29 | X2.13 | Swap twins (owner) | K20 | 0 / 3.1 / 5 | with K1b | <1% |
| 30 | X1.2 | Learned swapper (owner) | in K1b | 0 / 10 / 10 | gated, D4 | <1% |
| 31 | X1.3 | Own output (owner) | - | - | **I recommend closing it** | <1% |
| 32 | X2.10, X2.11 | **Arch:** windows in metres; vernier | K17, K18 with shape check | 1.5 / 8 / 8 | as before | <1% each |
| 33 | X3.11 | Depth stored in phone photos | **K10d first**, then K33 | 0 / 3.1 / 5 | waits for K10d | <1% |
| 34 | X1.5, X1.6, X1.7, X1.16, X2.5, X2.6, X2.7, X3.9 | small ideas | as before | ≤ 1 / 1-6 / 3-5 | as before | <1% each |
| T | X2.3, X3.15 | **Test data** | K12, K36 | .1 | ready; under attack | - |

- **At least one passes F: about one in four.** The numbers multiply to 37%, but the ideas share causes, so that is too high. Without X4.3, which is not a new method, a little less.
- **Count for this track:** 58 proposed (17 + 17 + 20 + 4), **1 tested and killed** (X1.15), 11 killed on paper, 46 live including two test panels. Kill tests run to K42.

**What to start**
1. **Now, CPU:** K41, K40, K10d, K10c, K11b, K37, K42, and K15 on the rendered sets. K13c as soon as K2 has run.
2. **After C1's scoring:** K38, K25, S0.
3. **Then** D2 (K1b), as soon as K41 passes and a reviewer has read the new arm.

---

# 10. Open points
- **Owner:** nothing new today, and one request less: Holopix50k is not needed unless K10d passes. If K40 passes: Apple's research licence for Depth Pro 2's focal file.
- **Dataset search:** (1) places at eye level that no member has seen, in the thousands; (2) other fixed rigs, even with an unknown lens spacing; (3) more *open* fresh test places at eye level with laser depth. Wanderland (335 scenes, laser) may close much of the gap to 150; please have its separate places counted, since all are in two cities.
- **Not read to the end:** Depth Pro 2's focal appendix, 3D probing's depth tables, MetricAnything's limits, the last parts of [P] papers. Mapillary's paper was read from extracted text; I read the metre and data parts.
- **MAGE's ablation** has one seed and no error bars, and does not say whether the recipe was the same for both label sources.
- **Section 3.1:** the halves for ETH3D follow the hash of its own scene list and may differ from ours. Locked ETH3D scenes were skipped before reading. The Gate 1 sets are spent.
- **Novelty of X4.1, X4.2 and X4.4** rests on one search each at most. Treat it as unknown.
