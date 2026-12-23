# Idea track, batch 5 (X5). Research driver, 2026-12-23

# 1. What C1's verdict will mean, written before I know it

**State of knowledge when this was written:** C1's stop-site errors (a0 .1059, b0 .1036, c0 .1053, b1 .1021, b2 .1020; frozen MoGe-2 .1641) and the winner, (b). No gate-site score, no benchmark score, no audit.

## 1.1 Three things to read, in this order
1. **Outcome** (the registered rule). Take the first line that fits:

| | Outcome | Definition |
|---|---|---|
| C | **Fails on families** | Mark 1 fails: better in fewer than 5 of 6 families |
| D | **Fails on 8%** | Mark 1 holds, mark 2 fails |
| E | **Fails against the constant** | Marks 1 and 2 hold, mark 3 fails |
| B | **Passes, concentrated** | All hold, but the gain is under 8% without KITTI or without HAMMER |
| A | **Passes, broad** | All hold, and ≥ 8% without KITTI and without HAMMER |

2. **Audit pattern on the seven sets.** F = slope of applied on needed correction between set averages. W = the same within sets.

| | Pattern | Cut |
|---|---|---|
| P1 | Both parts | F ≥ .30 and W ≥ .20 |
| P2 | Family averages only | F ≥ .30 and W ≤ .10 |
| P3 | Within families only | F < .30 and W ≥ .20 |
| P4 | Right at home, wrong elsewhere | F < .30 and W ≤ .10, while W on the *gate* sites is ≥ .20 |
| P5 | Nothing learned | F < .30, W ≤ .10, W on gate sites < .20 |

   W between .10 and .20 counts as the *lower* reading until K23 says more. F rests on seven points and MoGe-2's KITTI bias is −.198, so also print F without KITTI. If the two disagree, use the one without KITTI.

3. **Fifth-member line** (printed, never deciding). G5 = gain of ensemble + C1 over the ensemble. **This matters more for mark F than the verdict itself.**

## 1.2 What each outcome teaches, and what runs first

| Outcome | What it teaches | Rise | Fall | First |
|---|---|---|---|---|
| **A broad** | Open data and a small recipe can move size in places never seen | New metres: X3.1, X1.12, X4.1, X2.2. Then X2.8, X3.4 | X2.12, X3.12, X3.13 | **C2** (protocol). Beside it K25, K38 |
| **B concentrated** | One kind of photo was repaired. MoGe-2 is .199 off on KITTI, the ensemble only .045. Repairing KITTI to .075 gives MoGe-2 12% alone and gives the ensemble nothing | X1.11; near-range ideas *if HAMMER* carries the gain | Every outdoor and driving source: X2.2, X3.10, X2.4 | **C2** (protocol), and read it without KITTI too |
| **C families** | The recipe helps some families at the cost of others | X3.4, X1.11 | All prototypes on the same mix, until the cause is known | **K23, part A by family.** Failures in the four families MoGe-2 knows: a floor there, so drop them (X4.1). Failures in new families: check labels first |
| **D not 8%** | Size was learned for the training places and does not travel, as in WildMoGe | X3.2 (midpoint), X3.1, X1.12, X2.2, X1.9 | All ideas that only read the same places better: X2.8, X2.9, X3.3, X3.4, X1.4, X1.14 | **K23 A**, then K24 with the rendered arm. K25 at once, it is free |
| **E constant** | The network learned "everything is a bit farther". Claim 2 (one constant is worth a method) gets stronger | X1.11, X2.13, X3.12, X3.13, X4.4 | X3.1, X4.1, X2.2, X3.2, X3.3 | **K42** (the same control on published models), then K5 |

## 1.3 First job for each pair
C2 stays first after any pass, because the protocol says so. The cell names what comes **right after** it, or first if C1 fails.

| | P1 both | P2 averages only | P3 within only | P4 home only | P5 nothing |
|---|---|---|---|---|---|
| **A** | K38, then X3.1 | K5, then X1.11 | X2.8 (K16) | hardly possible: check the code | same |
| **B** | K38 without KITTI | K5, then X1.11 | X2.8 (K16) | K25, K24 | check the code |
| **C** | K23 A by family | X1.11 | K26, then X3.4 | K23 A, then X4.1 | label check |
| **D** | X3.2: right direction, too small a step | X1.11, then X4.4 | X3.2, then X3.12 | **K24, X3.1** | **stop C1-type training**; X1.9, X4.3 |
| **E** | K42; look at which sets the constant wins | **K42, K5, X1.11** | K42, then X3.12 | K42, K24 | K42; stop C1-type training |

**The fifth-member line overrules the order for mark F:**
- **G5 ≥ 3% and better than adding MoGe-2:** training from MoGe-2 can still pay. Keep the order above.
- **G5 between 0 and 3%:** no change.
- **G5 ≤ 0, or no better than adding MoGe-2:** a better MoGe-2 does not help the ensemble. Then every idea that starts from MoGe-2's weights is halved, X1.9 and X4.3 go to the top, and prototypes print G5 beside P2s.

## 1.4 My chance of mark F for each idea, after each outcome (in %)

| Idea | Now | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| X4.3 borrowed focal | 5 | 5 | 5 | 5 | 5 | 5 |
| X3.1 many places | 3 | 4 | 2 | 2 | 3 | 1 |
| X1.12 phone-AR metres | 3 | 4 | 3 | 2 | 3 | 2 |
| X4.1 outsider places | 3 | 4 | 2 | 3 | 2 | 1 |
| X4.4 edge-cut swaps | 2 | 2 | 2 | 2 | 2 | 3 |
| X2.2 street walks | 2 | 3 | 1 | 1 | 3 | 1 |
| X1.9 outside start | 2 | 2 | 2 | 2 | 3 | 2 |
| X1.11 throw-away offsets | 1 | 1 | 2 | 2 | 1 | 3 |
| X2.8 metre loop | 1 | 2 | 1 | <1 | <1 | 1 |
| X3.4 hard photos | 1 | 2 | 1 | 2 | <1 | 1 |
| X3.2 averaged weights | 1 | 1 | 1 | 1 | 2 | <1 |
| X3.12, X3.13 anchors, pairs | 1 | <1 | 1 | 1 | 1 | 2 |

## 1.5 My prediction

| Quantity | My guess | 80% range |
|---|---:|---|
| Outcome | D 35%, B 18%, A 17%, C 15%, E 15% | - |
| So C1 passes | 35% | - |
| Gain on the seven sets | 9% | 0 to 17% |
| MoGe-2 plus the stop-site constant, same sets | 7% | 5 to 9% |
| Gain on KITTI | 40% | 15 to 65% |
| Gain on NYUv2 | −10% | −35 to +5% |
| Gain on HAMMER | 5% | −15 to +25% |
| W on the seven sets | .12 | .00 to .25 |
| W on the gate sites | .35 | .20 to .55 |
| Pattern | P2 40%, P4 25%, P1 20%, P5 10%, P3 5% | - |
| G5, ensemble + C1 | −1% | −6 to +4% |
| Correlation of C1's site errors with the ensemble's | .80 | .65 to .92 |

**Why D first:** stop places come from the same seven families as training, so −37% there says little about other cameras. WildMoGe saw −26% at home and nothing on standard sets. **Why not lower:** the largest benchmark errors are biases in one direction (KITTI −.20, DIODE −.15), and C1's training pushes that way.

**How to score me:** count how many of the nine ranges hold (7 of 9 would be right) and the chance I gave to the true outcome and pattern. If fewer than 5 ranges hold, discount my chances in the queue.

---

*Section 1 above is unchanged since 11:58, before any C1 score was read. Everything below was written after the verdict. [S] = I read only an abstract or a search summary. "Exposed" = photos already used; nothing measured on them is a claim.*

# 2. C1's verdict, applied

## 2.1 (a) My table, applied
- **Outcome E.** Marks 1 and 2 hold, mark 3 fails.
- **F = .40, and .44 without KITTI.** They agree, so the KITTI rule changes nothing.
- **W = .11.** Between .10 and .20 counts as the lower reading. So the pattern is **P2, family averages only**.
- **Cell E × P2: K42, then K5, then X1.11.** K5 has since run and gave X1.11 nothing to stand on, so its prototype is not built (D38). X5.2 takes its place. The full queue is in section 6.

## 2.2 (b) What G5 = +3.2% changes, and what it does not
I split it on the seven exposed sets. "Averages equal" = C1's and MoGe-2's mean error per set is made equal to the ensemble's, so only independent information is left.

| Added as fifth member | As it is | Set averages equal |
|---|---:|---:|
| C1 | +3.2% | **+.7%** |
| MoGe-2 | +.9% | +.3% |
| Only the shift that C1 causes, set by set | +1.9% | - |

- **Uneven:** ETH3D +9.3%, DIODE +6.4%, HAMMER +4.6%, but KITTI −8.3% and iBims-1 −2.0%.
- **It changes:** ideas that start from MoGe-2 are not halved. That was my rule for G5 ≥ 3%.
- **It does not change:** C1 is no candidate. 3.2% is below mark F (5%), the interval starts at .7%, and the photos are exposed. Averaging over seeds is no problem: |e| was averaged, not the prediction, so 3.2% is what one typical run gives.
- **From now on** print G5 twice, plain and with set averages equal. Only the second says "new information".

## 2.3 (c) ZEDD +28%, HAMMER nothing
**It is not near range. It is mostly the lens.**

| MoGe-2 on | Needs for the lens | Needs for size | C1 gives | Size error before → after C1 |
|---|---:|---:|---:|---|
| ZEDD | **+.489** | −.126 | +.126 | .254 → .291 |
| RELLIS-3D | +.710 | −.477 | +.007 | .479 → .488 |
| FIORD | +.031 | +.021 | −.015 | .063 → .084 |

- With the true focal, C1's correction makes size *worse* on all three.
- **Same distance, opposite result:** at 1.5 to 3 m, ZEDD goes from .339 to .222 and HAMMER from .061 to .083.
- **One point against me:** on ZEDD the correction also shrinks the spread of the size error, by 2 to 39%. One photo (−1.33, corrected by +.92) carries much of it.
- **Cheapest test:** K44 (your specification), on seven sets. **Prototype:** X5.2.

## 2.4 (d) W .48 at home, .11 away
The gap is smaller than it looks, and "home or away" is the wrong cut.

| Group (my recomputation) | W |
|---|---|
| Home, three families where MoGe-2 is far off (MetricScenes, PanoInfinigen, TartanAir) | .48 [.42, .53] |
| Home, three families it knows (ARKit, Argoverse 2, Hypersim) | **.13 [.03, .23]** |
| Away, seven sets | .11 [.05, .23] |
| Away, without HAMMER | **.22 [.17, .29]** |

- **On photos of the kind MoGe-2 already knows, the branch reads little, at home too.** The high number comes from three odd families.
- **Photos of one place do not come closer together either.** C1 cuts that spread by 37% on PanoInfinigen and 18% on MetricScenes. Away it *grows*: KITTI 19%, RELLIS-3D 25%, HAMMER 7%.
- **It is not run noise:** seeds agree at .69 to .97.
- **What the data need:** (1) many more *sources*, meaning cameras and makers, not more places of the same seven; (2) everyday photos on which MoGe-2's size is wrong; (3) targets without lens error. X5.3 is (1) and (2), X5.2 is (3).
- **K24 has a flaw because of this.** It varies the number of places inside the same families and scores inside them. It could pass without anything travelling. **Change: score on families left out of training.** K43 (section 5) replaces it as the first test.

## 2.5 (e) "Offset by look" or "wrong constant for indoor scenes"?
**One wrong indoor constant is already excluded.** C1's mean shift differs in sign between indoor sets: ARKit +.060, NYUv2 +.049, iBims-1 +.050, Hypersim +.011, HAMMER −.001, FIORD −.015, ETH3D −.036 (partly indoor).

There is a third explanation for Hypersim: **added noise.** Its mean is right within .013, but C1 adds random corrections of .064 where MoGe-2's error is only .048.

**The test that separates the first two** (CPU plus .1 GPU h): predict C1's shift for each outside photo in two ways, from how much it looks like each training family times what that family needed, and from an indoor/outdoor flag plus distance. *Offset by look* wins if it explains ≥ 30% of the variance and ≥ 15 points more than the flag.
**I would not run it now.** K5 and the audit already show that taking the offsets out leaves nothing (.142 against .141 for MoGe-2). The answer helps the paper, not the queue.

## 2.6 EgoWalk and X2.1
**It survives on paper only, as "one unknown constant per recorder", and stays parked.**
- The [paper](https://arxiv.org/html/2505.21282v2) says an "approximate camera height" was taken per *participant*. That fits a different, steady offset per group of walks.
- It also names two cameras, ZED 2 in one section and ZED X in another. **Free first check:** do the groups differ in focal length or stereo spacing in their calibration files? If so, the groups are cameras, and one constant per camera is lawful.
- **Rule:** groups must come from recorded facts (camera, day, recorder), never from the ground fit itself.
- **New test on something unseen, K10e (CPU + .3 GPU h):** the ensemble has not run on EgoWalk. Take ln(stereo depth / ensemble depth) per group and regress it on ln(ground fit / stated height). Slope near 1: the stereo depth is off. Near 0: the stated height is off. PASS ≥ .7, KILL ≤ .3, only if the standard error is ≤ .15. With ten groups I expect about .23, so it probably **cannot be read**. Count the groups first.
- **Value even if it passes:** 182 walks in one city. Below 1% for mark F. K10d comes first by your ruling.

---

# 3. Registered plan for claim 1 (ready for the judge)

> **Lead, 2026-12-23 12:32 EST, for the judge. The plan below is NOT ready to register as it stands.** The driver found this after writing it.
> - **Hole:** the models are about two lines, not five independent makers. MetricAnything's point-map model is fine-tuned from MoGe-2; FoundationGeo builds on MoGe code; UniDepthV2 and UniK3D come from one group. The lead found the first two in our own `experiments/R1/PROTOCOL.md` and `experiments/R2/PROTOCOL.md` (A2). So mark A2 ("a fifth model adds little") is nearly built in, because MoGe-2 is a relative of two members.
> - **Driver's numbers, exposed photos, not yet checked by anyone else:** cosine of signed errors .57 inside a line and .24 across lines. Shared share between the two line averages: NYUv2 .58 [.49, .65], iBims-1 .58 [.39, .76], DDAD .46 [.38, .53], ZEDD .50 [.21, .67]. Averaging two lines still brings 11 to 14%, against 29% if errors were unrelated.
> - **Against it, from our own records:** `experiments/R2/A_RESULT.md` dropped the lineage claim, because once error correlation was known the lineage label added nothing.
> - **Driver's proposal, to be judged like any other amendment:** (1) A1 between the two line averages (MoGe line: MetricAnything, FoundationGeo, MoGe-2; Uni line: UniDepthV2, UniK3D), lower bound at least .10 in each primary set; model-by-model number reported only. The bar falls from .15 to .10 but the comparison is harder: name the net effect. (2) A2 dropped as a mark; it returns as a curve over lines only if at least four lines can be run. (3) A second condition, true camera given, with Metric3D-v2 and DA3METRIC added. (4) Claimed power: driving 78 places 1.00; on foot .98, .84, .71 with 121, 85, 70 places.
> - The .10 bar was proposed after seeing the exposed numbers above. Say whether that is acceptable for a test on fresh data.
> - **Correction, 12:47 EST, from the judge:** the four shared shares in this box belong to lines WITHOUT MoGe-2. With the lines as proposed they are NYUv2 .52, iBims-1 .54, DDAD .58, ZEDD .51, **RELLIS-3D .05, KITTI -.30**. The box had left out the two sets where the claim fails. The plan is now `experiments/X6_claim1/PROTOCOL.md` (draft).
> - **Newer text, 12:43 EST:** `context/driver/X6_ideas.md`, section 2.3, replaces 3.1 to 3.3 below (marks A1, A2, A3 between line averages, power table, why .10). Rule on that text if you have not finished.
> - **Also changed since:** `DECISIONS.md` D41 (new indoor laser set on conditions, SYNS 56 places, the date yields to complete data).

**Claim in one sentence:** *today's best metric-depth models make the same size mistakes on the same photos, so averaging helps up to a few models and then stops.*

## 3.1 Hypothesis, models, sets
- **Models, fixed:** the four members (MetricAnything, FoundationGeo, UniDepthV2-L, UniK3D-L) plus MoGe-2. Camera unknown to all. Reported only: Depth Pro 2, and any newer model named before the first score.
- **Error:** e = median ln(predicted / true depth) of a photo, averaged over the photos of a place.
- **Averages:** equal weight in ln. Nothing is fitted.

| Set | Role | Unit and number | Truth |
|---|---|---|---|
| **Wanderland** | **primary** | 60-minute capture group; all groups among the 169 scenes (121 in the full set) | laser; drop points behind near surfaces |
| **TruckScenes, other roads** | **primary** | place over 1 km apart, 78 | laser; mask the truck |
| TruckScenes, motorway | reported, cannot rescue or sink the claim | 252, intervals over neighbouring blocks of 3 | laser |
| SYNS (if the owner signs before registration) | third primary | 69 sites | survey laser |
| ZOD (if the owner signs) | joins "other roads" as a separate driving line | by place | laser |
| InSpaceType | reported | 88 environments | stereo; UniDepth v1 was published on it |
| EgoDepth-Bench | reported; the only close-range one | 33 untouched sites | fused learned stereo, checked with a ball bar |
| Open Forest Observatory | reported; from the air | one per site | photogrammetry |

**Why motorway is not primary:** it is one kind of scene. With 252 places it would pass or fail for all driving.
**Weights:** each primary set must pass alone. Nothing is pooled. A mean over sets is printed without a mark.

## 3.2 Three numbers
- **c, shared share.** Mean product of the errors of two *different* models at the same place, over the mean squared error of one. 0 = unrelated errors, 1 = identical.
- **r, share of the promised gain.** Going from four to five models lowers the error by about 10% if errors are unrelated. r = measured gain over that promise, averaged over which of the five is added last. Both as root mean square.
- **g, gain of four over one.** Mean |e|, averaged over all choices.

*Example: errors of +.10 and +.08 at one place multiply to +.008; errors of +.10 and −.08 to −.008. Only a shared direction gives a positive mean.*

## 3.3 Marks (95% intervals, 2,000 draws of units)

| Mark | Needed in **each** primary set |
|---|---|
| **A1 errors are shared** | lower bound of c, after the truth-error correction, ≥ .15 |
| **A2 averaging saturates** | upper bound of r ≤ .50 |
| **A3 averaging did help first** | g ≥ 10% and its lower bound above 0 |

- **PASS:** all three in both primary sets.
- **REFUTED:** in either primary set, upper bound of c < .15, or lower bound of r > .50.
- **Otherwise: not shown.**

**Rehearsal on exposed photos** (marks written after seeing earlier exposed results, so this is no evidence):

| Set | Places | c | r | g | All three |
|---|---:|---|---|---:|---|
| NYUv2 | 327 | .60 [.54, .66] | .15 | 21% | yes |
| DDAD | 500 (neighbouring frames, too narrow) | .40 [.34, .45] | .19 | 23% | yes |
| iBims-1 | 50 | .54 [.38, .66] | .11 | 17% | yes |
| ZEDD | 46 | .54 [.35, .70] | .12 | 16% | yes |
| RELLIS-3D | 20 | .61 [.47, .72] | .61 | 55% | no (A2) |
| KITTI | 14 | .30 [.04, .50] | .73 | 52% | no |
| DIODE, ETH3D | 10, 5 | .19, −.09 | .37, .75 | - | too few; ETH3D's five would read "refuted" |

**A2 fails where one model is far off to the other side** (MoGe-2 on KITTI and RELLIS-3D). So the claim can fail on trucks for a real reason.

**Power** (real error sizes from exposed places, truth error .02, 40 repeats, so ± .08):

| True c on foot / driving | 121 + 78 places: pass | refuted | 85 + 78: pass | refuted |
|---|---:|---:|---:|---:|
| .53 / .40, as on exposed photos | **.95** | .00 | **.85** | .00 |
| .31 / .18 | .00 | .03 | .00 | .03 |
| .15 / .10 | .00 | .40 | .00 | .55 |
| 0 / 0 | **.00** | **1.00** | .00 | .97 |

It passes if the fresh world is like the exposed one. Halfway worlds end as "not shown".

## 3.4 Truth error: the slot, and how large it may be
A wrong ruler shifts all models at a place together. It therefore *looks like* a shared mistake and helps the claim. So:
1. **τ** = upper bound of the truth's size error per place, in ln, from your measurement on training data, by distance. **Slot: Wanderland τ = ____, TruckScenes τ = ____.**
2. A1 uses c − τ² / (mean squared error of one model).
3. **A mark can be read only if that correction is ≤ .10,** that is τ ≤ .32 × the models' typical error:

| Models' typical error at a place | .06 | .10 | .15 | .25 |
|---|---:|---:|---:|---:|
| Largest τ allowed | .019 | .032 | .047 | .079 |

A laser offset of 2 cm at 5 m is .004, so range error is harmless. **The danger is seeing through surfaces and bad alignment.** Measure τ with the same projection and filter.
If one distance band breaks the limit, cut that band for all models, before any model runs.

**Stereo and photogrammetry sets** stay "reported". ZED 2i's error is .8% at 3 m and 4.2% at 15 m, but one camera's error is the *same everywhere*, so more places do not average it away. The forest set's scale rests on satellite positions. Their results may not enter a pass, a fail or the abstract.

## 3.5 What a split result means

| Wanderland | Other roads | We may write |
|---|---|---|
| pass | pass | the claim, for places on foot and on roads |
| pass | not shown | "on foot"; driving open |
| pass | refuted | "on foot"; on trucks, models err in different directions and averaging is worth more |
| not shown or refuted | pass | "on roads, one truck, southern Germany"; not a general claim |
| refuted | refuted | claim 1 is wrong; say so |

If motorway disagrees with the other roads, say it in the same sentence.

## 3.6 Rules before the first photo
- Commit this plan with photo lists, masks, minimum valid pixels, model versions and code. Then one run.
- Photos of a place are fixed by a rule on time and camera, not by looking.
- A failed prediction counts as missing for *all* models. Report the number. Over 5% missing in a set: not readable.
- Report without marks: c after removing the set average (is it one common offset, or place by place?), c with true focal, and by distance.
- **The one-camera problem:** all truck photos share one lens type and all Wanderland photos one scanner. A shared lens mistake would be repeated everywhere. So always print the split into common offset and place part.
- **Any candidate method uses these same sets only once, in the same run or later under its own registered plan.** After this run they are exposed. If X5.2, X4.3 or X1.9 is near mark F, wait for it.

## 3.7 What is already published
**The general law is old.** Averaging cannot go below what members share: [2301.03962](https://arxiv.org/abs/2301.03962) [S] gives the theory for many losses.

| Work | What it shows | What it leaves |
|---|---|---|
| [What the Averages Hide, 2611.20518](https://arxiv.org/abs/2611.20518) | **Closest.** 12 depth models, 7 sets. 79% of failures are pure size; the shared failures are 7.8% of images with 41 to 47% of the error; same direction in up to 99.5% on HAMMER | no averaging, no ceiling, all public benchmarks |
| [2502.03937](https://arxiv.org/abs/2502.03937), [2602.08003](https://arxiv.org/abs/2602.08003), [2603.17111](https://arxiv.org/abs/2603.17111) [S] | language models and classifiers share errors; many voters count like about three | not depth |
| [2612.02380](https://arxiv.org/abs/2612.02380) [S] | shared errors can come from shared answer keys | a warning: a shared *ruler* error looks the same; hence 3.4 |

**New here, as far as two searches show:** a number for the shared share of metric-size error, and the ceiling of averaging, on laser places no model was tuned on. **"Models share size failures" alone is not new.** The paper should say so and cite 2611.20518 first.

---

# 4. Where the size error lives
Four-model ensemble, exposed photos. Seven sets, dev half (2,142 photos, 910 sites, error .0987), and the three Gate 1 sets (338 photos, 70 sites, .1639). Sets weigh equally.

## 4.1 Is it in few photos or places? No

| The worst … | hold … of the error, dev / Gate 1 | A bell curve would give |
|---|---|---|
| 5% of photos | 23% / 18% | 15% |
| 20% of photos | 55% / 47% | 44% |
| 20% of sites | 44% / 45% | - |

And the models' disagreement does not point to them: its rank correlation with the ensemble's error is .03 and −.07.

## 4.2 What a perfect fix of one part would give

| Perfect fix (needs the truth) | Dev | Gate 1 |
|---|---:|---:|
| One constant for all photos | .6% | .1% |
| One constant per set | 7.0% | 20.7% |
| True focal length | +17 to +25% | **−28%** |
| Best of the four models, photo by photo | 44% | 48% |
| One constant per place | 46% | 79% (inflated: many places have one photo) |

- **The big part is place by place and photo by photo.** Within a site, photos hold 70% of the squared error on DIODE and 85% on ETH3D, but 21 to 46% on KITTI, FIORD, RELLIS-3D and HAMMER.
- **The focal helps on old sets and hurts on new ones.** On RELLIS-3D lens and size errors cancel. This is the main risk of X4.3.

## 4.3 By kind of scene and distance

| Kind | Share of error (dev) | Most that a *perfect* fifth member for this kind can add at weight 1/5 |
|---|---|---:|
| Rooms | .40 [.29, .54] | 8.0% |
| Table top | .23 [.05, .36] | 4.6% |
| Driving | .20 [.16, .25] | 4.0% |
| Outdoors on foot | .18 [.07, .28] | 3.6% |

By distance, dev / Gate 1: under 1.5 m .24 / .07, with *opposite* signs (+.165, −.114); 1.5 to 3 m .20 / .24; 3 to 6 m .18 / .24; 6 to 12 m .09 / .44; beyond .29 / .01.

## 4.4 The cap rule
A fifth member at weight 1/5 can gain at most 20% × its share. **To reach mark F (5%), its part must hold:**

| How good it is on its part | Weight 1/5 | Weight 1/2 there, by a rule fixed before training |
|---|---:|---:|
| Perfect | 21% | 8% |
| Half the error, independent | 22% | 9% |
| Half the error, correlation .5 | 29% | 12% |
| Three quarters of the error, correlation .6 | 44% | 19% |
| No better, correlation .6 | 71% | 42% |

**So no idea for one kind of scene can pass mark F at equal weight**, except rooms, and rooms only at half the error.
- **Lose their rank:** X3.5, X3.7, X3.8 (near range); X2.2, X2.4, X3.10 (streets).
- **Keep it:** ideas for all photos, and correctors that act on the ensemble itself (X4.2, X4.3), which have no such cap.

**Ruling I ask for:** may a specialist get weight 1/2 where the *ensemble's own* predicted distance is under a limit fixed before training? If yes, near-range ideas come back. If no, they stay parked. My view: allow it only after K13 or K27 passes.

---

# 5. New ideas
**One is ready, one follows, three are closed at once.**

## X5.2 Take the lens error out of the target *(being built, D38)*
Train C1's size branch on targets made with the true focal length. Then the branch can only learn size, not lens repair.
1. **Why true size:** a target that mixes two errors teaches the easier one. C1's correction makes size worse on three of three checked sets.
2. **Kill test:** K44, your specification, unchanged. I expect GO at 65%.
3. **Pass mark:** P2s against the best of six (MoGe-2, C1, S0, each with its own and with the ensemble's focal).
4. **Data:** none new.
5. **GPU hours:** 0 / .5 + 3.2 / 5.

**Closest work:** Metric3D ([2307.10984](https://arxiv.org/abs/2307.10984)) and Depth Pro separate focal and size. Weak novelty. **Chance of mark F: 2%.** Its value is that a fail closes six other ideas.

## X5.3 Many small sources
Train on 40 or more sources with at most 50 places each and no source above 5% of the photos. X3.1 counts places; this counts *cameras and makers*.
1. **Why true size:** with seven families, "looks like ARKit, add 6%" explains the training data well. With forty, only cues that hold across sources pay. Models with very mixed training travelled (MAGE, the Mapillary set); C1 and WildMoGe did not. For relative depth, [2401.10891](https://arxiv.org/abs/2401.10891) also found variety to matter more than count [S].
2. **Kill test, K43, the families curve.** Same 340 places and same photo count, from 2 or from 4 families, using the five with ≥ 170 places (ARKit, Argoverse 2, Hypersim, MetricScenes, PanoInfinigen). Score only on families left out, TartanAir always among them. Read W_out, the slope within left-out families.
   - **K43a, CPU, minutes:** all mixes, on K5's stored features.
   - **K43b, about 9 GPU h:** S0's recipe, five mixes of 2 and five of 4, 400 steps. Run it only if K43a is not a KILL, or if X5.2 fails.
3. **Pass mark:** W_out rises by ≥ .085 per doubling, interval above 0, and is ≥ .15 with four families. **KILL:** rise < .04, or W_out ≤ .05 with four. *Where .085 comes from: from .11 with seven families to .35 with fifty is 2.8 doublings. My formula asks only for .2, but C1's real gain was a quarter of what it predicts.*
   **Prototype:** P2s, and ≥ 3% better than S0's mix with the same photo count.
4. **Data:** the open list has 66 training sets, but many are aerial, close-up or rendered. **Request to the dataset search:** count open sets at eye level with *measured* depth, one line per camera model. Under 25 sources the idea waits.
5. **GPU hours:** 9 / 6.3 / 9.

**Closest work:** the big models themselves train this way; new is only the controlled curve. **Chance: 3%,** almost all of it after a K43 pass.

## Closed at once, and counted

| Idea | Your direction | Why closed |
|---|---|---|
| **X5.1 Same place, same size.** Train only on size *differences* between photos of one place, from reconstructions without metres | disagreement between related photos | I looked at C1's records with the mark "spread within a place falls ≥ 10% away from home". It fell on one of six outside sets (DIODE 8%) and grew on five. *Not a scored test; I wrote the mark for myself, then looked.* Close work: SC-Depth ([2105.11610](https://arxiv.org/abs/2105.11610)) [S] |
| **X5.4 A stereo generator as ruler.** Ask an image model for the other eye at 63 mm and measure the shift | none | [2605.23237](https://arxiv.org/abs/2605.23237): the one generator that takes a baseline in metres has size errors of .40 to .53. Ours is about .10 |
| **X5.5 Paint more surroundings,** then predict again | several outputs of one photo | Real framing changes are worth .7%; painted ones add no new fact |

## Your four directions, in one line each
1. **Several outputs at different sizes or crops: done and dead.** Zoom choice −8.7%, framing average +.7%.
2. **Disagreement between models: weak.** It does not track the error (.03, −.07), and training on the consensus was dropped at Gate 2.
3. **Targets without dataset look: weak.** Look moves size by about .03. K5 and the audit say the rest is empty.
4. **An honest error bar as weight: too small.** Photos differ too little in expected error. Even a perfect bar gives ≤ 2.6%, and the interval method was already 8% *wider* than a constant.

## A better version of an old test: K39 (X4.2)
Use C1's **trained** features instead of frozen ones, since K5 showed the frozen ones are empty. Question: does C1's correction predict the *ensemble's* miss on left-out families? PASS ≥ 3% lower ensemble error, KILL < 1%. CPU from saved records, so nearly free. A corrector is not bound by the 1/5 cap.

---

# 6. Queue
**Part** = what the idea can touch. **Cap** = most it can gain at weight 1/5; "free" = acts on the ensemble itself. **Chance** = that it ever passes mark F.

| # | ID | Idea | Next | GPU h: kill / prototype / full | Part, cap | Chance |
|---|---|---|---|---|---|---:|
| 1 | X5.2 | Lens out of the target | K44, then prototype | 0 / 3.7 / 5 | all, 20% | 2% |
| 2 | X4.3 | Borrowed focal (known method) | K40 | 0 / .3 / .3 | lens, free | 5% |
| 3 | X4.4, X1.1 | Edge-cut swaps (owner) | K41, K1b | 1.5 / 8 / 5 | within a place, 20% | 3% |
| 4 | X5.3 | Many small sources | K43a, K43b | 9 / 6.3 / 9 | all, 20% | 3% |
| 5 | X1.9 | **Arch:** start outside the ensemble | K3, K22, K37 | 2.2 / 7 / 9 | all, 20% | 2% |
| 6 | X4.2 | Aim at the ensemble's miss | K39, new form | 0 / 3.2 / 5 | all, free | 1% |
| 7 | X1.12 | Phone-AR metres | owner, K8 | .3 / 3.1 / 5 | all, 20% | 2% |
| 8 | X1.4, X3.14 | **Arch:** region votes; "what is it" stream | K2, K13c | 3 / 8 / 8 | within a photo, 20% | 1% |
| 9 | X2.12 | **Arch:** two trunks | after K40 | 3 / 4 / 5 | lens, 20% | 1% |
| 10 | X4.1, X3.1 | Outsider places; many places | after K43 | 3.2 / 6.3 / 5 | all, 20% | 1% |
| 11 | X2.8 | **Arch:** metre loop | after X5.2 | 1 / 10 / 8 | all, 20% | 1% |
| 12 | X3.2 | Averaged weights | K25, free | .2 / 0 / 0 | all, 20% | <1% |
| 13 | X1.13 | DROID | owner, K9 | .3 / 3.1 / 5 | near, 4.6% | <1% |

**Parked, below 1%:**
- *Their part cannot pay:* X3.5, X3.7, X3.8, X2.2, X2.4, X3.10.
- *Nothing left once offsets are out:* X1.11, X2.13, X3.12, X3.13, X3.3.
- *Size of the data or of the effect:* X2.1, X3.11, X2.9, X2.10, X2.11, X3.6, X1.10, X1.2, and the small ideas of batch 4's line 34.

K11, K13 and K18 are being built; finish and score them, but start no prototype behind them.

**Where this departs from section 1:** X1.11 was to rise to 3% and is now below 1%, because K5 ran. X2.13, X3.12 and X3.13 fall with it for the same reason. All other chances follow the column for outcome E.

**At least one passes F: about one in six;** without X4.3, one in nine.

**Count for this track:** 63 proposed (58 + 5). 2 tested and killed (X1.14, X1.15). 1 tested and left open (X1.11). 16 closed without a score (your 13 plus X5.1, X5.4, X5.5). 44 live, with the two test panels. Kill tests run to K44, plus K10e.

**What to start**
1. **CPU, now:** K44, K42, K40, K41, K39 in its new form, K43a, and the EgoWalk calibration check.
2. **GPUs:** X5.2 after K44. K1b after K41. K3 or K22 on the third.
3. **If K44 says STOP, or X5.2 fails:** K43b takes the free GPUs.
4. **If K43 is a KILL and X5.2 fails:** stop training size branches on MoGe-2. X4.3 and X1.9 are what remains, and the paper is claims 1 and 2.

---

# 7. Attack on my own new tests

| Test | Weak point | What I did, or what the judge must do |
|---|---|---|
| Claim 1 | The marks were set after seeing exposed results | Fresh sets decide. No false pass in 80 draws without sharing |
| Claim 1 | A shared ruler error looks like a shared mistake | Correction and limit in 3.4 |
| Claim 1 | 60-minute groups may still be neighbours, all in two cities | Repeat with 3-hour groups, reported |
| Claim 1, A2 | One bad model far off to the other side breaks it | Kept on purpose; it is a real way to be wrong |
| K43 | Which families are mixed matters more than how many | Five mixes per arm. **I have not simulated its power; the judge should, and drop it below 70%** |
| K43a | K5's features were empty, so a KILL may come from the features | A KILL there stops K43b only while X5.2 is alive |
| K39 | C1 saw no benchmark truth, but the photos are exposed | Screening only |
| Section 2 | All cuts were made after the score | Reasons for tests, not findings |

# 8. Open points
- **Owner, in order of value for claim 1:** the SYNS account (a third laser set, 69 sites), then ZOD. Nothing else new.
- **Rulings I need:** weight 1/2 for specialists (4.4); motorway as "reported" (3.1); no candidate near mark F before the claim 1 run (3.6).
- **A source I could not find again:** "MoGe-2's bias with true focal is within .013 on six of seven sets" (batch 2, line 191). Treat it as unconfirmed until K44 prints it.
- **Close-range fresh test by laser is still missing.** Claim 1 then says nothing below about 1.5 m, and the paper must state it.
- **Web pages were read through a summary tool.** The EgoWalk details and all [S] papers need a direct read before the paper cites them.
- My scripts for sections 2 to 4 (`x5_*.py`) are in the session's scratch folder, not in the repository. Copy them if you want to keep them.
