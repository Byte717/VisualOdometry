# Idea track, batch 1 (X1). Research driver, 2026-12-23

I ran no experiments. All marks below are fixed before any score. The C1/C2 rules, marks and verdict are untouched, and C1/C2 jobs go first.

**Words used**
- e = ln(predicted depth / truth), median per image.
- "Exposed dev half" = the `dev` half of the Block B panel (`code/b_panel.py`). The judge half stays closed until an idea reaches its full run.
- [O] = I opened the page or abstract through the fetch tool. [S] = seen in a search result only. [N] = from the project's own notes. No full paper was read end to end.
- Kill test, prototype, full run = stages 1, 2, 3.

---

# 1. The ranked queue

| # | ID | Idea | Kind | Kill test | GPU hours: kill / prototype / full | Status |
|---|---|---|---|---|---|---|
| 1 | X1.1 | Border-matched swaps between photos with measured depth (owner) | training signal | **K1** | 2 to 3 / 9 / 18 | new, ready |
| 2 | X1.12 | Inertial metres from phone video (Objectron) | new metres | **K8** | 0.3 / 3 / 18 | waits for the owner's licence yes, then a download |
| 3 | X1.4 | Vote head trained with wrong-size swaps | **architecture** | **K2** | 2 to 3 / 8 / 24 | new, ready |
| 4 | X1.9 | Scale trunk from outside the DINO family | **architecture** | **K3** | 1.5 / 7 / 20 | new, ready |
| 5 | X1.11 | One throw-away offset per dataset in the loss | training signal | **K5** | 0.5 / 3 / 9 | new, ready |
| 6 | X1.10 | Memory of measured sizes, looked up by region | **architecture** | **K4** | CPU after K3 / 2 / 6 | new, ready after K3's features |
| 7 | X1.6 | Paste catalogue products with listed dimensions | new metres | uses K2 | 0 / 6 / 18 | waits for K2 |
| 8 | X1.14 | Native-resolution detail branch | **architecture** | **K6** | 1 / 4 / 12 | new, ready |
| 9 | X1.13 | Robot-arm and stereo metres (DROID) | new metres | **K9** | 0.3 / 3 / 18 | new, needs download |
| 10 | X1.3 | Choose swaps by the models' own output (owner) | training signal | inside K1 | 0 / 3 / with X1.1 | ready |
| 11 | X1.2 | Learned swapper, the GAN part (owner) | training signal | inside K1 | 0 / 6 / 18 | gated by K1 and the X1.1 prototype |
| 12 | X1.5 | Swap tokens inside the network, then swap back | training signal | after K1 | 0.5 / 3 / 9 | waits for K1 |
| 13 | X1.7 | Pasted "internal standard" at test time | inference | inside K1 | 0 / 0.5 / 1 | ready |
| 14 | X1.15 | Lens blur with an aperture prior | physical cue | **K7** | CPU only / 1 / 3 | ready |
| 15 | X1.16 | Room dimensions from home floor plans | new metres | paper audit | 0 / 3 / 18 | needs the owner |
| - | X1.8 | Titrate the size of a pasted object at test time | inference | - | - | **killed on paper** |
| - | X1.17 | Shadow edges or other angles as a ruler | physical cue | - | - | **killed on paper** |

**Count for this track:** 17 proposed, 0 tested, 2 killed on paper, 15 live. Earlier campaigns are counted separately (51 ideas, 33 tested). X1.12 and X1.15 pick up earlier untested ideas (driver-8, driver-17); X1.14 is part of driver-1. The new part is stated in each entry.

**What I expect.** Most will fail. Only X1.12, X1.13, X1.6 and X1.16 bring in metres that are not already in our labels. The others can only make better use of metres we have. Order 1 is the owner's idea; if I ranked by chance of adding true size alone, X1.12 would be first.

---

# 2. Where a metre can enter one RGB photo

For a pinhole camera, `Z = f × size / pixels`. The photo gives only pixels. Scaling the whole world and the camera path by any factor gives the same sharp picture. So a metre must come from something with its own physical length:

| Carrier | Works where | Ideas here |
|---|---|---|
| Things of known size | common | X1.4, X1.6, X1.10 |
| Material texture (grain, weave, leaves) | near range, sharp pixels | X1.14 |
| Habits of photographers (camera height, standoff) | everywhere, but changes by dataset | what models already use; X1.11 tries to separate it |
| Lens opening in millimetres, seen as blur | near range, large lenses | X1.15 |
| Measured labels at training time | training only | X1.12, X1.13, X1.16 |

Angles carry no metre. That kills X1.17: a shadow's soft edge is about 0.0093 × the distance to the object that casts it, and that distance is known only in relative units, so the unknown scale cancels.

---

# 3. Part A: the owner's idea

## 3.1 Geometry

Donor photo A: focal f_A, depth Z_A. Host photo B: focal f_B, depth Z_B. All focals are in pixels at the size the network sees.

**Rule 1. An exact swap: turn the donor around the camera.**
- Map donor pixels with `u' = K_B R K_A⁻¹ u`, where R is a rotation about the camera centre. No depth is needed, so there are no holes and no approximation.
- New depth: `Z' = Z_A × [R K_A⁻¹ u]_z / [K_A⁻¹ u]_z`. For R = identity the depth numbers do not change at all.
- With R = identity this is a plain resize by `f_B / f_A`.
- For a level camera, sideways moves are a turn about the vertical. The object keeps its distance, stays upright and stays on the floor. **So: same row, any column.** Moving up or down tilts the object, so do not.

**Rule 2. Moving a thing nearer or farther is approximate.**
- Resize by `r = (f_B / f_A) × (Z_A / Z_T)` for a new distance Z_T.
- **Add, do not multiply:** `Z' = Z_A(u) + (Z_T − Z_A)`. The object's own thickness in metres stays the same.
- Size error of the resized picture for a part δ behind the centre: `(1 + δ/Z_A) / (1 + δ/Z_T)`.
- *Example.* Chair at 3.2 m, 400 px tall, f_A = 1600: height 0.80 m. Host f_B = 480, target 4.0 m: r = 0.24, so 96 px, and 96 × 4.0 / 480 = 0.80 m. Correct. A part 0.5 m behind has 2.8% size error. Fine.
- Limit: |ln(Z_T/Z_A)| ≤ .2.

**Rule 3. Never paste without the focal correction.** Same pixels with the donor's depth label but another focal is an object of the wrong size with a "true" label. It teaches false metres.

**Rule 4. Never enlarge donor pixels.** Need r ≤ 1. Otherwise blur gives the paste away.

**Correct depth afterwards**
- *Inside:* Z' from rule 1 or 2.
- *Outside:* the host's depth, unchanged.
- *Cut-out object:* visible only where it is in front of the host. Drop the pair if any host surface under the mask is nearer.

**Ground contact comes free with border matching.** A level floor seen at the same image row, with the same pitch, has the same depth only if the camera height is the same. If depth agrees along the border, camera height and pitch agree too.

**No seam inside a token.** MoGe-2 cuts the photo into 14 × 14 px patches that do not overlap. If the picture is already (14·h, 14·w) and `num_tokens = h·w`, the network does no resizing (`v2.py` rounds to h and w). A tile cut on that grid never puts a seam inside a token. This makes a pixel swap the same as a token swap at the input layer. It does not hold for the other models, so they have their own seam controls.

## 3.2 What the model's scale should do

- **Valid swap, right size.** The host's depth outside must not move, if the host was right. If the host was wrong by e_B, a well-sized object is new evidence, and a good model should move toward the truth. With model error sd σ_m and object-size sd σ_H, the right weight on the object is `β* = σ_m² / (σ_m² + σ_H²)`.
- **Wrong size by a factor k.** The object now says the world is k times nearer. The object's own vote should move by exactly **−ln k**. The whole picture should move by −β* ln k.
- *Example.* σ_m = .16, σ_H = .10 gives β* = .72. With k = 1.41 the scene should come 22% nearer. If a model moves 3%, it is ignoring most of the size evidence.

## 3.3 What swaps can and cannot teach

- **Within one photo: nothing about true size.** Only depth ratios enter. Everything shares the same unknown scale.
- **Between measured photos: no new metres.** Every label is a measurement we already had. The number of independent places does not grow. What changes is *which cue pays off*. The object's size stays right while room, camera and dataset change, so the network cannot answer from "this looks like dataset X". Our main training failure was learned dataset offsets, so this is a fair hope, but it is a hope about *use* of size information, not a new source.
- **New metres arrive only if the pasted thing brings its own size label from outside** (X1.6).

## 3.4 The owner's points, answered

| Point | Answer | Test |
|---|---|---|
| Similar depth hides seams but teaches little | I expect this is right | K1 compares full match with border-only match |
| Measured depth or the model's own output | Own output keeps the model's mistake: if it is 20% off in the host, it picks donors that fit the mistake, and self-made labels then hide the error | K1 has all four: {full, border} × {measured, own} |
| Near-identical swap should not move the prediction | Used as a validity rule | K1 arm 2 |
| Within-photo swaps cannot teach size | Agreed, left out | - |
| Between-photo swaps, resized | Rules 1 to 4 | K1, K2 |
| Drop the GAN if failures are not consistent | Rule in 3.6 | K1 |

## 3.5 Closest published work

- CutDepth, [2107.07684](https://arxiv.org/abs/2107.07684) [S]: pastes *depth values* into the photo at the same place. No geometry.
- Depth Anything, [2401.10891](https://arxiv.org/abs/2401.10891) [S]: CutMix on unlabelled photos, loss per region without scale.
- Geometry-aware copy-paste for 3D detection, [2104.05858](https://arxiv.org/abs/2104.05858) [S]. Same resize idea, for boxes.
- Targeted augmentations, [2302.11861](https://arxiv.org/abs/2302.11861) [O]: pasting animals onto other cameras' backgrounds helps on unseen cameras. Matched backgrounds (36.5) beat any background (34.7) and none (33.3). Best support for border matching.
- van Dijk and de Croon, [1905.07005](https://arxiv.org/abs/1905.07005) [O]: pasted cars; one 2019 network ignored their size and used height in the picture. Closest to K2.
- [PatchSwap](https://bmvc2022.mpi-inf.mpg.de/0996.pdf) (BMVC 2022) [S]: patch exchange for classification.
- Learned pasting against a target network, [1904.05475](https://arxiv.org/abs/1904.05475) [O]. The GAN part for detection.
- Procedural changes to scenes, [2507.00981](https://arxiv.org/abs/2507.00981) [S]: robustness of nine depth models.

**Not found in my searches:** focal-corrected swaps between measured photos to train *metric scale*, or β measured against β*. That is weak evidence of novelty. The parts are known.

## 3.6 The GAN rule

**Keep the swapper only if all five hold.** Otherwise drop it for good, with no retuning.
1. K1 mark Q1 (errors are real).
2. K1 mark Q2 (models agree on them).
3. K1 mark Q3 (errors can be foreseen from the swap).
4. The quarter of swaps predicted hardest has ≥1.5 times the mean excess error of random swaps, on unseen host places, with no more visible seams (probe AUC up by ≤ .05).
5. The X1.1 prototype with *random* swaps passes. A swapper must then beat random swaps by ≥3% at equal steps.

**Why so strict.** Our own failure-driven sampling did not beat uniform sampling (H09: +.0013 [−.0023, +.0047]; in H29 a uniform arm was best on native views). Random augmentation stays competitive with adversarial, [2111.12427](https://arxiv.org/abs/2111.12427) [O]. Adversarial augmentation can harm depth networks, [2411.02149](https://arxiv.org/abs/2411.02149) [O].

---

# 4. Kill tests, ready to run

**Common rules**
- Host and donor photos: C1 training families, sites with role `train` in `train_c1.roles` only. Assert that no gate or stop site is read.
- Keep frames that pass the C1 filter (al < .25, |e| < 1).
- Statistics: average within site, sites equal within family, families equal, 2,000 site-bootstrap draws, 95% intervals. Choose samples by sha256 of `x1:<id>`.
- Log every arm in the idea ledger. One look each. Repairs only where stated.
- Do not read any C1 model's benchmark score before C1's own single scoring.
- Rates: MoGe-2 at 10 images a second is yours. I *assume* 4 a second for each of the other four. Time 50 images first.

## K1. Do models fail in a consistent way on random valid swaps? (X1.1, X1.2, X1.3, X1.7)

> **AMENDMENT 1, 2026-12-23 09:42 EST, by the lead on the driver's request. Committed before any scoring run of this test; it is part of the specification.** The original text below is unchanged; where the two differ, this box rules. No PASS becomes easier.
>
> - **Q2 needs a second condition.** Remove from each model's G a cubic fit on the true step (per model and tile size), then take the same mean rank correlation: it must be >= .15 with its interval above 0. The raw mark (>= .30, interval above 0) stays.
> - If only the raw one passes, the finding is "models flatten depth steps". It does **not** count as Q2 for the GAN rule.
> - Why: 20% flattening of the step plus private noise of .08 gives a raw correlation of .41 to .54 with no shared failure, and 0 after the fit (checked independently by the lead).
> - **RULING 2 (lead, before any score): K1 is closed as "not valid" and must NOT be scored; the main arm is empty (0 of 80). Stage 3 returns "not valid". See `experiments/X1/K1/RULING_2.md`.**
> - **HOLD:** the amended parts must be built AND checked by an independent reviewer before the one scoring run. If the reviewer (stage 2) did not check them in finished code, the runner (stage 3) builds them, runs the self test and the pilot, does NOT score, and returns verdict 'not run' with the reason 'amended parts wait for review'. The lead then has them reviewed and starts the scoring run.

**Data.** ARKitScenes, Hypersim, MetricScenes photos, PanoInfinigen indoor, TartanAir V2. Argoverse 2 is out: its laser depth is too sparse for borders.
- 80 hosts per family (400), one per site; TartanAir up to 2 per site.
- 600 donor frames per family, spread over sites. Donor and host never share a site, except in arm 2.
- Same family only, so camera processing matches.

**Canvas.** Crop the host around its principal point to the nearest C1 shape's aspect, then resize evenly (no stretching, no enlarging). Run MoGe-2 with `num_tokens = h·w`.

**Tiles.** Squares on the 14 px grid: 6 × 6 tokens (3% of the picture) and 12 × 12 (12%). At least 2 tokens from the edge, depth known on ≥80%. 12 random places per host and size.

**Candidates.** Every donor × yaw −20° to 20° in steps of 5° × mirrored or not, mapped by rule 1, never enlarged. That is about 130,000 per host and size.

**Matching**
- *Border:* 48 points on the tile outline, at least 36 known. R90 = 90th percentile of |ln Z' − ln Z_B|. Accept R90 ≤ .05. If fewer than 60% of hosts get 2 donors, loosen once to .08.
- *Colour:* one gain per channel from the border, limited to 0.8 to 1.25. Then mean difference ≤ 25/255.
- *Inside*, without the outer token row: I = median |ln Z' − ln Z_B|. "Full match" I ≤ .05. "Border only" I ≥ .15.
- *Own output:* mean μ and sd s of ln depth over MoGe-2 and the four members, for each pixel. Distance between two pixels = Bhattacharyya distance of N(μ, s² + .02²). Same rules on μ, and accept the same share of candidates as the measured arm.
- Take 2 at random from the best 20 by (R90/.05 + colour/(25/255)).
- Hard cut, no blending.

**Arms, per host and size**
| Arm | Count | Truth |
|---|---|---|
| 0 untouched host, untouched donors | - | own depth |
| 1 same-place re-paste through the same code | 1 | host |
| 2 near-identical: I ≤ .03, R90 ≤ .05, closest look, same site allowed | 1 | donor inside |
| 3 seam only: host's own tile with the colour step of arm 5 added at the border, fading over 1.5 tokens | 2 | host |
| 4 full match, measured | 2 | donor inside |
| 5 **border only, measured (main arm)** | 2 | donor inside |
| 6 full match, own output | 2 | donor inside |
| 7 border only, own output | 2 | donor inside |
| 8 no match (plain CutMix, focal corrected) | 1 | donor inside |
| 9 wrong size: arm 5 enlarged 1.41 times inside the same tile | 1 | knowingly wrong label |

That is 28 pictures a host, 11,200 in all, for MoGe-2. The other four models run arms 0, 1, 3, 5, 8 at the large size only.

**Measures.** r(u) = ln(prediction / truth).
- *Host shift* = change of the median outside the tile, against the untouched host.
- *Step error* G = median r inside − median r in a 3-token band outside.
- *Excess* X = |G of arm 5| − max(|G of arm 3|, |G of the same tile in the untouched donor|).
- *Travel:* regress the tile's error in the swap on its error in the donor photo (weight a_A) and on the host's error (a_B).
- *Seam probe:* logistic regression on MoGe-2 border tokens, arm 5 against arm 1, five folds by host. Report AUC.

**Marks**
- **Valid test:** arm 1 median |host shift| ≤ .003; arm 2 ≤ .01; ≥60% of hosts have 2 donors in arm 5. If arm 3 has larger |G| than arm 5, seams dominate: one repair with Poisson blending, then stop.
- **Q1, errors are real:** X ≥ .03 with interval above 0 for MoGe-2, and in ≥3 of 5 families.
- **Q2, consistent:** mean rank correlation of signed G (arm 5 − arm 3) among MoGe-2, UniDepthV2 and UniK3D ≥ .30, interval above 0.
- **Q3, foreseeable:** boosted trees (200, depth 3, rate .05; five folds by host site) predict signed G from: true step, its size, tile size, border depth, host depth, row, donor relief, focal ratio, yaw, colour gap, R90. Need held-out R² ≥ .10, **and** ≥ .05 above a one-variable model that uses only the true step.
- **Full against border:** the owner's worry is confirmed if X of arm 4 ≤ half of X of arm 5.
- **Measured against own:** use own output only if ≤10% of arm 7 has measured R90 > .08 *and* labels made from own output hide ≤20% of |G|. Otherwise measured depth only, and X1.3 is killed.
- **Travel:** a_A ≥ .30 with interval above 0 means size errors go with the content, which supports X1.4. a_A ≤ .10 means whole-photo context decides.
- **X1.7, for free:** correlation between the tile's error (readable without host truth) and the host's error, arm 8, within family. Kill if < .30.

**Verdict for X1.1.** Kill the dense "gap" loss if Q1 fails. The scale-only prototype may still run if a_A ≥ .30, since it needs local size evidence, not step errors. If both fail, X1.1 is killed.

**Cost.** About 38,000 predictions: 2 to 3 GPU hours, splits over 2 GPUs. Matching is under an hour on one of them.

## K2. How much do models trust the size of an object? (X1.4, X1.6)

> **AMENDMENT 1, 2026-12-23 09:42 EST, by the lead on the driver's request. Committed before any scoring run of this test; it is part of the specification.** The original text below is unchanged; where the two differ, this box rules. No PASS becomes easier.
>
> - **New arm, own photo:** enlarge the object in its OWN photo by 1.19 and 1.41 about its foot point. Shrink the photo first so that object pixels are never enlarged. Same scrambled control. Drop a pair if more than 1% of the old outline stays uncovered (added by the lead: enlarging about one point does not cover every shape).
> - **Read beta twice:** on ln Z and on ln(Z / predicted focal). With an unknown camera a model can answer a bigger object with a longer focal, which hides the use of size in ln Z.
> - **PASS** needs beta_net <= .5 beta* on both readouts AND in the own-photo arm, in the same number of models as below. If only the cross-photo arm is low, the verdict is "paste disbelieved": no support for X1.4, which drops behind X1.9. **KILL** unchanged.
> - Report only: slope of the untouched photo's error on (ln height - class mean), within family.
> - **HOLD:** the amended parts must be built AND checked by an independent reviewer before the one scoring run. If the reviewer (stage 2) did not check them in finished code, the runner (stage 3) builds them, runs the self test and the pilot, does NOT score, and returns verdict 'not run' with the reason 'amended parts wait for review'. The lead then has them reviewed and starts the scoring run.

**Objects.** From the K1 donors plus MetricScenes people. Grounding DINO and SAM 2.1 as in `b1_ruler.py`, words: chair, stool, toilet, bin, backpack, bottle, potted plant, lamp, monitor, suitcase, refrigerator, washing machine, person, bicycle, car, bench. Keep a mask if it is off the picture edge, has depth on ≥70%, stands at least 5% in front of its surroundings except at the bottom, and meets the ground within 3%. Height = pixels × Z / f.

**Placing.** 300 host-object pairs over the five families, donor and host from different sites. Foot point on a level measured surface, |ln(Z_T/Z_A)| ≤ .2, viewing row within 4°, no nearer host surface under the mask at any k. Rule 2. Foot point fixed for all k.

**Doses.** k = 0.5, 0.71, 1, 1.41, 2. Never enlarge donor pixels; skip k = 2 where that would happen.
**Controls.** (a) Same mask and k with the object's pixels phase-scrambled. (b) Object cut and re-pasted in its own photo at k = 1.

**Measure.** β = −slope of ln(predicted depth outside the mask) on ln k, over k = 0.71 to 1.41. β_net = object − scrambled. β* from section 3.2, with σ_m from the untouched hosts and σ_H from the measured heights of that class (classes with ≥15 objects). All five models.

**Marks**
- **PASS (used too little):** β_net ≤ .5 β* in ≥3 of 5 models, *and* β_net above 0 (interval) in ≥2 models.
- **KILL (already well used):** β_net ≥ .8 β* in ≥3 models.
- **Not read:** interval includes 0 in ≥4 models. X1.4 and X1.6 drop below X1.14.
- Anything else: inconclusive, X1.4 stays behind X1.9.
- Fewer than 150 pairs or 5 classes: not run, say so.
- *Reported:* does the k = 1 paste lower |e| outside, most of all where the host was badly wrong?

**Cost.** 2 to 3 GPU hours, 1 hour of it detection. Limits: no shadows, no reflections.

## K3. Is the shared error a DINO error? (X1.9)

> **AMENDMENT 1, 2026-12-23 09:42 EST, by the lead on the driver's request. Committed before any scoring run of this test; it is part of the specification.** The original text below is unchanged; where the two differ, this box rules. No PASS becomes easier.
>
> - **Not read** (no PASS, no KILL, and the clause that closes every "other encoder" idea does not apply) if the DINOv2 control's within-family spread on the dev half is above .20.
> - **Share of the ensemble's error:** within family fit p = c + a*t + b*E (p = the head's ln depth, t = true ln depth, E = the ensemble's error); share = b/a. **KILL now also needs** the upper end of the 95% interval of the drop in share (control minus trunk) to be below .20. Otherwise "not resolved".
> - **Same grid:** also run the DINOv2 control at 378 px (27x27, for SigLIP 2) and 224 px (16x16, for V-JEPA 2). PASS and KILL must hold against the original control AND the control at the trunk's own grid (the lead's reading, so that no mark gets easier).
> - **Positive control:** the same head on MoGe-2's own cached features. If the interval of its share includes 0, the test cannot see sharing: not read.
> - **"Not resolved" and "not read" are no support:** X1.9 is then parked and gets no prototype (added by the lead).
> - Why: noise in a weak head hides shared error. The lead's own simulation (300 photos, ensemble spread .12, shared part .08, a trunk that shares nothing) gives a mean drop in correlation of .32 at head spread .17, .27 at .20, .23 at .23 and .18 at .29, where the .15 mark is met in only 67% of draws. The new KILL rule has low power for the same reason, hence the last rule.
> - **HOLD:** the amended parts must be built AND checked by an independent reviewer before the one scoring run. If the reviewer (stage 2) did not check them in finished code, the runner (stage 3) builds them, runs the self test and the pilot, does NOT score, and returns verdict 'not run' with the reason 'amended parts wait for review'. The lead then has them reviewed and starts the scoring run.

MoGe-2 uses DINOv2. MetricAnything's point-map student starts from MoGe-2. FoundationGeo starts from DINOv3 [S]. UniDepthV2 [O] and UniK3D [O] start from DINO weights. **So the ensemble and its base share one family of pretraining.** Nobody here has tested whether that is why their errors agree.

**Trunks, frozen**
| Trunk | Role | Licence |
|---|---|---|
| DINOv2 ViT-L/14 | control | Apache 2.0 (from memory, check) |
| `google/siglip2-so400m-patch14-384` | learned from captions | Apache 2.0 [O] |
| `facebook/vjepa2-vitl-fpc64-256` | learned from video | MIT [O] |

**Set-up.** Full frame squeezed to each trunk's square input, log aspect as extra input. Save an 8 × 8 grid of features plus the mean. Same small head for all: one attention query (4 heads, width 256), then an MLP. Five seeds averaged. No MoGe-2 feature goes in.
- *Target:* median ln predicted depth of MoGe-2 (`lpm` in `predict.py`) minus e. That is the photo's true typical depth.
- *New error:* e + p − lpm.
- *Data:* C1 role `train`, views v0, families equal. Stop sites choose the step. MoGe-2 must be run once on the training views to get `lpm`.
- *Score:* exposed dev half, ten families.

**Measure.** ρ = within-family correlation of the head's error with the ensemble's error. sd = within-family spread.

**Marks**
- **PASS:** ρ lower than the DINOv2 control by ≥ .15, paired interval above 0, and sd ≤ 1.15 × control.
- **KILL:** drop in ρ < .05, or sd > 1.3 × control.
- Between: inconclusive, no second try.
- **If both trunks are killed:** close every "use another encoder" idea. The shared error then lies in the photos, the labels or the shared training sets.

**Cost.** About 1.5 GPU hours. 8 to 10 GB of weights.

## K4. Can a memory of measured patches tell size? (X1.10) CPU after K3

- **Memory:** each of the 64 cells of each training view: its feature and m = ln(true metres across the cell) = ln(Z × cell width / f).
- **Query:** each cell of a dev-half photo. Take the 16 closest entries from at least 4 sites. Vote v = weighted median of m.
- **Correction** for the photo: c = median over cells of [v − ln(metres across the cell by the ensemble's depth and focal)], using the 30% of cells with the closest matches. Covered = at least 8 cells agree within a factor of 1.5.
- Run with DINOv2 and with SigLIP 2 features: two looks, both logged.
- **Controls:** labels shuffled within family; whole-photo lookup with 8 neighbours.
- **PASS:** Block B's Stage 1 rule (spread ≤1.5 × ensemble, correlation ≤ .3, coverage ≥50%) and better than both controls. **KILL** otherwise.
- **Unlike the killed other-fields-4:** that compared model outputs with each other. This uses measured metres.

## K5. Can size be learned without the dataset offset? (X1.11)

- **Features:** frozen MoGe-2 class token plus mean patch token on C1 training views (0.5 GPU hour, shared with K3). Then ridge regression on CPU.
- **Arms:** (a) plain: predict −e. (b) within: subtract each family's mean from features and from −e before fitting; predict with no offset. (c) family means only.
- **Test:** leave one of the seven families out in turn, then the exposed dev half.
- **PASS:** (b) lowers |e| by ≥3%, interval above 0, over the held-out families, and by ≥3 points more than (a).
- **KILL:** (b) gives no gain in ≥5 of 7 held-out families **and** C1's correction audit shows a within-family slope ≤ .10 on the benchmark sets. Both are needed, because S9 already showed that frozen features alone are weak.
- Between: prototype when a GPU is idle.

## K6. Do sharp pixels carry size? (X1.14)

> **AMENDMENT 1, 2026-12-23 09:42 EST, by the lead on the driver's request. Committed before any scoring run of this test; it is part of the specification.** The original text below is unchanged; where the two differ, this box rules. No PASS becomes easier.
>
> - Report only: the detail gain on the held-out tenth of the training sites. If sharp pixels help there but not on the dev half, the finding is "does not transfer", not "no size information". Marks unchanged.

- 16 random 224 px crops per photo from stored frames with long side ≥1,000 px. Frozen DINOv2 ViT-B sees one crop only, with no position. A small head predicts ln(true metres across the crop).
- **Detail control:** the same crops first shrunk to the 1,200-token size of our scale branch, then enlarged back.
- Fit on C1 `train` sites, score on the dev half (photos ≥1,000 px).
- **PASS:** sharp crops cut the spread of vote error by ≥10% against the control, interval above 0, **and** the photo-level median vote passes Block B's Stage 1 rule.
- **KILL:** detail gain < 5%.
- **Limit:** our stored frames stop at 1,024 px. That is 1.6 to 1.8 times the 1,200-token input, but about the same as MoGe-2's largest setting. So a pass helps our branch only, and a kill holds for this range only. The real question needs full-size originals.
- **Cost:** 1 GPU hour.

## K7. Does lens blur give scale if everything else is known? (X1.15) CPU only

- ZEDD, now exposed. True aperture and true focal given. F16 frame as the sharp reference.
- Per edge, measure the extra blur of the F2.8 frame. Fit blur against 1/Z_rel, with the ensemble's shape. The slope gives scale.
- **KILL:** sd of log scale > .20, or fewer than half of the scenes usable. This is the easiest possible version, so failure ends it.
- PASS only opens a second test with an unknown aperture.

## K8. Are phone-AR metres good, and do models fail there? (X1.12)

**Source.** Objectron: 14,819 phone videos, ten countries, five continents, nine everyday object classes, with camera poses, sparse 3D points and planes from the phone's AR tracking. The paper says translation and scale "are on the metric scale" [O], [2012.09988](https://arxiv.org/abs/2012.09988). It is not in the training lists I read for UniDepthV2 and UniK3D. MetricAnything's list is not fully visible.

**Sample.** 270 videos, 30 per class. Read `geometry.pbdata` and 3 frames per video. Byte cap 30 GB on node disk.

**Checks and marks**
1. *Usable:* ≥80% of videos have 3 frames with normal tracking and ≥50 AR points in view at 0.2 to 10 m. **Kill below 50%.**
2. *Are the metres right?* Test the same phone technology where we have a laser: ARKitScenes. For 50 videos, triangulate points with the ARKit poses and compare with laser depth. Need scale sd ≤ .05 and |mean| ≤ .02. **Kill if sd > .08.** The iPad there has a LiDAR, so this may flatter ARKit. If the poses are not on disk, fetch only the pose files.
3. *Is there something to learn?* Ensemble mean |e| ≥ .12, and spread around the family mean ≥ .10. **Kill if |e| < .08.** A pure offset is not enough.

**Cost.** 0.3 GPU hour; the rest is download and CPU.

## K9. The same for robot video (X1.13)

**Source.** DROID: 564 scenes, 13 institutions, calibrated stereo cameras, about 8.7 TB raw, so read selectively. [2403.12945](https://arxiv.org/abs/2403.12945) [S], [project page](https://droid-dataset.github.io) [O].

- 60 scenes over all institutions, first frame of each, before the arm moves in.
- Metres twice, independently: stereo baseline, and the gripper position known from the arm's joints. Improved calibration files exist for about 36,000 episodes ([KarlP/droid](https://huggingface.co/KarlP/droid) [O]).
- **PASS:** the two agree with sd ≤ .05, and ensemble |e| ≥ .12 with spread ≥ .10. **KILL:** sd > .10.
- **Risk:** one stereo camera type and one arm. Mask or crop the robot, or the network will use the arm as its ruler.

---

# 5. The ideas in full

**Standard prototype mark (P).** One seed, the C1 winner's recipe with only the named change. Compare on the exposed dev half with the *better* of MoGe-2 and the C1 native model, after C1 has been scored.
- Pass: ≥5% lower macro |e|, interval above 0, and no more than 3% worse on the stop sites.
- Kill: under 3%.
- Between: one more seed, then ≥5% on average or kill.

**Standard full-run mark (F).** Three seeds, one look at the judge half. Added to the frozen ensemble at equal weight: ≥5% lower |e| than the ensemble, interval above 0, and better than adding MoGe-2 and than adding C1, both with paired intervals above 0. This is C2's candidate rule. Passing it is still **screening**. A claim needs fresh data and an independent check.

**Fresh data for any claim.** At least 3 families unseen by all models, unknown cameras, at least 150 sites and better 300. Our power estimate says 70 to 500 sites for a 5% gain. The reserved sets are too small.

### X1.1 Border-matched swaps
- **Idea.** Paste a focal-corrected tile from one measured photo into another where depth and colour agree along the border and the inside differs. Train on the known new depth.
- **True size.** No new metres. Breaks the link between dataset look and scale.
- **Prototype, 9 GPU hours.** Three runs: half border-matched swaps, half plain CutMix, and native if C1's is not usable. Targets recomputed on each composite with frozen MoGe-2. Pass P *and* beat the CutMix arm by ≥3%.
- **Second prototype, only if Q1 passes, 4 hours.** The owner's dense gap: small LoRA on encoder and point head, loss on the full depth map. Mark: aligned error ≥5% lower, boundaries no worse. This improves shape, not size.
- **Full, 18 hours.** Mark F.
- **Data missing.** None to start. Later, more dense real depth outdoors.

### X1.2 Learned swapper
- **Idea.** A small network picks host, donor and place to maximise the depth network's error. Every choice must pass the geometry, border and seam rules.
- **True size.** Nothing beyond X1.1.
- **Prototype.** It *chooses among valid candidates* with a score; it does not paint pixels. That stops it from winning with artefacts. 6 hours. Must beat random swaps by ≥3%.

### X1.3 Own output as matcher
- **Idea.** Choose swaps by the models' predicted distributions instead of measured depth. If that is safe, unlabelled photos can be hosts.
- **True size.** None. Risk of repeating mistakes.
- **Prototype.** X1.1 with arm 7 swaps. Kill if worse than measured matching by >2%.

### X1.4 Vote head trained with wrong-size swaps (architecture)
- **Idea.** Replace the single scale number read from one token by about 40 region votes for ln scale, each with an uncertainty and a chance of being wrong, joined by a robust mixture. Wrong-size swaps give each vote an exact target without new labels: enlarge one object by k, and its vote must move by −ln k while the others stay.
- **Closest.** ScaleDepth [2407.08187](https://arxiv.org/abs/2407.08187) [S]; UniScale [2602.23224](https://arxiv.org/abs/2602.23224) [S]. MoGe-2 reports that a convolutional scale head did worse than one global token, [2507.02546](https://arxiv.org/abs/2507.02546) [S], which is a warning.
- **True size.** Makes the model use the sizes of objects it can see. K2 shows how much is left unused.
- **Unlike S7 (failed).** S7's local estimates shared one photo-level bias. Here the −ln k rule forces each vote to come from its own region, and the last 4 encoder layers let a region see only itself and its neighbours, plus one global vote.
- **Prototype, 8 hours.** Two runs: with and without the swap loss. Pass P, *and* the swap loss must add ≥3%.
- **Full, 24 hours.** Mark F.
- **Data missing.** More measured everyday objects with masks, people above all.

### X1.5 Token swap and swap back
- **Idea.** Exchange tokens between two photos before the encoder and put them back before the decoder. Each photo keeps its own true depth, so no pasted scene has to be plausible.
- **Closest.** TokenMix for segmentation, [2503.02459](https://arxiv.org/abs/2503.02459) [O, abstract].
- **True size.** Only as a guard against the photo's overall look.
- **Kill test, 0.5 hours, after K1.** On frozen MoGe-2, does foreign context shift depth in the host's own tokens by ≥ .05, and does that shift point toward the donor photo's typical depth (correlation ≥ .3)? If not, nothing to train away.
- **Prototype 3 h, full 9 h.** Marks P and F.

### X1.6 Catalogue swaps
- **Idea.** Render products with listed real dimensions onto measured floors and tables at the right size. The pasted thing now brings its own metre.
- **Closest.** 3D Copy-Paste, [2312.05277](https://arxiv.org/abs/2312.05277) [S], for detection. MAGE [N] takes object sizes from the web. FoundationGeo [N] renders scenes.
- **True size.** Yes: thousands of product sizes from outside depth sensors.
- **Source.** Amazon Berkeley Objects, 7,953 3D models, CC BY-NC 4.0, [2110.06199](https://arxiv.org/abs/2110.06199) [S].
- **Kill test.** K2. If models do not read pasted sizes, stop. Also check 50 models: listed and model size must agree within 5% for ≥80%.
- **Prototype, 6 h.** Listed sizes against the same pictures with sizes shuffled between products. Pass P *and* beat the shuffled arm by ≥3%.
- **Full, 18 h.** Mark F. Watch near-range sets.

### X1.7 Internal standard
- **Idea.** At test time, paste a tile of known true depth into the photo and read the model's error on it. Subtract part of that error from the rest.
- **True size.** It can only reveal error caused by the *photo's context*, not error in judging the host's content. Low ceiling.
- **Closest.** Nothing found in one search. Nearest: known-size references, [2007.09529](https://arxiv.org/abs/2007.09529) [S].
- **Prototype, 0.5 h.** 8 tiles per dev-half photo, using the ensemble's focal. Kill under a 5% gain or if a constant shift does as well. **Full, 1 h:** judge half, once.

### X1.8 Size titration: killed on paper
Paste an object at the size that would fit scale S, and look for the S at which the model does not move. A model that reads `ln Ŝ(S) = (1−β) ln Ŝ₀ + β ln S` stops moving exactly at its old answer Ŝ₀. The object is our invention and says nothing about the real scene.

### X1.9 Another trunk (architecture)
- **Idea.** Build the scale branch on an encoder that learned from captions or video instead of DINO. Average it with the ensemble.
- **Closest.** DepthCues [2411.17385](https://arxiv.org/abs/2411.17385) [S]; 3D probing of image models [2404.08636](https://arxiv.org/abs/2404.08636) [S] and video models [2512.19949](https://arxiv.org/abs/2512.19949) [O, scale removed]. None measures the correlation of *metric-scale* errors between trunk families.
- **True size.** Caption models know what things are; video models have seen motion and falling objects. Either may judge size differently.
- **Unlike S9 and S5/S6 (failed).** Those reused DINO-type features.
- **Prototype, 7 h.** C1 recipe on the winning trunk against the same recipe on plain DINOv2. Pass: on the dev half, its spread and its correlation with the ensemble must give a gain of ≥5% by the fusion formula in `literature/adversarial_reviews.json` (for example spread 1.5 × with correlation .3, or 1.1 × with .6). Kill under 3%. Mark P is not used, because this model need not be better alone.
- **Full, 20 h.** Mark F.
- **Data missing.** More places. A trunk with no metric training needs them more than MoGe-2 does.

### X1.10 Memory of measured sizes (architecture)
- **Idea.** Keep a table of measured regions: look and metres across. The network looks up the nearest ones by cross-attention and votes for scale.
- **Closest.** RAD [2602.09532](https://arxiv.org/abs/2602.09532) [O]: retrieves whole RGB-D photos, tested only inside its own datasets. ContextDepth [N].
- **True size.** Yes in one respect: new measured places can be added without retraining.
- **Prototype, 2 h.** Small cross-attention head on frozen features. Key control: add memory from families never used in training. Error on those must fall ≥5% without retraining.
- **Full, 6 h.** Mark F.
- **Data missing.** Breadth. Any measured set from the dataset search can go straight in.

### X1.11 Throw-away dataset offsets
- **Idea.** Give each dataset and camera its own learnable constant in the loss and drop it at test time. The network then has no reason to learn "dataset X is large"; it must explain differences *within* a dataset.
- **Closest.** Fixed effects in statistics. DARE, [2202.06856](https://arxiv.org/abs/2202.06856) [O], centres features per domain for classifiers.
- **True size.** No new metres. It aims straight at our known failure.
- **Prototype, 3 h.** One scalar per family-camera group, learning rate 1e-2, mean of all scalars held at 0. Pass P. This is also the first thing to try if C1 fails with a "family averages only" audit.
- **Full, 9 h.** Mark F.

### X1.12 Inertial metres
- **Idea.** Use phone-AR videos as scale labels, because their metres come from an accelerometer and camera motion, not from how objects look. Train the scale branch on frames with sparse AR points.
- **Closest.** SelfTune, [2203.05332](https://arxiv.org/abs/2203.05332) [S]: metric SLAM poses tune one model per scene. No use of Objectron for metric scale found.
- **True size.** Yes: new places, new countries, near range, where our errors are largest.
- **New against driver-8.** A concrete source with thousands of videos and an audit of its metres.
- **Prototype, 3 h.** C1 recipe plus Objectron as an eighth family, about 3,000 videos, 3 frames each. Pass P. Also report near-range sets alone.
- **Full, 18 h.** Mark F. Objectron is **training only**, never a test set.
- **Data missing.** The same kind of video for whole rooms and streets.

### X1.13 Robot-arm metres
- **Idea.** Robot videos give metres twice, from stereo and from joint angles, on hundreds of tables. Train near-range scale with the arm hidden.
- **Closest.** LingBot-Depth, [2601.17895](https://arxiv.org/abs/2601.17895) [S], uses robot RGB-D for depth completion.
- **Prototype 3 h, full 18 h.** Marks P and F.

### X1.14 Detail branch (architecture)
- **Idea.** Add a second small encoder that sees unshrunk crops with no position and votes for metres across each crop. Join the votes with the global scale.
- **Closest.** Scale from surface texture in bridge inspection ([Waterloo group](https://uwspace.uwaterloo.ca/handle/10012/16828) [S], average error under 15% on the same kind of surface). Torralba and Oliva 2002 [S]: scene depth from image statistics. A 2026 benchmark argues that extra pixels add no scale, [2610.27199](https://arxiv.org/abs/2610.27199) [S].
- **True size.** Yes if material grain is informative; networks shrink it away.
- **Prototype, 4 h.** Full-size originals, not our 1,024 px copies. Marks P and F. Full, 12 h.
- **Data missing.** Originals at 3,000 px or more with measured depth.

### X1.15 Lens blur
- **Idea.** Blur grows with the lens opening in millimetres, so blur against relative depth gives metres if the opening is roughly known. Use a prior on the opening and abstain when there is no blur.
- **Closest.** Two captures with metadata [2505.17358](https://arxiv.org/abs/2505.17358) [S]; learned bokeh [2512.12425](https://arxiv.org/abs/2512.12425) [S]; single shallow-focus photo [N, 2612.12140].
- **Prototype, 1 h.** Aperture unknown, prior fitted on half the scenes. Kill if sd > .30 or correlation with the ensemble > .3. **Full, 3 h**, mark F on covered photos.
- **Limit.** Useless for most phone photos.

### X1.16 Floor-plan metres
- **Idea.** Home floor plans carry room dimensions measured by people. Panoramas from the same homes give scale labels in 1,524 homes.
- **Closest.** Zillow Indoor Dataset (CVPR 2021) [S].
- **Kill test, on paper.** Kill if the plans are not in metres or scale rests on an assumed camera height. I could not confirm either.
- **Needs the owner** (section 7). Prototype 3 h, full 18 h, marks P and F.

---

# 6. What to run now

**Nothing here may delay C1/C2.** C1 holds five GPUs on ilab1, and our account may use one node at a time, so up to 3 GPUs are free there now. The training frames are on that node.

| Slot | First | Then |
|---|---|---|
| GPU 1 | K1: matching, MoGe-2 arms | K1 analysis, X1.7 readout |
| GPU 2 | K1: the other four models | K2: detection, then doses |
| GPU 3 | K3: features and heads | K5 features, K6 |
| CPU | K7, K9 download and label check, K8 once the owner says yes | K4, K5 regressions, prepare swap pictures for the X1.1 prototype |

If only one GPU is free: K1, then K3 with K4 and K5, then K2, then K6.
When C1 finishes and more GPUs open: prototypes of survivors, one GPU each.

**Waits for C1's result**
- Every prototype, because each is compared with C1's native model.
- **If C1 passes:** the C1 winner is the native arm.
- **If C1 fails:** MoGe-2 is the bar. Do X1.11 first if the audit says "family averages only". Do X1.4 or X1.10 first if it says "right within training families, wrong elsewhere".
- C2 keeps its place ahead of all prototypes.

**Guard against luck.** Nine kill tests on shared exposed data will give some false passes. A pass only buys the next stage.

---

# 7. For the owner

1. **Objectron:** Computational Use of Data Agreement 1.0. I found no form or click. It allows model training, only "computational use", and passing the data on only under the same terms ([licence](https://github.com/google-research-datasets/Objectron) [O]). **Please confirm we may use it.** K8 waits for this.
2. **Amazon Berkeley Objects:** CC BY-NC 4.0, no account. Non-commercial, like MoGe-2's weights. Please confirm.
3. **DROID:** the paper says CC BY 4.0 [S]. The project page shows no licence, and the improved calibration files state none. The original camera files may need the camera maker's software and its licence; use the MP4 copies instead.
4. **Zillow Indoor Dataset:** needs registration, acceptance of terms, and manual approval of up to two weeks. Personal-use requests are reportedly refused [S]. Only worth it if the owner can apply through a university.
5. **Own test photos.** The best fresh test set would be ours: 150 or more places, several phones, a few laser-measured distances in each. It needs the owner's time and a cheap laser measure. Nothing else matches "one consumer photo, unknown camera" as well.

No terms were accepted and no account was made.

---

# 8. Requests for the dataset search

**Training** (never used for tests)
- Phone or action-camera video with motion sensors, whole rooms and streets. For X1.12.
- Real tabletops with many cameras, not one rig. For X1.6 and X1.13.
- Dense measured depth outdoors. For X1.1.
- Originals ≥3,000 px with measured depth. For X1.14.
- People and everyday objects with measured depth. For X1.4.
- Anything with many places and few frames. For X1.10 and X1.9.

**Fresh test data** (never trained on by us, MoGe-2 or the four members)
- At least 3 families, 150 to 300 sites together, 50 or more cameras if possible.
- One near-range family measured by tape, laser or scanner: X1.4, X1.6, X1.12, X1.13 need it.
- One outdoor non-driving family.
- One phone-photo family.
- WildRGB-D is not fresh: UniDepthV2 and UniK3D trained on it [O].

---

# 9. What I could not check
- Dataset searches were single queries. "Not found" is weak evidence.
- How accurate phone-AR metres are. K8 measures it.
- Whether MetricAnything trained on Objectron or DROID; its list is not fully visible.
- The speed of the four other models on our cards.

# 10. Ideas held for batch 2
Send K1 to K9 results as they come, plus C1's audit. I plan to work on: reading scale from physical quantities the geometry implies (camera height, storey height); training each region to work alone by hiding the rest; correcting the metres of rendered worlds; and whatever K2 and K3 open.
