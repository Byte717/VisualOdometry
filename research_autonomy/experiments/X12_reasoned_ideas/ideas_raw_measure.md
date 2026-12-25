# Raw ideas, angle: the measuring (X12, Stage C)

2026-12-23. For the reviewer. **Three measuring findings, no idea that makes depth more accurate.** Idea 1 is the best. I do not believe any of the three carries a paper alone; together they could be one section or a short measuring paper.

**How to read the numbers**
- *Measured here* = my small sums on stored records of exposed photos. I looked before fixing marks, so they **describe, they do not test**. Nobody has recounted them.
- Records: the public per-photo results of 2611.20518 (8 large models, 7 sets, 4,325 photos), our Gate 1 records, and the depth maps stored by the Mac campaign (D001). No model run, no download. Locked ETH3D scenes were skipped by name and hash; the D001 maps of ETH3D were not opened.
- Size error = |ln(predicted / true)|, raw metres. U = the model guesses the lens, K = true lens given. Intervals are 95%, places redrawn; with 3 to 10 places they are too narrow.
- Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/x12_measure/` (will vanish; copy them if you want a recount).

---

## 1. A yardstick that never sees the photo

**Claim.** On HAMMER and RELLIS-3D no tested public model is shown to read size better than one fixed distance, so a gain on such a set must not count as reading size from a photo.

**The yardstick.** For each photo, guess the typical true distance of the *other* places of the set. It uses truth, so it is a ruler for the set. It is never an input and never a competitor.

**Why.** If all photos of a set are about equally far away, one number is nearly right. In RELLIS-3D true distances vary by only .13 (ln), so one fixed distance of about 9 m has a size error of .095. MoGe-2 has .234.

| Set | Truth | Photos / places | Fixed distance | Models, U | Models, K |
|---|---|---:|---:|---|---|
| **RELLIS-3D** | exact | 200 / 20 | **.095** | .106 to .244; 3 of 5 worse beyond chance, 0 better | .173 to .484; 5 of 5 worse beyond chance |
| **HAMMER** | recovered | 775 / 7 | **.188** | .156 to .262; all 8 open | .167 to .264; all 8 open |
| **KITTI** | exact | 40 / 28 | .128 | MoGe-2 .186, MoGe-3 .205, Depth Pro .246 worse beyond chance; 4 of 8 better | .035 to .070, all better |
| ZEDD | exact | 46 / 46 | .411 | .271 to .391; MoGe-2 and FoundationGeo open | .173 to .256, all better |
| NYUv2 | exact | 40 / 40 | .217 | .053 to .099, all better | .038 to .081, all better |
| FIORD | exact | 92 / 4 | .754 | .083 to .162, all better | .063 to .125, all better |

- **HAMMER cannot tell any of these models from a blind guess.** After each model's own HAMMER offset is removed, it follows at most 5% of the squared size variation there. On NYUv2, by the same method, it is 83 to 95%.
- **Why it matters.** HAMMER gives 38% and KITTI 34% of MAGE's average gain over MoGe-2 (`LITERATURE.md`, computed from its Table 1). On neither set does MoGe-2 without the lens beat the fixed distance. So that gain cannot be told from repairing one offset per set. It may still be real reading; MAGE has no per-photo results.
- **For the lead.** Our four-model average, which passed Gate 1, is also worse than the fixed distance on RELLIS-3D: .136 against .095, difference +.041 [.010, .073]. The Gate 1 result against MetricAnything stands, but on this set it is about offset.

**Nearest published.**
- [2202.03365](https://arxiv.org/abs/2202.03365) (abstract read) asks for a blind-guess control in transfer learning. **The control itself is old.**
- [2605.04566](https://arxiv.org/abs/2605.04566) uses a blind guess for depth, but after fitting scale and offset per photo, so it says nothing about metres.
- [2605.15876](https://arxiv.org/abs/2605.15876), Table 1, has "always 2.0 m" for language models: a 2 m guess for all sets, not a ruler per set.
- *Different here:* raw size, one ruler per set, and leading depth models that do not beat it. Three searches found no paper that shows this.

**Nearest thrown out here.** Claim 2 / K42 (MoGe-2 plus one constant, not registered). There a constant is *added to a model's answer* to explain its gain. Here the answer is *replaced*, to ask whether the set can measure reading at all.

**Kill test.** A second agent, own code, same records, plus exact HAMMER truth from the depth files on the cluster (CPU). Repeat with mean for median and photos for places. **Killed if two or more single models beat the fixed distance beyond chance on HAMMER or on RELLIS-3D** (now 0 of 8 and 0 of 5). Cost: 0 GPU hours; the sums take under 30 seconds. Reading the HAMMER files is the only real work; I did not estimate it.

**Odds (my guess).** Survives the recount 75%. A paper of its own 8%. A table in the measuring paper 50%.
**Best case.** Every table gets two more entries: the set's spread of true distance and the fixed-distance error. Sets like HAMMER leave the average or are reported apart.

**Weak points.** "A narrow set is easy for a constant" may look trivial. HAMMER has 7 places, so "not shown" is all it allows. HAMMER's truth is recovered from stored error sums: models that are too far and too near give the same distance within .007 (spread .056), but exact truth is still needed.

---

## 2. AbsRel leans towards "too near", and that alone changes who wins

**Claim.** AbsRel charges less for too near than for too far, and this lean alone reverses the order of 8 of 56 model pairs on the seven-set average.

**Why.** Wrong by a factor of 2 costs .5 if too near and 1.0 if too far. If a model's errors spread by .20 (ln), the factor that gives the best AbsRel is e^(-.04): 4% too near on purpose.

**Measured here** (AbsRel rebuilt from each photo's stored log mean and spread; within 7% of the true value for 7 of 8 models, 9 to 10% low for Depth Pro 2).

| MoGe-2 against Depth Pro 2, U | MoGe-2's error is |
|---|---:|
| AbsRel as published | 20.5% lower [7.1, 35.0] |
| AbsRel, rebuilt | 10.1% lower [2.2, 18.2] |
| Log error, both directions equal | 1.9% higher [-4.5, 8.4], a tie |
| Same formula, divided by the prediction instead of the truth | **11.9% higher [4.3, 20.2]** |

- Order flips from the lean alone: 5 of 28 pairs (U), 3 of 28 (K).
- With the true lens, moving MoGe-2 **5% nearer** lowers its rebuilt AbsRel by 2.6% and *raises* its size error by 7.3%.

**Nearest published.** [Tofallis, 2105.05249](https://arxiv.org/abs/2105.05249): in forecasting, the same formula picks methods that guess too low. **The law is old.** The Depth Pro 2 paper ([2611.26603](https://arxiv.org/abs/2611.26603)) notes that AbsRel has no upper limit for too far. [2510.19814](https://arxiv.org/abs/2510.19814) compares many depth scores and does not treat this lean. Two searches found no depth paper that measures its effect on rankings.

**Nearest thrown out here.** Claim 2 again; that was about a model's offset, this is about the score, and no model is changed. `LITERATURE.md` (E01, points 2 and 3) already saw one case: the true lens "harms" MoGe-2 on HAMMER only by AbsRel. This gives the cause and the size.

**Kill test.** Recount by a second agent, seconds of CPU: **killed below 3 flips of 56.** Then exact pixels for MoGe-2 and Depth Pro 2 on exposed photos: **killed if that pair no longer changes sides.** The second step may need a model run, so the owner's yes.

**Odds (my guess).** Survives 70%. A paper of its own 4%. A paragraph and figure 30%.
**Best case.** Papers print log error, or both divisions, beside AbsRel.

---

## 3. The seven-set average stands on 23 places

**Claim.** ETH3D, DIODE and HAMMER, 23 of 358 places, carry 86 to 95% of the chance error of the seven-set average, so two good models less than about 10% apart are usually not separated by it.

**Why, with a number.** Each set weighs one seventh, whatever its size. HAMMER's 775 photos show 7 places.

**Measured here.**
- Intervals over places are 3.0 to 4.0 times wider than over photos.
- Between the five best models the half width is typically 8 to 11% (range 4 to 16%), for AbsRel and size error.
- Share of pixels within 1.25, K: photos "decide" 21 of 28 pairs, places 13.
- Which sets are averaged matters too. Over all 99 ways to take 3 to 7 of the sets, AbsRel with the true lens has five different winners.

**Nearest published.** [2611.20518](https://arxiv.org/abs/2611.20518) already says that intervals over images are too narrow, and that the failure rates of its top models overlap when scenes are redrawn. **So half of this is known.** New: the share of 23 places and a smallest gain that counts.

**Nearest here.** E59, our adopted rule to redraw scenes. This is not a new rule; it says what the rule does to published rankings.

**Kill test.** Recount with the true scene lists for NYUv2 and DDAD (I used blocks of neighbouring photos), seconds of CPU. **Killed if the typical half width is under 5%, or the three sets carry under 60%.**

**Odds (my guess).** Survives 85%. A paper of its own 2%. Useful as a rule in our paper 60%.
**Best case.** "Under 10% on the seven-set average is no result unless the paired interval over places leaves out 0." MAGE's 8.5% over FoundationGeo is below that; it uses six sets and has no per-photo results, so this is a warning, not a verdict.

---

## Thrown out by me
- **Holes in the truth hide larger errors.** Two models that differ by D must be off by at least D/2 on average, so holes can be judged without truth. On stored maps (MoGe-2 ViT-L against ViT-B, 160 photos) they differ 1.6 to 2.5 times more in holes. Most of that is sky and distance. At equal distance the ratio is 1.15, 1.42, 2.09, 1.35 (DIODE in, out, KITTI, NYUv2); without object edges 1.11, 1.43, 1.37, 1.19. My mark, fixed before the matched run, was "under 1.25 in two of four sets kills". It passes with edges and fails without; I had not said which counts, so I take the weaker reading. The bound (.022 to .041) is also *below* the error measured on scored pixels (.051 to .123), so it proves no hidden error.
- **Photos with more holes are harder.** True on 4 of 7 sets for shape (rank correlation .34 to .46), but mixed with sky and outdoor scenes. Not a finding.

**A mistake of mine, corrected.** My first KITTI yardstick (.159) came from recovered distances that scatter by .25 around the truth on KITTI. The table uses exact truth on 40 photos instead. ETH3D, DDAD and iBims-1 were only done with recovered distances and are left out of the table.
