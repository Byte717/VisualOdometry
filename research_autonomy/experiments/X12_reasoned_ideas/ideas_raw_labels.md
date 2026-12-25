# Raw ideas, angle: training labels (X12, Stage C). 2026-12-23

**Short answer.** I found no label repair that is likely to beat MoGe-2. I found one training set whose metres may be wrong (idea 1, a lead, not proven) and one experiment that would tell whether label repairs can matter at all (idea 2). Three other label suspects were checked on stored records: one is partly cleared, two found no support.

**How to read.** "Measured here" = computed today from stored records, all on exposed or training photos, by one agent, not yet recomputed by a second one. "Reported" = in a paper. "Guess" = mine. e = ln(predicted / label) of a photo, raw metres, no camera given; +.10 means the model says about 10% farther than the label. No GPU, no model run, no download of data. Reserved ETH3D scenes were skipped.

---

## Idea 1. Check the metres of the stereo-video labels with the people in them

**Claim.** The stereo-video part of MetricScenes (Stereo4D clips) carries a wrong metre that differs from clip to clip, and the people standing in the clips can show it and repair it.

**How that label is made (reported, [2606.02379](https://arxiv.org/abs/2606.02379) v2).** Metre = true lens spacing / mean length of the reconstructed step between left and right camera, over 17 pairs. The paper gives no measured accuracy for this. Frames were kept only if the scale was within 0.5 to 2 times MoGe-2's own.

**What points to a fault**

| Fact | Number | Kind |
|---|---|---|
| MoGe-2 against this label, 86 unseen sites | +.102 [.048, .155]: too far | measured here |
| MoGe-2 on the other real training sets | too near: ARKitScenes -.05, Argoverse 2 -.07, MetricScenes photos -.28 | measured here |
| Height of standing people in label metres, 201 people, 119 sites | median 1.52 m [1.47, 1.60] | measured here, from K2's stored rows |
| Standard benchmarks, true lens given, AbsRel %: MoGe-2 13.6, tuned on all parts 13.5, without the stereo part 13.2, on the stereo part alone 15.0 | one run each, no intervals | reported, Tables 1 and 2 |

Small sum: an adult in shoes is about 1.66 m (guess). ln(1.66 / 1.52) = .09. MoGe-2 stands .10 above the same labels. The two numbers agree.

**What speaks against it**
- The tall end is not shifted: the 75% point is 1.72 m and the 90% point 1.90 m. So "all labels 9% too small" is **not** shown. Children or hidden feet would also pull the median down; the code of B3 notes that such outlines miss things hiding only the bottom of an object.
- No run with the true lens on these clips was found here. A wrong lens guess can also make MoGe-2 look too far.
- The error differs a lot between sites (.28 to .45 below 6 m, against .03 to .08 on ARKitScenes, Hypersim and NYUv2). But sets with measured labels can be as uneven (HAMMER .21, ZEDD up to .31), so this proves nothing by itself.
- C1 learned this family's metre (its error on unseen clips is -.001 [-.044, .039]; it moved them by -.12). Yet none of the ten benchmark sets moved down by more than .034 on average. So the fault, if real, hardly reaches the benchmarks, and the repair can bring little there.

**Kill test (stored rows on the cluster, CPU, under 1 hour with checking).** Join K2's people heights with MoGe-2's stored error on the same training photos (136 photos, 119 sites). Fit e on ln(height), one point per site. If the label is wrong, short people and too-far predictions come together: slope = -(label error)^2 / (spread of ln height)^2. With the measured spread of .18, a label error of .15 gives -.69, .10 gives -.31, none gives 0.
- **KILL:** slope above -.15. **PASS:** slope at or below -.30 with its 95% interval below 0. **Not read** under 90 sites.
- Expected standard error .14. With no label error the test passes about 1 time in 70 and kills about 6 times in 7. A label error of .10 passes only about half the time.
- Known trap: a model that takes a child for an adult gives a negative slope too. K2 found that models hardly use the size of a person (.02 to .04), so this should add little.
- Not possible on this Mac: the errors of these photos are not stored here.
- A control is still missing: the same people rule on a laser set (Argoverse 2), about .3 GPU hours (guess). I tried 12 people from stored benchmark photos and threw the result out, because their heights came from another depth map.

**After a pass.** Multiply each clip's label by (1.66 / measured height), shrunk by about half; two C1 runs of 700 steps, 3.1 GPU hours, against the stored control S0. Needs the owner's yes.

**Nearest published.** MAGE ([2612.17342](https://arxiv.org/abs/2612.17342)) uses rulers to *make* labels. H-MoGe ([2612.03132](https://arxiv.org/abs/2612.03132)) uses people at test time and in the loss. Not found in one search: people used to audit the metre of an existing training set.

**Nearest idea thrown out or waiting here.** X2.6 / K15 (audit of *rendered* worlds) was never run, and it uses MetricScenes as a trusted reference. This idea says that part of that reference may be wrong. X3.20 (weight sets by label noise) was dropped because it pushes down the most varied family; a repair keeps it. E54 (people as rulers) died because benchmarks have almost no people; here people are needed only in the training clips.

**Odds (guess).** A label error of .10 or more is real: 1 in 3. Beats MoGe-2 on the goal: 1%. Worth a short data note: 5 to 8%.
**At best.** About 2% less error (the paper's 13.5 to 13.2), and a warning for everyone who trains on this open set.
**Useful now, whatever the result:** do not use the stereo-video part as the reference in K15 until this is settled.

---

## Idea 2. Tagged metres: find out whose labels set the size of a photo

**Claim.** If the metres of one group of training sets are changed by a known factor, the shift that comes out on foreign photos measures how much *any* repair of those metres can ever bring.

**Why.** Like dye poured into one river arm to see where it comes out. Photos and shapes stay the same; only the metre moves. Four of C1's seven families are rendered, and I found no record here that shows whether a designer's metre decides the size of a real room.

**Stored records already show that shifts travel (measured here, mean of three C1 runs)**

| Set | Shift it needed | Shift C1 applied |
|---|---:|---:|
| NYUv2 | +.009 | **+.054** |
| iBims-1 | +.086 | +.058 |
| DDAD | +.052 | +.071 |
| KITTI | +.204 | +.082 |
| RELLIS-3D | +.205 | +.002 |

NYUv2 was pushed six times farther than it needed. The training labels as a whole did that; the records cannot say which family.

**Kill test, 3.1 GPU hours (needs the owner's yes).** Two C1 runs of 700 steps, 1.6 hours each: all four rendered families with metres x 1.105, then x .905. Transfer T = (difference of the mean shift on the ten sets) / .20.
- Precision, measured here: the ten-set average moves by .013 (sd, only three seeds) between runs, so T has a standard error of about .09.
- **KILL: T below .20.** Then a 10% metre error in rendered worlds moves real photos by about 2%, at most about 4% with the test's own error. X2.6, K15 and similar repairs close too.
- **T of .50 or more:** rendered metres set real sizes, and K15 becomes urgent.
- No free version: K5 showed that a linear read-out of frozen features carries nothing to new families, so the same idea without training is dead.

**Nearest published.** Datamodels ([2202.00622](https://arxiv.org/abs/2202.00622)) trains on many *subsets* of the examples. Radioactive data ([2002.00937](https://arxiv.org/abs/2002.00937)) marks *images* to prove that a set was used. Papers on metric depth leave whole sets out, which changes photos and labels together. Not found in two searches: a known change of the metre alone.

**Nearest idea thrown out here.** X1.11 / K5 (a throw-away offset per set) tries to remove each set's level; it never measures where a level goes. The ruling "no leave-one-family-out training" (`context/driver/R4_rulings.md`) says seven benchmark points are too few; here nothing is left out, and the answer is one paired difference with a known dose.

**Odds (guess).** T of .50 or more: 35%. Leads to a better model: 2%. Core of a paper: 5%; a useful figure in one: 15%.
**At best.** A finding ("where a depth model's metres come from") and a stop sign for a whole branch. No accuracy by itself.

---

## Label suspects checked today

| Suspect | What I measured on stored records | Verdict |
|---|---|---|
| **Sparse laser makes MoGe's size target noisy.** Its public training code fits the target on a small sample (64 x 64 by default) | The stored scale `s_moge64` (by its name, that kind of sample) differs from the all-pixel median scale by 1.1% on DDAD, .2% on KITTI and .1% on DIODE and ETH3D in the median photo, and by under 4% in nine of ten DDAD photos. MoGe-2's error on these sets is 10 to 20%. About 1 DIODE photo in 100 is far off | cleared for the scale. The code also fits a shift, which I could not test |
| **Range-limited sensors delete far pixels, so large rooms come out too near** | True lens given, true median beyond 5 m: DIODE indoor -.10 (14 photos, few scans), ETH3D, indoor and outdoor mixed, +.02 (9 photos). No common pattern. E33 found none either | no support; samples small |
| **The length of a noisy camera step comes out too long, so far stereo clips get metres that are too small** | It would grow with distance. The gap shrinks instead: +.19 below 1.5 m, +.07 at 6 to 12 m. The authors' 10 mm limit also caps it near 2.5% (computed) | no support |

Also dropped as repeats: a noise-weighted loss (E16), giving back hard photos (X3.4), sound as a ruler (X2.14), camera height (X3.16), focus distance (E57).

## Limits
- One agent, one pass. The numbers that decide something need a second agent with its own code.
- People heights come from a detector, and a tilted camera changes them by some percent.
- Errors sorted by distance use an approximate distance (MoGe-2's scale plus an average offset).
- The paper's tables were read through a page reader, twice with the same numbers, not in the PDF.
- The Python environment named in `AGENTS.md` does not exist on this Mac; I used the system Python without extra packages. One file search ran past the 30-second limit before it ended by itself.
