# Raw ideas, angle "knowing when it is wrong" (X12, Stage C), 2026-12-23

**Answer: I found nothing here that improves the depth.** Disagreement between frozen models does not tell which photo has the wrong size, and it never tells in which direction. One side finding is left: disagreement ranks whole data sets by how wrong the size is. It is worth one free test and at most a paragraph in the paper.

How to read: "measured here" = stored, exposed records, CPU only, my own code. I looked without rules fixed in advance and nobody has recounted it. "Reported" = in a paper. "Guess" = mine.

Words: *spread* = standard deviation of ln(predicted size) over the four ensemble members, no camera. *Error* = |ln size error| of their average. Photos are averaged per place, then per set.

---

## Idea 1. Disagreement ranks data sets, not photos (a finding, not a method)

**Claim.** The spread of four frozen depth models ranks whole data sets by their size error, but says almost nothing about which photo or place inside a set is wrong.

**Measured here**

| Level | Link between spread and error (rank correlation; first row: ordinary correlation) |
|---|---|
| Photos inside one place | .08 (mean of 6 sets) |
| Photos inside one set | .10 (mean of 7 sets; from -.28 on DDAD to .38 on HAMMER) |
| Places inside one set | .07 (mean of 9 sets; from -.51 on RELLIS-3D to .89 on HAMMER) |
| Whole sets, the ten I looked at first | .96 |
| Whole sets, with ARKit video and Argoverse 2 added | **.90** [.57, 1.0], 12 sets |

| Set | Spread | Error | | Set | Spread | Error |
|---|---:|---:|---|---|---:|---:|
| Argoverse 2 | .049 | .025 | | FIORD | .109 | .105 |
| NYUv2 | .054 | .061 | | RELLIS-3D | .116 | .136 |
| ARKit video | .060 | .109 | | ETH3D | .135 | .110 |
| KITTI | .067 | .045 | | HAMMER | .144 | .159 |
| iBims-1 | .072 | .081 | | DIODE | .172 | .148 |
| DDAD | .100 | .088 | | ZEDD | .220 | .251 |

- **The exact form already failed once.** In the first ten sets, "error = .97 x spread" missed by a factor of 1.19 on average (each set left out in turn). On the two sets added afterwards it missed by **1.87 and 1.9**, in opposite directions. Over all 12 the average miss is 1.29, against 1.64 for one constant. The worst miss is 2.0, against 4.3.
- **Filtering photos by agreement hardly helps.** Keeping the half of the photos on which the models agree best lowers the error only from .101 to .090 (seven sets). On DDAD it raises it by 20%.

**Why it should work.** If the errors of two models correlate by r, the spread shows only the part they do not share. For four models, error / spread = .97 at r = .5. R1 measured r = .48, and the ratio found is .97. So as long as r stays similar, a harder set shows a larger spread. For one photo this fails: in my simulation a link of .10 means that difficulty differs by only about 20% between photos of a set. Between sets it differs by about 60% (both as standard deviations in ln).

**Nearest published work**
- [Agreement-on-the-Line, 2206.13089](https://arxiv.org/abs/2206.13089) and [2106.13799](https://arxiv.org/abs/2106.13799) (abstracts read): agreement estimates accuracy without labels, for classifiers.
- [A NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/175019) (abstract read): for ready-made forecasting models this fails; agreement follows the input, not the error. **This is the strongest warning against the idea.** Twelve sets cannot rule it out here.
- [What the Averages Hide, 2611.20518](https://arxiv.org/abs/2611.20518) (first part of the full text read): shared failures of depth models, found *with* true depth. I saw no label-free test in that part.
- Different here: metric depth, and the contrast between set and photo. Not found in seven searches, which is no proof. All pages were read through a summarising page reader, not word for word.

**Nearest idea thrown out here.** X5 noted that disagreement does not track the error (.03, -.07). `error-model-3` (error bars) and `error-model-4` (weights) failed as well. All three asked about photos, or wanted to correct the depth. This one asks about whole sets and corrects nothing. It does not revive them.

**Cheapest test that could kill it.** K22 stored the four members' predictions for 1,258 new places on the cluster (its notes say so; I could not check that the files are still there), in four parts: landmark and video (MetricScenes), indoor and nature (PanoInfinigen).
- Fix the rule first: error = .97 x spread, no new fit.
- **KILL** if, over the four parts, its average miss is not smaller than that of the constant .094, or if the rank correlation over all 16 sets falls below .7.
- Four parts cannot confirm it. That needs at least 8 new sets.
- **Cost:** 0 GPU hours, no download, under 1 CPU hour (guess).

**Trap.** The spread must leave out the sky. Over the whole picture it is .34 on Argoverse 2 instead of .049. The table uses only pixels with measured depth, so a version without any truth still needs a sky mask.

**Honest odds (guess).** It survives the free test: 55%. It earns a paragraph or a figure in the paper: 30%. It carries a paper alone: 2%. It improves the depth: under 1%.

**At best.** A warning to others that agreement between teachers is no proof of correct size, and a rough check for a new camera: photos without labels tell how wrong the size will be, within a factor of 1.3 on average and 2 at worst in these 12 sets. In the first ten sets, 20 photos were nearly as good as all of them.

---

## Ideas I tested and dropped (all measured here)

| Idea | Result | Verdict |
|---|---|---|
| **Use the true lens only where it makes the models agree more** | Right on all 3 Gate 1 sets (.164 to .141 when chosen per set). But the lens does harm on two sets only, RELLIS-3D and HAMMER, and the rule misses HAMMER: spread falls .189 to .126 while the error grows .269 to .325 (root mean square, five models). Chosen per photo it is worse than no lens: .173 against .164 | dead |
| **Read the direction of the error from differences between two members** | Best of six differences: correlation .74 over ten sets. Shuffling reaches that in 6% of cases | no evidence |
| **Take the point halfway between the answers with and without the lens** | Gate 1: .175, no lens .164. Older five domains: .085, full lens .079 | dead, repeats `driver-5` |
| **Per pixel, step away from the smaller sibling** (MoGe-2 L and B, shape only) | Every such step made the shape worse on DIODE indoor, DIODE outdoor, KITTI and NYUv2 and never better on ETH3D | dead; the size version was dead already |
| **In disputed pixels choose one answer, do not average** | Disagreement does find the bad pixels: error .02 to .03 where L and B agree, .19 to .54 where they differ by more than .2 in ln depth. But there the truth lies near one of the two answers in only 14 to 18% of cases on three of four sets (66% on DIODE indoor) | weak premise; tested on two relatives only, unlike models not tested |

**Not tested, not proposed: choose training sources by spread.** It needs GPU training, and C1 showed that a learned size correction hardly travels (slope .48 at home, .11 away). My odds: 2%.

## Why the whole angle is weak
Knowing how likely a size is wrong does not say whether it is too large or too small, so the best answer stays the same number. Doubt helps only with a second, independent source to fall back on, and none has passed here. X5 already put the gain from a *perfect* error bar at 2.6% or less.

## Limits and how to recount
- Inputs: `results/r4_C1/dimed_ensemble.tgz` (seven sets), `experiments/R2/gate1_records/` (three), `experiments/R3_explore/deshrink/table.pkl` (ARKit, Argoverse 2), `experiments/R1/*.json` (lens statistics), `research_reset/experiments/E020_camera_consistency/`, and the D001 maps of MoGe-2 L and B.
- The locked ETH3D scenes were filtered out by name before any record was read. Nothing from X6, X11 or the main test was opened.
- At least three members list ARKitScenes for training, and all four list Argoverse 2 (`experiments/R2/PANEL.md`). Those two sets are therefore new to my rule, but not to the models.
- NYUv2, DDAD, iBims-1 and ZEDD count each photo as its own place.
- The shared Python environment named in `AGENTS.md` does not exist on this Mac. I used the system Python without packages and installed nothing.
