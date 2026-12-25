# How far can the depth benchmarks be trusted? Plan for a small check

**2026-12-23. Only a plan: nothing has been measured.** Approved by the owner on 2026-12-23, 22:06 EST ("Yes, after those"): it starts only when the main test and the multilevel test are finished. **Started 2026-12-24:** the main test had ended without a result, so the owner was asked again and answered "Yes, start" (DIODE lens first). **Done the same day:** `benchmark_check/RESULT.md`.

**My advice:** do it as a small add-on to our own report, after the main test and the multilevel test. You get one page that says which gaps between models we may report as real.

**Question.** One model has 5 to 10% less size error than another on the seven usual test sets. Is that more than chance? And could doubts about the test data change the order?

**Already published.** The [DIMED paper](https://arxiv.org/abs/2611.20518) says small gaps are no ranking. It counts by place on three sets and says its ranges for the other four are too narrow. We would add KITTI, NYUv2 and DDAD, and the question about the test data. A limited search found nobody who did this.

**Material.** DIMED's published results for 8 models that saw only the photo, not the lens. For each of 4,325 photos we hold the size error: how much too near or too far the whole photo is. The three locked ETH3D scenes are left out.

## Step 1. Is the gap more than chance?
Photos of one place are alike. So we redraw whole places at random, with the rules already fixed for X12, the check of your ideas file. Errors are averaged over the photos of a set, then over the sets. For each of the 28 pairs of models this gives the smallest gap we could see: half of the 95% range, in % of the worse model's error. Only larger gaps survive.

| Set | Places | Known doubt about its metres |
|---|---:|---|
| KITTI | 28 drives | none found above 1% (our reading) |
| NYUv2 | 157 groups of photos | up to 3.5% (published, other sensors of this type) |
| DDAD | 50 clips | no figure |
| iBims-1 | rooms unknown, 100 photos | no figure |
| ETH3D | 10 | no figure |
| HAMMER | 7 or fewer | no figure; walls and tables placed by hand |
| DIODE | 6 | 4 or 8%, depending on the lens, if measured along the slanted ray (our arithmetic); one outside test disagrees |

Sets with 10 places or fewer get no verdict of their own.

## Step 2. Could wrong metres change the order?
For each surviving gap: by what factor must all metres of a set be wrong before the order flips? We compare that with the table, in the worse direction, one set at a time and all together. Where there is no figure we write "cannot be judged", never "fine".

## Step 3. Which DIODE lens is right?
Two lens values are in use, 1.49 times apart. Many photos differ only by a turn of the camera. In a level photo, a turn of 20 degrees moves the middle about 323 pixels with one lens and 481 with the other. So the photos themselves show the lens. **No download is needed:** all 771 photos are on our cluster, with 675 such pairs.

This also answers an open question of X12. It matters for our older DIODE results and for step 2, where we use 8% until it is settled.

## What counts, fixed now
- **The gaps hold, for known doubts only:** at least 14 of the 28 pairs could show gaps under 5%, some gaps survive, and none of them flips within a known doubt.
- **The gaps are not supported:** fewer than 14 pairs could show gaps under 10%.
- Either must be true twice: for all seven sets, and for KITTI, NYUv2 and DDAD alone. Everything else is **in between**.
- **Lens:** a value wins if, of at least 100 usable pairs, 90% lie within 5% of it. Otherwise it stays open.
- The exact rules, "usable pair" included, are reviewed before any score or photo is opened. A second agent recounts every deciding number.

## Cost and limits
- Under one hour of my time for steps 1 and 2, and about the same for step 3. No GPU. You may have to log in to the cluster again. It pauses when the main work needs the machine.
- We have used these scores before, so a good result is weak evidence. Back then the smallest visible gap was about 5 to 10%, so "in between" or "not supported" is likely.
- Most papers print another score. We hold it for only 4 of the 8 models. Repeating step 1 there cannot change the verdict.
- Scores cannot prove that a label is wrong. Only step 3 tests the data itself.

**Odds (my estimates).** A paper of its own: 10 to 15%, not the 60% I first said. Useful for our own report: about 70%. A clear answer on the lens: about 85%.

**Decided:** steps 1 to 3 run as a small add-on, after the main test and the multilevel test. Nothing becomes public without the owner's yes.
