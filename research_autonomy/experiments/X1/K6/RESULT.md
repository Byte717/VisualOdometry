# K6. Do sharp pixels carry size? (idea X1.14)
Scored once, 2026-12-23 12:01 EST. Marks: `context/driver/X1_ideas.md`, section 4, K6 (commit 7509483), with Amendment 1 (commit 53f5918, report only). Script `code/x1_detail.py`, md5 72613300..., unchanged since the review.

## Verdict
**KILL.** Sharp pixels cut the spread of the size votes by **0.9% [-0.9, 3.2]** against the same windows at the resolution our scale branch sees. The kill mark is "below 5%". The photo vote also fails Block B's Stage 1 rule, on two of three limits.

By Amendment 1's rule the finding is worded **"does not transfer"**: on held-out training sites the gain is 2.3% [.6, 4.2], on the dev half it cannot be told from zero. But the gain at home is also below 5%, and the two intervals overlap. So: little at home, nothing measurable elsewhere.

## Question
A small network sees one 224 px window of a photo and nothing else. It votes for ln m, m = metres across the window. Does it vote better on the stored pixels than on the same window shrunk to our model's input size and enlarged again?

m = 224 Z / f, with Z = median measured depth in the window (m) and f = focal of the stored frame (px). Vote error = vote - ln m. Detail gain = 100 (1 - spread sharp / spread control), spread = standard deviation of the vote error round the arm's own mean.

*Example:* sharp .479, control .483: gain = 100 (1 - .479 / .483) = .9%.

## Data and protocol
| | Photos | Sites | Windows with truth | Families |
|---|---|---|---|---|
| Fit | C1 role `train`, long side >= 1,000 px | 938 | 89,272 | ARKitScenes, Argoverse 2, CARLA, Hypersim, MetricScenes |
| Held-out tenth of the same sites | same source; also picks the training step | 105 | 11,479 | same five |
| **Scored: dev half** of the Block B panel, long side >= 1,000 px | 197 of 330 | 79 | 2,953 | DDAD, DIODE, ETH3D, FIORD, HAMMER, RELLIS-3D, ZEDD |

- 6,957 training photos on 1,043 sites. No gate or stop site was read. The judge half stayed closed.
- 16 random windows per photo. Frozen DINOv2 ViT-B, no position given. Five heads per arm, votes averaged. Both arms share windows, seeds and batches.
- Raw metric votes: no alignment to truth. A constant offset per arm is free, because the mark is on the spread. The network is not told the focal. The dev photos are exposed data, diagnostic only.
- Windows equal in a site, sites equal in a family, families equal; 2,000 draws of sites; 95% intervals.

## Marks
| Mark | Needed | Measured | Met |
|---|---|---|---|
| PASS 1: detail gain | at least 10% | .9% | no |
| PASS 2: interval above 0 | yes | [-.9, 3.2] | no |
| PASS 3: Stage 1, spread of source over ensemble | at most 1.5 | 1.60 [1.36, 1.97] | no |
| PASS 3: Stage 1, correlation with the ensemble's error | at most .30 | .44 [.22, .58] | no |
| PASS 3: Stage 1, coverage | at least 50% | 100% (60% of the whole dev half) | yes |
| **KILL: detail gain** | below 5% | .9% | **yes** |

## Amendment 1: held-out training sites (known before the score, in no mark)
| Family | Sites | Detail gain, % |
|---|---|---|
| ARKitScenes | 38 | -.7 [-2.6, 1.1] |
| Argoverse 2 | 33 | .4 [-1.6, 2.4] |
| CARLA | 1 | 2.3 (no interval) |
| Hypersim | 18 | 3.3 [-.8, 6.8] |
| MetricScenes | 15 | 2.6 [-.4, 5.5] |
| **All** | 105 | **2.3 [.6, 4.2]** |

Spread .351 sharp, .360 control, 1.422 for a constant vote. In each of the five seeds the sharp arm had the smaller error (.366 to .371 against .374 to .379). No single family is clear of zero.

## Dev half by family (in no mark)
| Family | Photos | Sites | Spread sharp | Spread control | Constant vote | Gain, % | Gain of all others without it, % |
|---|---|---|---|---|---|---|---|
| DDAD | 50 | 25 | .428 | .424 | .710 | -.8 [-3.1, 1.6] | 1.0 [-.9, 3.9] |
| DIODE | 30 | 10 | .364 | .359 | 1.136 | -1.5 [-7.5, 5.1] | 1.1 [-.8, 3.5] |
| ETH3D | 20 | 5 | .510 | .508 | .560 | -.5 [-2.0, 4.5] | .8 [-1.4, 3.6] |
| FIORD | 20 | 2 | .389 | .378 | .785 | -2.9 [-2.9, 1.1] | 1.6 [-.3, 3.9] |
| HAMMER | 24 | 4 | .333 | .311 | .289 | **-7.2 [-15.3, -4.1]** | 2.4 [.2, 5.0] |
| RELLIS-3D | 30 | 10 | .341 | .341 | .416 | .0 [-2.9, 2.8] | -1.8 [-3.5, .4] |
| ZEDD | 23 | 23 | .422 | .430 | .600 | 1.9 [-4.2, 7.8] | 1.1 [-.8, 3.6] |
| **All** | 197 | 79 | **.479** | **.483** | 1.225 | **.9 [-.9, 3.2]** | |

- Inside families (family means taken out) the gain is **-1.1% [-2.6, .3]**. The small plus in the total comes from the family means, mostly RELLIS-3D (mean error .37 sharp, .53 control).
- Leaving out any one family gives -1.8 to 2.4%. The verdict does not hang on FIORD (2 sites) or HAMMER (4).
- The ensemble's own spread on the same windows is .402, better than both arms.

**Stage 1 variants, reported only:**
| Photos and vote | Spread ratio | Correlation | Meets both limits |
|---|---|---|---|
| Control arm | 1.53 | .50 | no |
| Sharp, no window beyond 80 m | 1.49 | .49 | no |
| Sharp, photos equal | 1.67 | .38 | no |
| Sharp, Block B's own 70 photos | 1.50 | .45 | no |

## Is the zero real, or a fault?
- The same code finds size written into a 2 px grain (40.4% [36.3, 44.2], real DINOv2) and kills size in a coarse grain (-2.2%). So DINOv2 can see fine grain and the control hides it.
- Both arms do learn size: a constant vote has a spread of 1.225, they have .48. That signal survives the shrinking.
- Separate code gives the same gain and the same spread ratio from the saved votes.
- After the score I checked units per family: window depth errors agree with the panel's stored ensemble errors once the ensemble's focal error is taken out (family medians within .11). The photo vote uses the ensemble's own focal, as written in NOTES.md, so it carries that error too (family medians of ln(f ensemble / f true): -.44 ZEDD, -.25 RELLIS-3D, -.19 DIODE, under .07 elsewhere). This touches Stage 1, not the detail gain, so not the kill.

## Deviations
1. No mark, window, arm or fit was changed. The review named no blocking point.
2. Amendment 1 was missing in the reviewed script. The reviewer wrote an add-on; I built it into `code/x1_detail_extra.py` with a check against the logged errors, tested it on the made-up worlds and ran it before the score. All written in NOTES.md first.
3. Gains per family and with one family left out were announced in NOTES.md before the score. The unit check was made after it.
4. Older open choices are in NOTES.md. The largest: a window needs 100 known depth pixels; a tenth of the train sites picks the step.

## What it shows
- At our stored resolution, giving a DINOv2 window network the extra pixels brings no measurable gain in size on new families. The best case is a few percent.
- A window alone is a weaker size source than the ensemble, and its errors partly repeat the ensemble's (correlation .44).

## What it does not show
- **Nothing about full-size originals.** Stored frames stop at 1,024 px. The step from control to sharp is 1.7 to 1.9 times for most dev families and only 1.4 for DDAD and HAMMER. Finer grain than that was never in the pictures.
- **Not that fine detail has no size information.** Training and dev pictures differ at the finest scale: .15 to .33 of the reference power in three training families, .02 to .07 in six of seven dev families. Stored files may have been shrunk by different filters. The sharp arm can lose for that reason alone, and HAMMER may be such a case (not tested).
- **Not proof that the true gain is below 5%.** The interval redraws only scored sites. Head-fitting noise is extra: with no true effect, the reviewer saw up to 5.2% on unseen families when heads were fitted on different halves of the train sites (about 1% for other seeds).
- Only DINOv2, frozen, 224 px windows. A trained encoder was not tested.
- NYUv2, iBims-1 and KITTI are stored too small and are not covered.

## Consequence by the specification
Idea X1.14 (detail branch) ends for frames of this size. The text itself says the real question needs full-size originals (3,000 px or more with measured depth); that would be a new test.

## Files
Here: `result.json`, `NOTES.md`, `AMENDMENT_1.md`. Code: `code/x1_detail.py`, `code/x1_detail_extra.py`. On the cluster in `results/x1/K6`: `records.jsonl` (197 photos, 16 windows each, both votes, truth, ensemble), `score.json`, `score.log`, `cells.json`, `inner_gain.json`, `fit.json`, `votes.npz`, `heads.pt`, pilot and noise files. Slurm 2101006 (fit, 2 minutes); the score ran on the CPU in 5 seconds. The arms are not yet in `EXPERIMENT_LEDGER.jsonl`; that is left to the lead.
