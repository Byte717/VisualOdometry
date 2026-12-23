# K2. How much do models trust the size of an object? (ideas X1.4, X1.6)
Scored once, 2026-12-23 15:16 EST. Marks: `context/driver/X1_ideas.md`, section 4, K2, with Amendment 1. Script `code/x1_size.py`, md5 7b1e1ceb..., commit fd77eea. Slurm job 2101402 (ilab1, RTX A4500, 71 minutes). Choices made before scoring: `NOTES.md`.

## Verdict
**PASS (used too little), by the smallest margin the mark allows.** Three of five models are low in all four places; three are needed. The third, UniDepthV2, is below its limit in the own photo by only .2 standard errors.

Two findings of different strength:
- **Strong: an object pasted into another photo hardly moves the scene.** All five models use 3 to 10% of the weight that the object deserves. The limits are 27 to 63 standard errors away.
- **Weak: the same in the object's own photo.** Models use 17 to 74% there. The arm has 38 objects, and FoundationGeo and UniK3D miss the mark.

## Question
Enlarge an object k times with its foot point fixed. If a model reads metres from object sizes, the rest of the scene must come nearer.
- beta = -slope of ln(predicted depth outside the object) on ln k. beta_net = beta of the object - beta of the same shape filled with scrambled pixels.
- beta* = sigma_m^2 / (sigma_m^2 + sigma_H^2): the weight the object deserves. sigma_m = sd of the model's log error on the untouched photos, sigma_H = sd of ln height in the object's class.

*Example, MoGe-2, object made twice as large, cross-photo:* beta* .228 asks for a scene 15% nearer (2^-.228 = .85). The object moved it 2.3% (slope .033), the scrambled shape 1.8% (.026). Net: .5%.

## Data and protocol
| Arm | Pairs | Sites | Classes |
|---|---|---|---|
| Cross-photo | 256 (300 wanted, 150 needed) | ARKitScenes 60, Hypersim 60, PanoInfinigen 60, TartanAir V2 36 (60 pairs), MetricScenes 13 (16 pairs) | 6 (5 needed): chair 46, person 46, stool 43, potted plant 42, bottle 40, lamp 39 |
| Own photo (Amendment 1) | 38 objects | Hypersim 14, MetricScenes video 10, ARKitScenes 3, TartanAir V2 3, PanoInfinigen 2 | bottle 15, person 11, stool 6, chair 4, potted plant 2 |

- C1 training families, sites with role `train` only. Diagnostic data, no benchmark.
- Raw metric depth, camera unknown to all models, no alignment to truth. Measured depth and focal were used only to build the pictures and beta*.
- 643 photos a model (256 pairs and all 387 own photos). No prediction failed, no pair was lost.
- Pairs equal in a site, sites equal in a family, families equal. 95% intervals from 2,000 redraws of sites.

## Marks
| Mark | Needed | Measured | Met |
|---|---|---|---|
| Enough data | 150 pairs, 5 classes | 256, 6 | yes |
| **PASS 1**: beta_net at most .5 beta*, cross-photo and own photo, ln Z and ln(Z/f) | 3 models | **3** (MoGe-2, MetricAnything, UniDepthV2) | **yes** |
| **PASS 2**: beta_net above 0 (ln Z, cross-photo) | 2 models | 5 | **yes** |
| KILL: beta_net at least .8 beta* (ln Z, cross-photo) | 3 models | 0 | no |
| Not read: interval includes 0 | 4 models | 0 | no |

## Numbers
Limit = .5 beta*. Distance = (limit - beta_net) / standard error; negative = missed. Raw = slope of the object alone / beta*.

**Cross-photo**
| Model | Readout | beta_net [95%] | beta* | Ratio | Distance | Raw |
|---|---|---|---|---|---|---|
| MoGe-2 | ln Z | .007 [.001, .013] | .228 | .03 | 35 | .14 |
| | ln(Z/f) | .012 [.006, .019] | .209 | .06 | 27 | .18 |
| MetricAnything | ln Z | .008 [.001, .014] | .245 | .03 | 35 | .11 |
| | ln(Z/f) | .012 [.005, .019] | .234 | .05 | 32 | .14 |
| FoundationGeo | ln Z | .021 [.014, .028] | .267 | .08 | 32 | .11 |
| | ln(Z/f) | .026 [.019, .034] | .264 | .10 | 28 | .13 |
| UniDepthV2 | ln Z | .023 [.015, .031] | .584 | .04 | 63 | .03 |
| | ln(Z/f) | .029 [.019, .040] | .594 | .05 | 50 | .06 |
| UniK3D | ln Z | .023 [.013, .034] | .438 | .05 | 34 | .04 |
| | ln(Z/f) | .033 [.022, .045] | .429 | .08 | 30 | .08 |

**Own photo**
| Model | Readout | beta_net [95%] | beta* | Ratio | Distance | Raw | Low |
|---|---|---|---|---|---|---|---|
| MoGe-2 | ln Z | .054 [.030, .086] | .215 | .25 | 3.6 | .57 | yes |
| | ln(Z/f) | .052 [.032, .077] | .151 | .34 | 2.0 | .80 | yes |
| MetricAnything | ln Z | .040 [.019, .059] | .236 | .17 | 7.7 | .32 | yes |
| | ln(Z/f) | .043 [.027, .059] | .163 | .26 | 4.8 | .55 | yes |
| FoundationGeo | ln Z | .067 [.032, .110] | .230 | .29 | 2.3 | .45 | yes |
| | ln(Z/f) | .063 [.026, .107] | .115 | **.55** | -.3 | .82 | **no** |
| UniDepthV2 | ln Z | .043 [.005, .083] | .209 | .21 | 2.9 | .39 | yes |
| | ln(Z/f) | .048 [.014, .081] | .103 | .46 | **.2** | 1.08 | yes |
| UniK3D | ln Z | .091 [.028, .159] | .181 | **.502** | 0 | .60 | **no** |
| | ln(Z/f) | .098 [.030, .165] | .131 | **.74** | -.9 | .97 | **no** |

sigma_H: person .19, chair .30, stool .30, bottle .44, potted plant .68, lamp .94.

## How firm is it
- **The PASS is little better than a coin toss, because of the own-photo arm.** After the verdict I counted how often three or more models stay low in all four places when sites are redrawn: 62% (not planned, no mark). By model: MetricAnything 93%, MoGe-2 85%, UniDepthV2 58%, FoundationGeo 40%, UniK3D 15%. Three families have only 2 or 3 sites there, so the true uncertainty is larger.
- **If the outline counts as size evidence, the own-photo arm does not show "used too little".** The scrambled control keeps the outline at the wrong size, so size read from the outline is subtracted. The raw slope on ln(Z/f) reaches .80 to 1.08 of beta* in four of five models. The reviewer named .8 before scoring as the point where the claim is not shown.
- The cross-photo result has neither problem: there even the raw slope is at most .18 of beta*.
- beta_net is 2 to 8 times larger in the own photo than across photos. So pastes are partly disbelieved, or an object counts for more in its own surroundings. The test cannot separate the two.
- The change of sigma_H before scoring made the PASS harder. The build's version gives the same verdict, with four low models.

## Reported only (in no mark)
**Does a right-sized paste (k = 1) lower the error outside it? No.**
| Model | Mean abs. log error outside, untouched | Change, all hosts | Change, worst third of hosts |
|---|---|---|---|
| MoGe-2 | .130 | +.002 [-.003, .008] | +.002 [-.007, .011] |
| MetricAnything | .137 | +.001 [-.004, .006] | -.006 [-.017, .006] |
| FoundationGeo | .138 | +.001 [-.005, .006] | **-.013 [-.024, -.003]** |
| UniDepthV2 | .299 | +.009 [.003, .014] | +.006 [-.004, .014] |
| UniK3D | .243 | +.013 [.006, .020] | +.013 [.004, .023] |

- Only FoundationGeo gains, and only where the host was badly wrong. UniDepthV2 and UniK3D get worse.
- **Untouched photo's error against (ln height - class mean)**, 387 objects, ln Z: -.04 [-.13, .03], -.06 [-.15, .02], -.08 [-.18, -.002], -.07 [-.14, -.01], -.07 [-.14, -.02] (models in the order above). ln(Z/f): -.05 [-.13, .00], -.06 [-.17, .01], -.09 [-.18, -.03], -.07 [-.14, -.00], -.06 [-.12, -.02]. Tall objects of a class are placed slightly too near.
- Re-paste in the own photo at k = 1 moves the depth by .0008 to .0012 in the middle, so cutting and pasting itself does no harm.
- Across photos, chairs (.02 to .06) and persons (.02 to .04) move the scene most; stools, bottles, lamps and plants hardly (-.02 to .02). Plain means over 39 to 46 pairs a class.

## Deviations
1. **sigma_H** was half of the 16-84% range in the build. The reviewer called this blocking. It is now the plain sd, as the text says. Changed at 12:22, before any model output existed; self test repeated at 14:02 with all six cases right.
2. 256 cross-photo pairs instead of 300, because MetricScenes gave 16 of 60.
3. The own-photo arm has 38 objects of 387. The fixed 1% rule for the uncovered outline drops 298. The amendment names no lowest number.
4. The run came after a cluster login gap (12:12 to 13:50). Nothing was lost.
5. `EXTRA_SLOPE.md` (three extra lines the lead will print) was found after the score and is not done here. The rows it needs are on the cluster.

## What it shows
- Across photos, none of the five models lets one object of known class and wrong size set the scale of the scene in any useful amount.
- In an object's own photo there is some use of size: beta_net is above 0 in all five models and both readouts.

## What it does not show
- That training on wrong-size swaps would help. A model may be right to doubt a pasted object without shadow.
- That more use of size lowers the error. The k = 1 paste gives no sign of it.
- Anything about benchmark photos, or models that know the camera.
- Whether the models ignore size or ignore pastes: the own-photo arm was added to settle this and is too small to do so.

## What follows by the rules
**Lead: confirmed, extra slope lines and next step in `LEAD_NOTE.md`. X1.4 is not started (D88, D89).**

PASS buys X1.4 (vote head) the next stage and nothing more. The specification warns that some of its nine kill tests will pass by luck, and this one passed at the minimum. For X1.6 (catalogue objects pasted into photos) the cross-photo numbers are a warning: pasted sizes are read, but at 3 to 10% of their worth.

## Files
Cluster, `results/x1/K2`: five files with one line a pair, `score.json`, `score.log` (full printout), `selftest_final.log`, `x1_size.run.py`, `k2_recount.py`. Pictures: ilab1 only, node-local. Here: `result.json`, `NOTES.md`, pair lists. A recount with separate code agrees with `score.json` to 16 digits.
