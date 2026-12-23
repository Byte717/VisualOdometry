# Round 3 cheap tests: 26 ideas, 19 killed, 1 survived as a ceiling only (2026-12-23)
Exposed data. Every test was rerun by a second agent; every main number reproduced. Verdicts are the checker's. Gains are cuts in raw |e| against the frozen ensemble on the judge half, no intrinsics, unless stated.

| Idea | Verdict | Judge-half number |
|---|---|---|
| shared-bias-1, error-model-1: subtract the smaller sibling (ensemble) | killed | 0.75% [0.2, 1.2], bar 5% |
| other-fields-3: same, three lineages | killed | 0.7% [-0.4, 1.7], bar 6% |
| error-model-2: undo the pull to a typical distance | killed | 0.6% [-3.0, 3.6] |
| contrarian-1: same, label-shift form | killed | -1.1% [-6.4, 3.2] |
| driver-16: stretch away from the prior | killed | -2.7% [-8.7, 1.5] |
| weak-supervision-3: near-range curve | killed | helps ARKit 30%, loses on six unseen sets: -5.8% [-20.8, 5.1] |
| camera-2: weight by focal observability | killed | -14.9% [-18.9, -10.9] |
| driver-11: regularised focal solve (MetricAnything) | killed | -0.1% [-7.8, 5.0] |
| camera-3: measured focal gain | killed | 1.7% [1.1, 2.3], bar 3% |
| driver-5: partial camera correction | killed | full correction is better by 1.4% [0.3, 2.5] |
| camera-1, test A: same-camera focal averaging (oracle) | killed | 4.8% [-0.6, 9.6], bar 5% |
| error-model-4: truth-free member weights | killed | -1.9% [-4.3, 0.7] |
| error-model-3: calibrated intervals | killed | coverage 90.6% passes; width 8% worse than a constant width |
| test-time-1: shift crossing | killed on dev | focal error .049 with truth as reference, limit .04 |
| physics-1, step 0: scale from shape alone | killed | -8.1% [-14.9, -1.8] |
| physics-2: right-angle focal | killed | -2.5% [-3.6, -1.5] |
| other-fields-4: size levelling across scenes | killed | -0.1% [-2.0, 1.7] |
| driver-15: AbsRel-optimal shift | killed | AbsRel 0.5% [-1.9, 3.4] |
| driver-6: metres per pixel | inconclusive | no gain from RGB alone by identity |
| contrarian-3: error constant per camera | inconclusive | per-set constant 1.4% [-15.0, 11.1]; needs virtual cameras |
| architecture-1: relief head with known focal | inconclusive | true-focal ceiling 19.9% [7.9, 30.3] over MoGe-2, not significant over the ensemble |
| distillation-1: autofocus distance label | inconclusive | even noise-free labels do not pass; metadata quality untested |
| weak-supervision-1: focus-distance label | inconclusive | label sd .0796 against .08; flips with window size |
| architecture-3: stretch instead of shift solve | test invalid | wrong data for the written rule; shape fix only |
| **distillation-2: teachers see true focal** | **survived, ceiling only** | half the focal error removed: **10.3% [6.8, 13.7]** |

**Looks at the judge half:** 193 logged: 26 method, 65 or more control, the rest checks. One pass in 26 is about what luck allows, but this one was nearly known in advance from the true-focal gains.

**What the kills say together**
1. Recombining, reweighting or rescaling existing predictions is exhausted. Upper bounds fitted on the scored data itself are 1 to 4%.
2. The one large reducible part is focal length. True focal cuts the ensemble's |e| by about 17 to 25%; halving the focal error gives about 10%.
3. Focal cannot be squeezed out of the models' own depth maps (camera-2, test-time-1, physics-2). It needs **new information**.

**Novelty of the survivor: weak.** Known-focal photos as focal supervision are published. Depth Pro 2 (2611.26603) trains a focal estimator on about 92M photos with metadata. Not found: giving true focal only to the metric-depth *teachers* and training an image-only student, with a no-focal-teacher control.

**Next gate if this is pursued:** train only a focal predictor on photos with verified metadata, and test it on unseen cameras. Stop if it cuts the ensemble's mean |ln focal error| by less than 25%.

## Addendum (2026-12-23)
**distillation-2 is dropped** by the driver. Reasons that hold: weak novelty, and true focal can hurt on narrow lenses (Gate 1). The driver also noted that a constant shift beat it on its own judge half (21.3% against 10.3%). That is true there, but on the seven public benchmarks the same kind of shift makes the ensemble 7.8% worse while the idea gains 12.3% (`privileged-focal/CHECK.md`), so the shift is not a reason by itself.

**normal-head (architecture-2), scored 2026-12-23: killed.** Judge half, three families: |e| .0870 to .0977, -12.3% [-19.6, -5.4]. Focal error got worse on ETH3D (.061 to .075) and ARKit (.035 to .051). Rank correlation with the true focal error is .53 on ETH3D but .17 on ARKit; .30 was needed on both. Confirmed by a second agent (`normal-head/CHECK.md`): the geometry and code are right, but MoGe-2's normal head is no closer to laser normals than its point map, and even laser normals do not predict the focal error well. The premise fails.

**GPU sweep, six ideas: all killed and confirmed.** `gpu-sweep/RESULT.md`. Running total: 33 ideas tested, 26 killed, 5 inconclusive, 1 invalid, 1 survived and then dropped.
