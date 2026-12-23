# Check of distillation-2 (offline part)
**Verdict: survived, as a ceiling only.** The kill rule was met on the judge half and the number reproduces. It says true focal is worth something. It does not say an RGB-only student can get it.

Code: `check.py` (own lookup, averaging and focal conversion). One extra judge() call, note "check"; the other numbers read both exposed halves without a logged look. All |e| values are raw metric scale error.

**Implementation: no error found.**
- Rerunning `test.py` functions gives identical main, ceiling, (b) and (c) numbers. Independent code: 10.3% (outdoor 6.5, indoor 13.8, ARKit 10.7).
- Focal from records equals focal from K, portrait included. No image dropped. Plan written before the judge call; 3 looks reported, 3 in the log.
- Interpolation holds. ARKit runs at a wrong SfM focal give the same slope of e against ln f as the no-focal runs (.84/.87, .83/.85, .46/.44, .61/.62). Replacing the U-K blend by "slope x focal error" gives 10.0%, so the gain is a focal effect.

**What weakens it**
1. *The pass was nearly known beforehand.* The idea quotes the true-focal gains on these same scenes. Halving them by linearity gives about 12%, against a bar of 8%. The judge half adds little.
2. *The margin depends on the split.* Over random splits of the same scenes the rule passes 63% of the time; indoor falls below 5% in 30%. Judge outdoor is one scene at 0% (courtyard) and one at 13% (playground).
3. *Part of the judge gain is a shift nearer.* The ensemble is too far in all three families. One constant fitted on the dev half of the other two families gives 21.3% on judge, more than the true-focal ceiling (16.4%). After removing such a constant from both arms, rho = .5 gives 5.7% [3.3, 8.5] on judge (outdoor 0.8%), which would fail the rule. On dev it gives 18.6%, on all scenes 15.0% [9.2, 20.2].
4. *Halving is far from what exists.* Mean |ln focal error|, three families: ensemble .063, the best of the five models .061 (MoGe-2). None is near .032 overall, though MoGe-2 is at half of the ensemble on ETH3D outdoor (.042 against .085). The two-parameter fit changes sign between halves.

**Why the shift does not explain it away.** On seven public benchmarks (4,325 images, mean of member errors) a .05 shift makes things worse (-7.8%), while rho = .5 gains 12.3% [8.9, 16.5] (judge half 12.1% [8.4, 16.5]). Six of seven sets gain 12.9% or more; HAMMER gets worse (-14.4%). A .05 shift also doubles the Argoverse2 error.

**Next step, if any.** Do not start with teacher distillation. First test only whether a focal predictor trained on photos with verified EXIF cuts the ensemble's focal error on unseen cameras. On the pack a cut of a quarter (rho = .75) is worth 5.8% (judge) to 7.1% (all scenes), so stop if the cut is below 25%. Any student must also be compared with a constant-shift control.
