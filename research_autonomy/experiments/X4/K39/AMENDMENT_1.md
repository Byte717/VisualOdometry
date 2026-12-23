**Lead, 2026-12-23:** accepted for the version with frozen features. The driver's new version (C1's trained features, `X5_ideas.md`, section 5) is a new test: it needs its own text and judge, and it must meet the return condition above.

**AMENDMENT 1 (K39), before any K39 code or score. Overrules `X4_ideas.md`, X4.2 points 2 and 3.**

**K39 is not run. X4.2 is recorded as "parked: no valid cheap test". It is not killed by a scored test, and no PASS or KILL exists.**

**Why**
1. **With ridge, "aim at the miss" is only an output correction.** t = truth, E = ensemble, both as log size. The new target is t - lambda (E - t). Ridge is linear in its target. So at equal penalty the new model is the plain model minus lambda times a linear forecast of the ensemble's error, and the average of five moves by lambda/5 of that forecast. This tests whether frozen features can foresee the ensemble's error. It does not test a new kind of member.
2. **That question already has two bad answers.** S9: frozen-feature probes of the remaining error gave no gain on left-out families. K5: the features were switched off in all eight penalty choices. K5's target was MoGe-2's error, so for the ensemble this is a strong hint, not a proof.
3. **If the features go off again, only a constant is left**, and the written mark has no guard against it. With lambda = 4 and an ensemble bias of .05, the five-model average shifts by .04.

**X4.2 may return only if** a later registered test forecasts the ensemble's error from the photo and lowers the ensemble's mean abs(e) by at least 3% *beyond the ensemble with its own constant*, interval above 0, in both places:
- left-out training families that no member lists: PanoInfinigen, CARLA, and MetricScenes without ids that start with `amd_`;
- the dev half (330 photos, ten families).

Until then X4.2 gets no prototype and no GPU time. The four members are not run on training photos for it.

**What this does not show.** It does not show that a *trained* encoder cannot learn from the shifted target. It says that no cheap test with frozen features can tell us.

**Direction.** Not easier: there is no PASS to reach. The KILL falls away, but the idea stays closed to GPU time until the condition above is met.

## Judge's note

**Do not build.**

**Checked myself**
- The algebra holds, on paper: same features, same photo weights, same penalty. If lambda = 0 and lambda > 0 choose different penalties, the plain fit changes too, but no new information enters.
- K5's report: "features off" in seven folds and in the dev fit. `FAILED_HYPOTHESES.md`, row S9: no gain on left-out families.
- Shift from a pure constant at lambda = 4: .8 times the bias, so .04 at a bias of .05 and .064 at .08.

**On memorised errors.** The ensemble's error is probably memorised on ARKitScenes, Argoverse 2, Hypersim and TartanAir, which at least three members list, and on the MegaDepth photos. Three families remain, and CARLA has only 6 training sites. Leaving one out means lambda is chosen on two families. That is too few.

**Not checked:** the attacker's 39% false PASS and 1 to 4% power. The ruling does not need them.

**Corrected:** the return condition had no number. It now has one.

**Rejected:** the fallback marks "if the lead runs it anyway". A test that is not run needs no second set of marks. If X4.2 returns, it needs new text and a new judge.
