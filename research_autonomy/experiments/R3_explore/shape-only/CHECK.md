# Check of physics-1 step 0: KILLED confirmed, one of the four stated reasons was a bug

`check.py dev`, then `check.py judge` once (own plane finder, prior and fusion; five lines in `judge_log.jsonl`, all marked "check"). Protocol: raw, no intrinsics, mean |e| per scene, family, then over families. Step 1 (learned witness) is not tested here either.

**Reproduced.** The tester's dev scoring reruns exactly from its cached features (.0957 to .1037, -8.4%). My own planes with the tester's rule give .0998 (-4.3%): same sign, so the size depends on the random plane search.

**No leakage that helps the idea.** No images dropped, no judge look by the tester, signs, focal and portrait handling correct, ARKit images upright. Priors use truth of other scenes in both halves, as leave-one-scene-out asks.

**Problems found**
1. Support plane = "farthest plane within 45 deg" picks slanted facades. True Argoverse camera height then reaches 64 m (sd of ln .80, should be near constant), and this feeds the prior and its bandwidth. The idea says "lowest large plane". Corrected rule: lowest plane parallel to the largest up-facing one, with a robust bandwidth. Argoverse sd drops to .11 (robust .03).
2. With the fix, the Argoverse condition no longer fires on dev (.0269 to .0244). "All four fired" should read three.
3. The outdoor height spread of .44 is mostly outliers (robust sd .04 after the fix). The ARKit spread is real (.36, robust .26).
4. k was at the grid edge. Extending to .01 gives -0.4%, so no gain was hidden there.
5. PLAN.md does not exist. Harmless, since the tester never scored the judge half.

| Arm | dev macro | judge macro | ARKit dev / judge | Argoverse dev / judge | ETH3D in, out (judge) |
|---|---:|---:|---:|---:|---:|
| tester, k=.25 | -8.4% | .0864 to .0893, -3.3% [-6.5, -1.0] | -0.4 / -0.2% | -17.8 / -47.7% | +1.1, -1.3% |
| corrected, k=.25 | -6.2% | .0864 to .0934, -8.1% [-14.9, -1.8] | -0.6 / -0.1% | +9.4 / -16.9% | -4.7, -16.1% |
| constant offset (control) | +4.2% | .0864 to .0771, +10.8% [+4.6, +16.7] | +24.1 / +29.2% | -96.5 / -132.4% | +22.7, +13.0% |

**Kill rule after the fix.** ARKit gain is about zero at small k and negative at larger k, against a bar of 5 points beyond the offset. ETH3D gets worse on both halves. Height-only error correlates with e at .61 pooled, .59 on ARKit (limit .4).

**Could a better version pass?** Tried on dev:
- Same-family prior: +0.8% [-0.3, +2.0] at best k.
- Perfect planes (true heights times the ensemble's scale error, an oracle): +0.5% [-0.4, +1.4]; same-family prior +1.1% [-0.6, +2.6]; ARKit 0.0%. So plane quality is not the limit, the height prior is.
- Regression of e on the height witness beat the offset on dev (+7.6%, ARKit +8.0%), but its slope is negative (-.10), the reverse of the idea, and ln median depth alone did the same (+8.4%, ARKit +10.1%). On judge it is -0.4% [-5.8, +4.5], ARKit -3.2%.

**Limits.** 3 dev and 2 judge scenes per ETH3D family. Support found in 177 of 400 ARKit dev images. The offset control is bias removal and hurts Argoverse badly; it is not a proposal.
