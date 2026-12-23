# Check of per-pixel-size (driver-6, driver-15)
Second-agent check, exposed data. `check.py` is written separately from `test.py`. Raw errors, judge half unless marked.

**Code and leakage.** Signs, fov-to-focal conversion, id matching (largest gap to the published e is .10, on HAMMER) and scene weighting are right. No truth is used at prediction time, no image is dropped, and `test.py` was not changed after the judge run. Judge looks are as reported (1 and 2). Rerunning `test.py` gives the saved numbers exactly, and `check.py` agrees with them. This check added 24 judge looks marked "check".

## driver-6: rule met, but the gain is explained. Final: inconclusive, no next step
- **The pass is firmer than "bare minimum".** The same 4 sets pass on both halves, and P(at least 4 sets) is .95 dev and 1.00 judge by scene bootstrap. Image-weighted sd gives 4 dev / 5 judge sets, IQR 5 / 5.
- **It is ordinary focal conditioning.** The spread of ln(Z/f) is 10% tighter than MoGe-2 simply given the true focal in 0 of 7 sets (dev 1). On mean |e| it is slightly worse: .0922 to .0944, -2.4% [-6.4, 0.3].
- **The 35.7% is not a gain over our baseline.** It compares MoGe-2 with a true focal to MoGe-2 without one. Against the frozen ensemble without focal: +6.5% [-4.2, 19.0]. Against the ensemble given the same true focal: -7.6% [-17.3, 3.7].
- **RGB only, it gives nothing.** Z/f times the model's own focal is Z again. Borrowing another RGB focal: MoGe-2 Z/f with the ensemble focal is -3.6% [-23.5, 17.3] against the ensemble; ensemble Z/f with the best dev focal (MetricAnything, +1.5% on dev) is -22.3% [-31.9, -13.4].
- Not tested: whether *training* on Z/f beats training on Z with the same focal input. Saved predictions cannot answer that.

## driver-15: the tested form was wrong, the kill stands. Final: killed
- **The -9.3% is an artefact.** The theory gives a shift of s^2 with factor 1. The test fitted a free factor (7.6 to 10.4), which mostly absorbs the ensemble's far bias, then pushed high-spread images to near-zero depth (the six worst are all ETH3D `playground`, s .5 to .7).
- **Corrected version, factor 1, nothing fitted** (chosen after dev, before my judge run):

| | dev AbsRel gain % | judge AbsRel gain % | judge \|e\| gain % |
|---|---:|---:|---:|
| 4 video families, real per-pixel ensemble | +1.8 [-1.3, 4.7] | **+0.5 [-1.9, 3.4]** | -3.1 [-11.3, 4.4] |
| seven sets, proxy | +2.7 [-0.4, 5.3] | +3.1 [-0.3, 6.0] | -0.6 [-5.8, 3.4] |

- The proxy uses the published ensemble e and spread per image, with a normal within-image residual sized by MoGe-2's aligned AbsRel. It clears 1.5%, but the interval includes 0 and HAMMER, where the ensemble is biased far, supplies 66% of the gain.
- **The spread is not what helps on real maps.** The same average shift given to every image beats s^2 on the video packs (AbsRel +6.6% against +0.5%). On the proxy s^2 is ahead by 1.8% [-1.3, 4.5].
- It fails the 1.5% bar on the real maps and does not lower |e|, the project's score. At most it is a 0 to 3% AbsRel readout trick.
- Capping s at .2 with a fitted factor: +1.9% [-5.4, 10.1] video, +2.4% [-2.3, 6.0] proxy; |e| worse on both.
- Argoverse AbsRel (.41) is dominated by a few outlier samples (dev: 3% of samples carry 46% of the aligned error), so that family barely responds to any shift.

**Limits.** ETH3D has 2 + 2 judge scenes in the packs, HAMMER 3. The follow-up controls (same mean shift, |e|, family shares) were added after my first judge run.
