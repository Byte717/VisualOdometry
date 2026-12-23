# physics-1 step 0 (plane heights as a scale witness): KILLED on the dev half

**Question.** Do heights measured from planes (camera above floor, other planes, ceiling) correct the frozen ensemble's scale?

**Method** (`test.py`, run `test.py dev`). No-focal ensemble depth with the members' geometric-mean focal and a centred principal point. Sequential RANSAC planes in inverse depth. The support plane is the farthest plane within 45 deg of image-up. p0 = scene-equal KDE of log heights from truth of the other scenes. d = argmax sum ln p0(ln h - d) - d^2/(2 k var), where var is the variance of the members' median log depth. No support plane means no correction. Only k was tuned, on the grid .25, 1, 4, 16, 64.

**Protocol.** Raw, no intrinsics. Dev half: 6 ETH3D scenes (3 indoor, 3 outdoor), 10 ARKit, 10 Argoverse 2. Judge half (4, 10, 10) not scored; no line in `judge_log.jsonl`, so no PLAN.md was needed. Baseline macro |e| = .0957. Intervals are scene bootstraps and are very coarse with 3 scenes.

| Method | macro abs e | gain % [95%] | ARKit gain % | Argoverse abs e (base .0269) |
|---|---:|---:|---:|---:|
| heights (k=.25) | .1037 | -8.4 [-20.3, +0.1] | -0.4 [-0.6, -0.2] | .0317 |
| control: same formula, constant heights | .0959 | -0.1 [-2.6, +1.9] | +0.1 [+0.0, +0.1] | .0303 |
| control: constant offset | .0917 | +4.2 [-8.8, +13.7] | +24.1 [+11.9, +35.6] | .0529 |
| control: ln median depth shrinkage (k=.25) | .1179 | -23.2 [-44.2, -6.9] | -0.2 [-0.8, +0.5] | .0986 |
| heights, leave one family out | .1188 | -24.1 [-38.2, -11.3] | -0.9 [-1.3, -0.5] | .0918 |
| height only, no prior on d | .2167 | -126 [-201, -70] | -123.5 [-194, -77] | .0614 |

Per family for heights: ETH3D indoor -0.3 [-2.9, +1.0], ETH3D outdoor -17.5 [-47.8, -0.1].

**Kill rule from the idea text: all four conditions fire.**
1. ARKit gain beyond the better control (offset): -0.4 vs +24.1, so -24.5 points against a bar of +5.
2. ETH3D gets worse (outdoor clearly, indoor flat).
3. Argoverse |e| rises by .0048 (limit .002).
4. Correlation of the height-only scale error with ensemble e is .60 pooled (limit .4). ARKit .60, Argoverse .47, ETH3D indoor .24, outdoor .57.

**Why.** The measurement itself is reasonable, but the height prior is too broad.
- True log camera height spreads by sd .37 (ARKit), .29 (ETH3D indoor), .44 (outdoor). The ensemble's e has sd .11 on ARKit.
- Predicted and true camera height agree to a median absolute .09 (ARKit), .03 (Argoverse), .04 (indoor), .08 (outdoor) in log, where both find a support.
- A support plane was found in only 179 of 400 ARKit and 67 of 99 ETH3D indoor images.
- The tuned k is the smallest on the grid, so the fit prefers to ignore the heights. A smaller k moves toward no change, not toward a gain.
- Ceiling height is tighter (sd .12 on ETH3D indoor, 50 images from 3 scenes), but almost absent on ARKit (5 images).

Step 1 (the learned witness) is not reached: the idea made it conditional on step 0. This result does not test a learned shape network.

**Caveats.**
- The idea's "Argoverse rises" and ARKit tests were applied to dev scenes, not the judge half.
- p0 and the offset control are leave-one-scene-out over all other scenes, so they use truth (and, for the offset, ensemble e) of judge-half scenes. No judge-half score was computed.
- ARKit visit ids are not available, so two scenes may show the same room.
- p0 pools families, and the sharp Argoverse camera height dominates it. That is the method as written.
- Image-up stands in for gravity. Roll and pitch beyond 45 deg lose the support plane.
- The offset control's ARKit gain is bias removal learned across families. It hurts Argoverse badly and is not a proposal.
