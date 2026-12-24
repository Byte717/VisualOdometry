# Check of driver-9, driver-10, driver-12 (own code, `check_a.py`)
Gains are cuts in the ensemble's |e|, no intrinsics, 95% scene bootstrap, 4,000 draws. All frozen numbers reproduce. 400 images, 17 presentations, 4 members, nothing dropped.

| Idea | Dev | Judge | All 50 scenes | Best with choices made on judge | Verdict |
|---|---|---|---|---|---|
| driver-9 | 17.0 [4.4, 27.0] | -8.7 [-18.3, -0.2] | 6.7 [-4.4, 16.6] | 42 choice rules: 1.3 [-3.6, 5.9]; with a strength factor: 6.7 | killed, size not settled |
| driver-10 | 1.8 [0.7, 2.8] | 0.7 [-0.7, 2.1] | 1.4 [0.3, 2.3] | best subset of framings: 3.8 [3.0, 4.6] | killed, safe as written |
| driver-12 | 9.9 [1.4, 18.2] | -18.0 [-43.5, 10.2] | -0.5 [-19.3, 13.1] | any t: 0.7; 360 forms: 0.9 [0.0, 2.1] | killed, robust |

**driver-9**
- The chosen zoom moves predictions nearer in 48 of 50 scenes. It helps where the base is too far and hurts where it is right (scene correlation .76 dev, .77 judge).
- On dev, `meadow` and `electro` give .0126 of the .0168 gain. Judge has no outdoor scene like them, and Argoverse, already right to about .02, costs .0113. A gap this large appears in 2% of random splits.
- Nothing was fitted, so all 50 scenes count: 6.7. That falls to 2.1 [-7.2, 10.2] without `meadow`, and to 1.4 [-9.9, 11.5] with ETH3D as one family.
- The choice carries real information: swapping shifts between scenes of a family gives -8.5 on all 50 (none of 4,000 swaps as good) and -15.8 on judge (4.7% as good).
- It does not beat a constant shift. Moving everything 3% nearer, tuned on dev, gains 5.8 [2.6, 9.3] on judge; on all 50 the rule beats it by 0.3 [-10.8, 9.4]. That shift is only a control: it loses 2.0 [-5.3, 0.6] on the seven public sets.

**driver-10**
- Framing moves the ensemble by .011 (median sd) against a median error of .063, so there is little jitter to remove.
- Only a hand-picked subset (cut_bottom, cut_left) passes 3%. The best subset on dev (cut_bottom) gives 2.8 [1.4, 4.1] on judge.

**driver-12**
- The -18% is one scene. In `playground` FoundationGeo is .39 too near and the others .15 to .23 too far. Equal weights cancel this (|e| .103); stability weights do not (.217). Without it: 1.3 [-7.7, 11.3].
- t at the grid edge does not matter; t = 0 gives the same result.
- Rank correlation is .13 [.02, .22] on judge and .23 [.15, .30] on all 50, so that half of the kill rule is not safe. The gain half is: no form reaches 4% on judge or on all 50.
- A fixed weight vector (dev mean of these weights: .47, .25, .13, .15) gains 6.4 [2.2, 10.7] on judge and 3.7 [0.7, 6.8] on the seven public sets, with KITTI -10.8 and iBims-1 -17.8. Found after seeing judge numbers.

**Mean of medians against the averaged map:** a good stand-in. Median gap .001 to .002 per family, correlation at least .996, one ARKit image off by .14. With averaged maps as the base, judge gains are -9.2, 0.6 and -18.0. `lib.sample` reads the pack half a cell off (Argoverse .016 too far, ETH3D outdoor .009); I rounded the index, which removes it. The sweep is not affected.

**Judge looks:** 4 through `lib.judge`, marked "check". Bounds, controls and scene tables also used judge scenes outside it.

**Not checked:** seven zooms (the sweep has four), masking, averaged maps for changed images (not saved), a rerun of the models. ETH3D has 2 judge scenes per family, so judge intervals are too narrow. PLAN.md, test.py and three models' data share one timestamp (02:32), so I cannot show the rules were written before dev numbers were seen.
