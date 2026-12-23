# distillation-2, offline part: frozen before the judge half
**Method.** Ensemble log depth at focal-error fraction rho: K + rho*(U - K), U and K each the equal log average of the four frozen members.
This is linear interpolation in log depth against ln focal (the focal error scales with rho), so the member focals do not change the blend.
rho = 1 is the frozen baseline. No parameter is fitted. e = median over truth samples of ln pred - ln truth.
**Test.** rho = .5 against rho = 1 on the judge half, families ETH3D-indoor, ETH3D-outdoor, ARKitScenes-video (lib.judge, one call).
Controls, one call each: rho = 0 (ceiling); Argoverse2 at rho = .5 (do-no-harm information, not in the kill rule).
**Kill rule (from the idea).** Kill if rho = .5 lowers |e| by less than 8% on the equal mean of the three families, or by less than 5% on any one of them (point estimates).
**(b)** ln f_true - ln f_ens = a + b*sd, where ln f_ens / sd are the mean / std of the four members' ln(focal/width). Weighted least absolute deviation
(families equal, scenes equal) on the dev half of two families; scored as mean |focal error| on the judge half of the third. "Two-parameter" is read this way.
Downgrade to low priority if the cut is below 5% in all three directions. Failing (b) alone does not kill.
**(c)** Share of the rho 1 -> 0 gain in |e| coming from images with ensemble |ln focal error| > ln 1.1. Computed once on the judge half.
**Changes forced by the data.** The pack has only U and K maps (no intermediate focal), so intermediate rho is interpolated, not run through the models.
rho = .75 and .25 were computed on dev only. No training stage (no GPU).
**Already seen on dev** (3 + 3 + 10 scenes): three-family gain at rho = .5 15.3%; indoor 6.4%, outdoor 22.9%, ARKit 11.7%. (b) failed in 2 of 3 directions.
