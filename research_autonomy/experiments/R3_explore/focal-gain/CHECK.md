# Check of focal-gain (second agent)

`test.py` rerun from a private copy: both result files reproduce exactly. `check.py` recomputes the main numbers with its own code and full-resolution records. All data is exposed. 10 judge looks added, marked "check".

**No leakage found.** Signs, horizontal field of view to focal, portrait images, id matching and scene averaging are right. Fits use dev only. PLAN.md was saved 32 s before the only judge run. Judge looks match the report (9, 3, 18). No images dropped.

| Idea | Tester | Check | Judge-half number, raw metric |
|---|---|---|---|
| camera-3 | killed | **killed** | true focal: gain rule vs plain g=1 +0.1% [-0.9, 1.1]; consensus focal vs frozen +1.7% [1.1, 2.3] |
| driver-5 | inconclusive | **killed** | true focal: fraction vs full correction -1.4% [-2.5, -0.3] |
| architecture-3 | killed | **test-invalid** | criterion as written was never scored; estimate +8.1% raw AbsRel, but \|e\| -1.2% [-5.3, 2.5] |

## camera-3
- Leaving out one of four families instead of one of three sources does not rescue it. Against g=1: +2.6% [0.7, 4.4] on judge, -3.4% [-7.0, -0.2] on dev. Consensus focal: +2.1% on judge, -2.6% on dev.
- Fitting four shared gains on the judge half itself gains only 3.7% [-1.2, 8.1] over g=1. There is little to win.
- The 17 to 19% over the frozen ensemble is the true focal, not the gains.

## driver-5
- Its written rule did not fire (+11.8% [7.5, 16.4] over frozen). That gain is all from the true focal, and applying the full correction does better.
- A damped step should help most with an imperfect focal, so I tried unfiltered SfM focal on the pack (my addition, not in the idea). The fraction changes sign across folds (-.15, 1.01, 1.17), and it loses to the full correction by 13.2% [8.8, 18.3] and to frozen by 17.0% [-1.9, 39.2].

## architecture-3
- The idea asks for raw AbsRel on KITTI, DDAD, iBims and DIODE. The test moved this to the pack, where the shift solve barely harms shape. The idea file itself reports large harm on KITTI (aligned AbsRel .041 to .078), so the move removed the effect being tested.
- Estimate of the original criterion, MoGe-2 only: raw AbsRel from each image's median error and aligned AbsRel, assuming Laplace residuals. Shape loss per set comes from two aggregates in `ideas_agents.json` (KITTI .078, seven-set mean .0562).
  - Sanity: seven-set raw AbsRel .1369 estimated against .1367 in `R1/r10b_attack.json` with true focal; .1564 against .1568 without.
  - Four sets, all images: .1177 to .1077, **+8.5%**. It stays between 5.5% and 11.4% however the unknown loss is spread over the other sets. The bar is 5%.
  - The judge interval [6.1, 10.3] takes the assumed shape loss as known, so it is too narrow.
- KITTI carries it: without KITTI the gain is 2.9% (range -1.0 to 6.7).
- This is a shape fix. |e| ties on the benchmarks, and the pack's 2.5% [-0.0, 4.9] comes from Argoverse, which these models trained on. It is not a route to lower scale error.
- To settle it: the per-image AbsRel of the true-focal run is in the published files, but `lib.py` does not serve it, so I did not open it. Serve that field, run MoGe-2 without focal on the four sets, stretch, and score.
