# K22, result (scored once, 2026-12-23 15:18 EST): NOT READ, for both encoders
**The test could not measure what it was built for.** At new places the small heads miss the size by far more than allowed: the DINOv2 control spreads by .349 [.325, .372] on MetricScenes and .328 [.296, .366] on PanoInfinigen; the limit is .20. So there is no PASS and no KILL. X1.9 stays parked; nothing is built.

Setup: 1,258 places never seen by the heads (566 MetricScenes, 692 PanoInfinigen), five folds, 150 heads; one RGB photo, no camera, raw metres; ensemble of four. Script sha1 `0b24393d32bdb04a77d2dd6f91b903cbb9d57a68`, reviewed before the score.

| MetricScenes, 566 places | SigLIP 2 | V-JEPA 2 | Needed for a PASS |
|---|---|---|---|
| Drop in shared error against DINOv2 518 px, fit 1 / fit 2 | .070 [-.017, .158] / .160 [.047, .262] | -.022 [-.146, .096] / .072 [-.068, .216] | .20 or more, lower end .05 or more, in all four |
| Drop against DINOv2 at the encoder's own grid, fit 1 / fit 2 | .058 [-.031, .150] / .146 [.037, .248] | -.033 [-.161, .092] / .021 [-.124, .176] | the same |
| Spread against the two controls | 1.04 / 1.04 | 1.20 / 1.16 | 1.15 or less |
| Mark reached | no | no | |

PanoInfinigen: drop of SigLIP 2 between -.007 and .042, of V-JEPA 2 between -.200 and -.093 (it shares more there).

**What can be said**
- Not read means exactly that: "another encoder shares less of the error" is neither shown nor refuted.
- Had the family been readable, neither encoder would have passed: no drop reaches .20. Neither would have been a KILL: at least one upper end lies above .20.
- **The test cannot be saved by a repeat.** Even heads on MoGe-2's own features spread by .283 there, also above .20. K3 was not read for the same reason (.246). Fixing it would need a trained model, not a small head.
- SigLIP 2's drop in the video part alone is .17 to .19 (445 places, report only). Among 32 such report lines this is no finding.

**Recounted by the lead** (`recount.py`, `results/x2/K22/recount.txt`): spreads, shares and drops from the stored head predictions with own code and own draws. All point values agree to the third digit.

Views removed by the C1 filter: at scored places 75, 202, 40, 201 (landmark, video, indoor, nature); at all places 313, 254, 46, 317. DINOv2 was pretrained, without depth, on Google Landmarks v2 pictures.

## One recommendation to the owner (15:19 EST; the owner decides)
**End the search for new accuracy methods now, as if both had been killed.**
1. A third try with small heads would fail at the same limit.
2. The numbers that can be seen do not point to a gain of the needed size.
3. Even a PASS would only have opened a path that the driver gave about 2 chances in 100 (D54), with more than 50 GPU hours before an answer.
4. The main test and the plan for one small model are the better use of the time.

In the paper it must read "not measured", never "other encoders do not help". Until the owner answers, nothing is built.
