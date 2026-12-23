# R1.0 result: a large part of MoGe-2's scale error is reducible from RGB

Data: DIMED public per-image results, 4,325 images, 7 exposed sets (81 images from locked ETH3D scenes dropped). Numbers are mean |ln(pred/truth)| with equal weight per set. Intervals are scene bootstraps. No inference was run here.

| No intrinsics (U) | mean abs log-scale error |
|---|---:|
| MoGe-2 ViT-L | .146 |
| Best single model, chosen on the other sets | .126 |
| Equal log average, five separately built lineages | **.097** |
| Equal log average, all eight | .108 |

- **Registered test: passed.** Five-lineage average against the best single model: 22.7% [17.6, 27.1]. The bar was 10% with an interval above 0. Learned leave-one-set-out weights did worse (18.0%) than equal weights.
- **Error correlation between architectures is .48 within sets, not .84.** It ranges from .25 (DIODE) to .78 (HAMMER). The five lineages share 46% of their variance.
- **Consequence.** The average is a function of the RGB image only. The error it removes is therefore not ambiguity in the image. The rival hypothesis H0 (all of it is ambiguity) is rejected for these sets.

## Attempts to explain it away (post hoc: r10b, r10c)
| Alternative | Finding |
|---|---|
| Only bias cancellation | No. Spread within a set also falls, .182 (MoGe-2) and .161 (best) to .139 |
| Any averaging works | No. Averaging sizes of one lineage never beats its best member: MoGe-2 .150 vs .146, UniK3D .152 vs .128, UniDepthV2 .193 vs .165, Depth Pro 2 .136 vs .112 |
| One lucky member | No. The worst pair gives .138 and the best trio .098 |
| It is really the camera | Largely. With true intrinsics the gain over MoGe-2 is 10.0% [0.8, 17.4], against 33.0% [27.2, 38.9] without |

Which part of MoGe-2's error averaging fixes: camera part only .113, size part only .125, both .097. MoGe-2 with true intrinsics: .095.

## Limits
- All seven sets are exposed public benchmarks, and model builders may have selected on them. This is not evidence for new families.
- "Best single" excludes Depth Pro 2 H (.112), which the protocol did not list. Against it the five-model average gains about 13%.
- An ensemble is known technique and costs five models. It is evidence that the information exists, not a contribution.
- HAMMER stays at .159 and its errors stay highly shared (.78). That part may be true ambiguity.

## Corrections (appended 2026-12-22 after driver review; the registered result above is unchanged)
1. **The size of the gain depends on the comparator.** The five-lineage average (.0973) gains 22.7% over a best model chosen on the other sets, 15.6% over MetricAnything (.1153) and 12.8% over Depth Pro 2 H (.1116).
2. **Consensus on size is barely shown.** With true intrinsics the average scores .0855 and Depth Pro 2 H alone .0858.
3. **Lineage is confounded with accuracy.** The same-lineage averages mix small, weak checkpoints with the best one. "Independent lineage matters, not model count" is untested.
4. **.48 does not refute .84.** The .84 was measured on HAMMER, where this data gives .78. The old figure was over-generalized, not wrong. This amends decision D6.
5. **No raw AbsRel was measured for the average.** Only an upper bound (.150) exists, against MoGe-2's measured .157.
