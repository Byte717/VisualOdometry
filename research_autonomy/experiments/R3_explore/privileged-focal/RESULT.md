# distillation-2 (offline part): privileged-focal distillation
**Question.** How much does the frozen ensemble's |e| fall if its focal error is halved (U-to-K blend in log depth)?
**Method.** See PLAN.md. Raw metric error e = median ln(pred/truth); K = true focal given (diagnostic ceiling, not deployable). Exposed data only.
Scenes dev / judge: ETH3D indoor 3 / 2, ETH3D outdoor 3 / 2, ARKit 10 / 10, Argoverse2 10 / 10. Judge: 538 images in the three families, no missing values, no failures.

| rho = .5 vs no focal | dev |e| | dev gain % | judge |e| | judge gain % [95% scene bootstrap] |
|---|---|---|---|---|
| three-family mean | .1186 to .1005 | 15.3 [8.0, 20.2] | .1075 to .0964 | **10.3 [6.8, 13.7]** |
| ETH3D indoor | .0789 to .0739 | 6.4 | .1148 to .0989 | 13.8 [13.5, 14.1] |
| ETH3D outdoor | .1516 to .1169 | 22.9 | .1157 to .1082 | 6.5 [-0.0, 13.3] |
| ARKit | .1254 to .1107 | 11.7 | .0920 to .0822 | 10.7 [5.4, 16.3] |
| Argoverse2 (not in rule) | .0269 to .0264 | 1.9 [-2.1, 6.5] | .0231 to .0220 | 4.8 [0.3, 9.1] |

**Ceiling (rho = 0).** Judge: three-family 16.4% [11.3, 21.5]; indoor 22.7, outdoor 8.0, ARKit 18.9. Dev: 28.7% (10.8, 43.2, 22.5).
Dev curve, three-family gain at rho = .75 / .5 / .25 / 0: 7.9 / 15.3 / 22.3 / 28.7%.

**(b) Two-parameter focal recalibration, held-out family, cut in mean |ln focal error|** (judge / dev):
indoor +15.3% / -6.1%; outdoor +9.3% / +43.4%; ARKit -7.2% / -26.7%. Not consistent: the sign changes between halves or families. No evidence of a transferable simple pattern.
By the plan's reading (downgrade only if all three directions are below 5%) there is no downgrade. Under the stricter reading (5% needed in every direction) it would be downgraded.

**(c) Share of the rho 1 to 0 gain from images with focal error > 10%** (judge): three-family 35% (41 of 538 images, 12% by weight); indoor 38%, outdoor 59%, ARKit 18%.
On dev: three-family 86%, indoor 223% (other images lose on balance), outdoor 96%, ARKit 22%. Not stable.

**Verdict: survived** the offline kill rule (10.3% >= 8%; every family >= 5%). Outdoor clears it narrowly, on 2 scenes.

**Caveats.**
- This is what halving would give if depth moved linearly from the U answer to the K answer. It does not show that a student can halve the focal error. (b) gives no support for that.
- The blend halves the whole U-K difference, including any part not caused by focal. No intermediate-focal inference was run. Per member on dev, e_U - e_K correlates .89 to 1.00 with the focal error, with slopes .13 to .85.
- Dev and judge differ a lot by family (ETH3D has 5 scenes per family), and the scene bootstrap over 2 scenes is not a usable interval.
- The ceiling says nothing about shared size bias, which remains at rho = 0.
- Both halves are exposed data used in earlier rounds; one of 51 ideas. A pass is a ticket to a registered test (the training stage, not run), not a result.
- judge() was called 3 times: main, ceiling control, Argoverse2 report (labelled control). (b) and (c) were computed once on judge.
