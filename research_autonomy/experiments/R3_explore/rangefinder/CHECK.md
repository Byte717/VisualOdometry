# Check of rangefinder (exposed data, simulated readings, raw, median-pixel e)

Own code: `check.py`. All reported numbers reproduce: 4.2% [-39, 33], 3.5% [1.2, 5.6], ceilings 20.4% and 2.8%, sd .0796 and .045. Sampling matches the saved per-image errors (median gap .002 to .005 on ETH3D and ARKit). Signs, windows and id matching are right. No leakage: fits use the source dev half, no image is dropped from |e|, PLAN.md predates judge.json, and the five logged looks match the report. The extra judge numbers (weak-supervision-1, context.py) were not logged but were disclosed.

## distillation-1: tester says killed. Final: inconclusive
The kill rule does fire as written, but it would have fired on perfect labels too.
- **True labels also fail it:** ETH3D->ARKit 20.4% with an interval across 0 [-14, 44]; ARKit->ETH3D 2.8%. Both directions together: 7.8%.
- **ARKit->ETH3D could not pass.** With the gate fixed at 3 m, the best constant and slope chosen on the ETH3D judge half itself gain 5.9%. The idea lists the gate as a fitted parameter; the test fixed it (stated in PLAN.md).
- **ETH3D->ARKit 4.2% is one noise draw.** Over 40 draws: median 5%, range -17 to 23, 38 to 40% of draws above 8%. The slope is fitted on 49 images.
- **Constant only (slope dropped, post hoc):** ETH3D->ARKit 28.6% [4.7, 46.1], range 28 to 32 over draws. ARKit->ETH3D 4.6% [1.2, 7.6]. Fitted on the other ETH3D half it ranges from -7 to 31.
- "Ceiling" is a misnomer. Simulated labels beat it on ARKit->ETH3D (3.5 against 2.8).

**This does not rescue the idea.** Subtracting a flat .06 with no labels gains 31% on ARKit judge. ETH3D and ARKit simply share a sign. In the published results (same four members, predicted median under 3 m) the bias is HAMMER +.135, NYUv2 +.033, iBims-1 -.037, DIODE -.154. A flat -.06 would worsen iBims-1 (.066 to .105) and DIODE (.178 to .223). Selecting on predicted depth pushes these a little negative, but iBims-1 is also negative over all its images. The idea says the bias has one sign in its three near-range sets (ARKit, ETH3D, HAMMER). That holds for those three but not for iBims-1 and DIODE, so a low-capacity range correction is not enough. A content-based head is untested.

## weak-supervision-1 step 1: tester says survived. Final: inconclusive
sd of ln S_A - ln S_true, limit .08:

| reading (ARKit) | judge | dev | all 20 scenes |
|---|---:|---:|---:|
| frozen: central .15, median | .0796 | .060 | .071 [.054, .085] |
| side .05 / .10 | .087 / .085 | .071 / .076 | .079 / .081 |
| side .20 / .33 | .069 / .049 | .062 / .055 | .065 / .052 |
| median of ratios | .069 | .049 | .060 |
| single centre point | .096 | .089 | .093 |
| window low / left / right | .086 / .084 / .093 | .068 / .087 / .099 | .078 / .086 / .096 |

- The pass has a margin of .0004, 44% of scene resamples exceed .08, and the result flips with window size and place. A sensor that reads one point fails.
- The tail decides it: 3% of ARKit judge images carry 87% of the squared error; without them sd is .029. The tester's remark that a perfect point "barely narrows the sd" undersells the label: mean |label error| is .029, against .061 after the best constant.
- ETH3D-indoor judge is two scenes, relief and relief_2, which by name look like one place.
- Break-even: with 10% reading error the label is as wrong as the ensemble with true focal (ARKit .085 against .086, ETH3D-indoor .078 against .079). At 5% it is .052 and .048.
- No gain in |e| was tested. Step 1 only says a clean central reading can label most images.

## Looks
Three extra entries in judge_log.jsonl, marked "check". Seed, gate and window sweeps on the judge half used lib.compare and are not logged; they are post hoc and support no pass.
