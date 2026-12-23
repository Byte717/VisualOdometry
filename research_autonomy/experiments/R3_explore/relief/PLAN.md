# architecture-1, offline part: frozen before any judge-half look

## What can and cannot run
The relief-gauge head needs panorama crops (a download the owner has not approved) and a MoGe-2 run to cache tokens. Neither is done. **The head is not tested.**
Offline, on the pack only, we run:
- CEILING (uses true focal; not a method): e = e_MoGe2,U + ln(f_true / f_own), f from the saved MoGe-2 no-focal FoV.
- Controls, same formula with another focal: UniK3D U focal; UniDepthV2 U focal.
- Control: constant offset in ln f; control: linear head on (1, ln f_own, ln aspect). The idea trains these on panoramas. Here they are fitted by least squares on the pack's DEV scenes of the OTHER two datasets (leave one dataset out). This is a change forced by the data, and it is not the same control.
- Reference: MoGe-2 true-focal mode (K), and the frozen four-model ensemble (the round's baseline).

## Aggregation
|median ln(pred/truth)| per image, mean per scene, then per dataset, then over ETH3D, ARKit, Argoverse (indoor and outdoor ETH3D merged, as in the idea text). lib.judge logs the same numbers with ETH3D split into two families; both are reported.
Focal error |ln f_true - ln f_used| is aggregated the same way, computed once on judge.

## Kill rule (thresholds as written in the idea)
The idea kills if: mean focal error .081 -> not <= .060; scene-mean |e| .090 -> not <= .081; any family more than 5% worse; token head not 10% better than the ln-f_own-and-aspect head.
A ceiling has zero focal error, so only the second and third can be tested offline:
- KILLED if the CEILING itself has 3-dataset |e| > .081, or makes any of ETH3D/ARKit/Argoverse more than 5% worse (a head cannot be expected to do better than the true focal).
- Otherwise INCONCLUSIVE: the head stays untested. This is never "survived".
- The thresholds were written against a full-pack baseline of .090. If the judge-half baseline differs enough that the absolute rule (<= .081) and the relative rule (>= 10% gain) disagree, say so and call it inconclusive.

## Dev result seen before freezing
See dev.json. Ceiling .0699 vs own .0824; ETH3D -3.8%.
