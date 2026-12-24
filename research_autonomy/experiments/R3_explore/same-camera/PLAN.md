# Plan: camera-1 Test A and contrarian-3 framing (frozen before the judge half)

Written after the dev run (`dev.json`), before any judge call. Method is `test.py judge`, unchanged from here. No parameter was tuned on dev.

## camera-1, Test A
- Data: pack (ETH3D, ARKit video, Argoverse 2), judge half. Baseline: frozen ensemble, no intrinsics.
- Member focal error d = ln(tan(fov_gt/2)/tan(fov/2)) from the saved records.
- Camera type = dataset; ARKit split in two at 55 deg true horizontal fov.
- New: each member's ln depth shifted by (mean d over OTHER scenes of the same type, same half, scenes weighted equally) - d of the image. Truth is used: a diagnostic ceiling, not a method.
- Kill rule (idea text): same-camera half dies if ensemble |e| falls by less than 5%, "averaged over ETH3D and ARKit". Read as: mean of the ETH3D gain (indoor and outdoor errors averaged first) and the ARKit gain.
- Label if not killed: "survived" only if the scene interval is above 0 and both datasets gain; otherwise "inconclusive".
- Controls: same shift with d replaced by 0 (true focal, same arithmetic); real true-focal (K) maps.
- Test B (dolly pairs) needs inference and is not run. The dolly half stays untested.

## contrarian-3, framing only
Changes forced by the data:
- No virtual cameras (they need new model runs). "Camera set-up" = a natural one: each of the seven benchmarks; in the pack, ETH3D, ARKit narrow, ARKit wide, Argoverse 2.
- So camera is confounded with dataset content and ground-truth pipeline.
- The kill rule (model x camera sd < .03 AND native-ranking Kendall tau >= .9 on virtual cameras) cannot be evaluated: there are no virtual cameras to rank on. The verdict can therefore only be "inconclusive"; the numbers are reported. The selection step is not tested.
Measures (judge half):
- Share of mean e^2 that is constant per camera (raw, and with the sampling variance of the camera mean subtracted).
- |e| change when the other scenes' camera-mean e is subtracted (oracle diagnostic). One judge call on seven benchmarks (mean of the four members' per-image e, an approximation of the ensemble), one control call on the exact pack ensemble.
- Model x camera sd of e over the four members (two-way table of camera means).
- Same camera, different content: DIODE indoor against outdoor, ETH3D indoor against outdoor.
