# error-model-3: frozen plan (written after the dev run, before any judge-half score)

Exact code: `test.py` (`test.py judge`). Nothing in it changes after this file.

**Method**
- Point: frozen four-model ensemble, no intrinsics. e = median ln(pred/truth).
- sigma^2 = a^2 + b^2 var_members(e_med) + c^2 var_members(ln focal); a >= 1e-4, b, c >= 0; Gaussian likelihood, calibration families weighted equally.
- Interval: prediction * exp(+/- q sigma). Hierarchical q: 80% quantile with each of G=8 calibration families at mass 1/9 and 1/9 at infinity. Image-level q: ceil((n+1) .8)/n quantile of pooled images. Constant-width controls use sigma = 1 with the same two calibrations.
- Leave one family out. Calibration = dev-half scenes of the other 8 families. Evaluation = judge-half scenes of the held-out family.
- Coverage and width: mean per scene, then family, then over families. Intervals: 1000 scene bootstraps of the evaluation half (calibration held fixed).
- Matched-coverage width: for each method, one common multiplier so that mean held-out coverage on the evaluation half is exactly 80% (uses evaluation labels; diagnostic, needed for kill rule 2).
- Risk-coverage: within each family keep the 70% of images with the smallest sigma; |e| is scene-weighted; gain = 1 - mean over families of kept |e| / mean over families of all |e|. A random 70% has the expected value of all images.

**Kill rule (from the idea, nominal 80%)**
Kill if any: (1) mean held-out-family coverage of the hierarchical sigma(x) interval < 75%; (2) sigma(x) shortens mean log width by < 10% against constant sigma at matched coverage; (3) keeping the 70% most confident lowers |e| by < 15%.
Stop (no problem to solve) if image-level sigma(x) coverage averages >= 77% with no family below 65%.

**Forced by the data**
- Nine families: ETH3D (pack version only, indoor and outdoor merged, so it counts once), ARKitScenes, Argoverse2, KITTI, DDAD, DIODE, HAMMER, NYUv2, iBims-1.
- Member field of view exists only for ETH3D, ARKitScenes, Argoverse2. Elsewhere var_focal = 0.
- Published families have only per-image e per member, so ensemble e = mean of member e (on dev pack images this differs from the exact ensemble by a median .0044). Member disagreement uses differences of per-image e, which depend on the truth only through the evaluation mask.
- lib.judge is called once with base == new, because this idea does not change the point prediction.

**Dev result at freeze time:** coverage 89.6, matched shortening -7.9%, retention gain 10.1%. Rules 2 and 3 fail on dev.
