# Plan and stop decision: camera-2, driver-11

Written after the dev-half run and before any judge-half scoring. Both ideas failed on dev by a wide margin, so under the round's rules the judge half is **not scored** (0 `judge()` calls). The methods below are exactly what `test.py dev` ran.

## camera-2
- O = 1 - (sum w/z)^2 / (sum w * sum w/z^2), w = squared pixel distance from the image centre, z = each model's no-focal depth map; finite positive pixels only.
- f_hat from the saved per-image `fov` (no focal given). Weights 1/(1 + r/O) for MetricAnything and FoundationGeo, 1/s for UniDepthV2 and UniK3D. r = k/a and s = c/a on a log grid that includes equal weights.
- New ensemble log depth = ensemble + (weighted mean ln f_hat - equal mean ln f_hat).
- Leave one dataset out (ETH3D, ARKit, AV2): fit on dev scenes of the other two, apply to the third.
- Control: O replaced by tan^2(fov_hat/2), same form and fit.
- Kill: Spearman(|ln f_hat/f|, 1/O) < .25 in two or more datasets for both MetricAnything and FoundationGeo; or mean held-out gain < 5%, or any family worse by more than 3%; or FOV alone gets >= 80% of the gain.
- Change forced by the data: the pack has two ETH3D families (indoor, outdoor). The kill rule's "three families" is read as the three datasets; scores are still reported over lib's four families.

## driver-11 (offline proxy only)
- The idea re-solves focal and shift with a prior term. The pack has no raw point maps, so **the actual solver test is blocked**.
- Proxy, MetricAnything only: ln z = ln z_U + beta * r/(r+O) * (ln f_cons - ln f_hat), with ln f_cons the mean of UniDepthV2 and UniK3D. beta = measured response of MetricAnything's own depth to the true focal (U to K maps) on the fitting scenes. Same leave-one-dataset-out fit for beta and r.
- Kill: MetricAnything gains under 5%.

## Exposure note
Before the run, while inspecting the data layout, one judge-half image's saved record (ETH3D courtyard: fov, e_med) was printed. It did not inform any choice. No judge-half score or correlation was computed.
