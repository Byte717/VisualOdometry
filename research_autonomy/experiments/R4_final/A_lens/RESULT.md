# Narrow-lens check: claim killed, 0 of 5 models pass (2026-12-23)
709 exposed images from seven benchmark sets, five models, true focal given. Rules in `PLAN.md`, fixed first. Scene bootstrap, sets weighted equally. All numbers are changes in ln(pred/truth); positive is farther.

| Model | crop to half the view angle (bar .10) | crop minus painted border | slope per halving, across images (bar .10) |
|---|---:|---:|---:|
| MoGe-2 | +.075 [.060, .090] | +.100 [.066, .136] | -.091 [-.175, -.015] |
| MetricAnything | +.059 [.044, .074] | +.114 [.078, .151] | -.060 [-.145, .009] |
| FoundationGeo | +.074 [.048, .106] | +.656 [.607, .705] | -.160 [-.279, -.043] |
| UniDepthV2 | +.018 [-.019, .055] | +.186 [.168, .206] | +.100 [-.014, .206] |
| UniK3D | +.043 [.006, .079] | +.138 [.123, .154] | .000 [-.068, .068] |

- **Lens-specific claim: killed.** Cropping does push depth farther in four models, but by .04 to .08, below the bar. Across images there is no consistent lens effect.
- Without HAMMER the crop effect is smaller still (see `result.json`, per-set values).
- **The rival explanation is not supported either.** I predicted that, inside a set, true-focal error grows when a model guesses too short a focal, most strongly in MoGe-type models. The slopes are the wrong sign or near zero: +.11, +.20, +.01 for MoGe-type, +.35 and +.16 for the ray-conditioned models.
- **The painted-border control is a poor control.** It moves some models a great deal (FoundationGeo by -.58), so it is unusual input, not a neutral one. "Crop minus painted border" should not be read as a lens effect.
- So the large true-focal error on RELLIS-3D and ZEDD (Gate 1) **stays unexplained**. View angle alone does not produce it here. Scene content or camera processing are open possibilities, not findings.
- The first launch of this check was stopped unread because the panel was larger than the plan said.

## Correction, 2026-12-23 14:54 EST (D79): one row, same verdict
UniDepthV2's own code returned a map one pixel wide for all 108 DIODE crops (370 x 494 px), and `lens.py` stretched it without a warning. These crops were run again with the padding repaired (`code/lens_repair.py`, merged by `code/lens_merge.py`). The table above and `result.json` stay as they were; **`result_repaired.json` replaces them for UniDepthV2.**

| UniDepthV2 | crop to half the view angle | crop minus painted border | slope per halving |
|---|---:|---:|---:|
| as first reported | +.018 [-.019, .055] | +.186 [.168, .206] | +.100 [-.014, .206] |
| **repaired** | **+.019 [-.016, .057]** | **+.188 [.168, .209]** | +.100 [-.014, .206] |

- Still 0 of 5 models pass. The other four models are not touched: their numbers come out the same to the last digit.
- On DIODE alone the mean crop error goes from +.066 to +.078 (true camera given).
- Checks: running the old rows again gives the stored `result.json` exactly. The repair run gives the same errors as before on the 108 whole DIODE photos (largest difference .003), and, without the repair, the same wrong crop errors (.004).
