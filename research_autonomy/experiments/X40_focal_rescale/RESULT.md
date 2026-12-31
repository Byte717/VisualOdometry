# X40: apply the true focal as a rescale, not through the model's K mode. Verdict: UNCLEAR by the pre-set marks; the rescale does not beat K, and the HAMMER harm is not removed (description, [E])

2026-12-28. CPU only, stored per-photo records, no model run. Rules: `RULES.md`, written before any number was computed. Script: `analyze.py`. Full output with input SHA-256: `analyze.out.txt` (about 15 s). Every photo is exposed [E], so these results can describe and reject an idea but never establish one.

**Protocol.** Whole photos (W), 3,554 photos, six sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE). Raw size error = mean |e|, where e = median ln(pred/truth). Counting as in `code/x22/judge.py`: places equal within a set, sets equal, 10,000 place redraws with sets fixed. Gain % = 100·(1 − candidate/reference). For each photo, ρ = ln(f_true/f_U) = ln(tan(fov_U/2)/tan(fov_true/2)) and e_resc(a) = e_U + a·ρ.

**Exactness.** The median of ln(pred/truth) is shift-equivariant, and a positive scalar leaves the valid pixels unchanged. So e_resc is exact given e_U and the model's own horizontal fov for the same fed photo. No approximation is involved.

**Not measured: RELLIS-3D.** The Gate-1 records store no field of view, and neither does any other stored RELLIS file. Measuring RELLIS needs a U rerun of the MoGe-type models on the 200 Gate-1 photos (≤0.2 GPU-h).

## Controls (all hold)
- **C1, planted focal errors.** fov_U = fov_true·exp(δ), with δ random (sd .10), +.10 or −.10, and a_p = 1 or .74. The readout recovers e_K to 1e-16 and the slope a_p to 1e-13. R² = 1. The gain is 0.
- **C2, Depth Pro 2 H** (its K is an exact rescale by construction). e_U + ρ reproduces its stored e_K: median |diff| < 1e-5, largest < 1e-4. Its ×1.10 focal response is .09531, equal to ln 1.10.
- **C3, reproduction of X37.** The U and K errors of all six models match X37's printed values within their 3-decimal rounding (largest difference .0004).

## Six-set mean, rescale against the models' own K (gain over own K, %)
| Model | U | own K | a=1 | a=.87 | a=.74 | a=.5 | LOSO a (chosen a) |
|---|---|---|---|---|---|---|---|
| MoGe-2 | .124 | .092 | .094, −1.9 [−4.1, 0.0] | +2.1 [0.7, 3.8] | +3.2 [1.8, 5.0] | −3.2 | +0.5 [−0.9, 2.0] (.70–.87) |
| MetricAnything | .105 | .106 | .114, **−7.4 [−10.0, −5.2]** | −2.7 | +1.0 [0.1, 2.1] | +4.9 [3.0, 7.0] | +1.0 [−1.7, 3.6] (.19–.54) |
| FoundationGeo | .114 | .096 | .099, −2.7 [−5.6, 0.3] | +3.3 | +6.8 [4.7, 8.9] | +6.3 | +3.9 [1.8, 5.9] (.54–.76) |
| UniK3D (comparison) | .113 | .084 | .100, −18.5 | −9.0 | −2.7 | −2.4 | −4.4 [−6.8, −2.6] |
| UniDepthV2 (comparison) | .137 | .109 | .113, −3.8 | +2.5 | +6.6 | +5.4 | +2.9 [1.3, 4.4] |
| Depth Pro 2 H (control) | .106 | .071 | = K exactly | +1.8 [−0.2, 4.0] | +0.7 | −9.2 | −0.2 |

**Mark.** No MoGe-type model beats its own K with a = 1 (0 of 3, so this is not a PASS). Only MetricAnything is worse with CI < 0, so it is not a KILL either. Verdict: **UNCLEAR**.

## The true-camera harm
- **HAMMER (U | K | rescale):**
  - MoGe-2: .201 | .179 | .193 (on W, K does not hurt MoGe-2 here).
  - MetricAnything: .171 | .187 | .195.
  - FoundationGeo: .154 | .210 | .220.
  - The rescale is worse than K for all three: −7.7, −4.5, −4.5%. Where K hurts, it does not remove the harm.
  - Signed e moves from about +.01 in U to +.17–.18 in K and +.19 in rescale. Depth Pro 2 also moves, from +.000 to +.089.
  - In U, the models assume too short a focal on HAMMER (mean |ρ| .18–.20 for MoGe-2 and FoundationGeo). This hides a too-large size estimate. Correcting the focal by any method exposes the size error, so the harm is not shift overshoot.
- **The constant +.0407 on MoGe-2:** U +6.9 [3.5, 10.6]; K −6.4 [−9.9, −3.4]; rescale −8.8 [−12.6, −5.7]. Its harm persists under the rescale and grows slightly.

## Per set, MoGe-type: winner of {U, own K, rescale}, and rescale over K
| Set | MoGe-2 | MetricAnything | FoundationGeo |
|---|---|---|---|
| NYUv2 | K (−0.3) | U (−13.0) | K (−0.1) |
| KITTI | rescale (**+9.9 [4.2, 15.7]**) | U (−25.3) | K (−17.6) |
| ETH3D | U (−4.6) | K (−3.0) | rescale (+0.9) |
| iBims-1 | rescale (+2.9) | rescale (+4.1 [0.2, 8.0]) | rescale (+1.4) |
| DDAD | K (−5.6) | rescale (+3.3) | K (−0.5) |
| HAMMER | K (−7.7) | U (−4.5) | U (−4.5) |

## How much of the U→K change the focal ratio explains (regress e_K − e_U on ρ, places equal)
- **Pooled over six sets:**
  - MoGe-2: slope .76 [.73, .78], R² .94, pure-rescale share .87.
  - MetricAnything: slope .73 [.71, .76], R² .93, share .79.
  - FoundationGeo: slope .75 [.73, .77], R² .94, share .84.
- **Per set:** the slopes range from .56 (DDAD) to .92 (HAMMER, MoGe-2). None is above 1.
- **Focal ×1.10 test (X mode):** the response slope is .84, .77 and .79. Uni models: .65 and .58. Depth Pro 2: 1.00.
- **Reading:** on these six sets the MoGe-type K mode behaves like a partial rescale with elasticity of about .75. This matches the older measured value of .74–.87. A shift that overshoots (β ≫ 1) is not seen anywhere. The idea's own kill test (RELLIS β ≤ 1.3) remains unmeasured.

## L frame (cut, 179 photos, description)
Rescale over own K:
- MoGe-2: +0.2 [−5.9, 6.3]
- MetricAnything: −3.5 [−7.8, 0.0]
- FoundationGeo: −3.5 [−8.9, 1.4]

## Caveats
- All results are [E].
- HAMMER has only 7 places, so its intervals are wide. DDAD's 50 blocks come from about 23 drives.
- The LOSO choice is made once and is not repeated inside the redraws.
- The a = .74/.87 gains are small. In hindsight, MoGe-2's best a is .76, close to .74. The a values were given in advance, not tuned here, but the photos are exposed.
