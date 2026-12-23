# error-model-4: truth-free local weights. KILLED at the set-level step (dev half)

**Question.** Can weights estimated from member-to-member differences (no truth) beat equal weights?

**Method.** Published per-image e of the four members, U regime, seven sets. Ensemble e = mean of member e. Step 0: exact convex weights per set fitted with truth (linear program on the scoring metric). Step 1: per set, solve v_i + v_j = Var(e_i - e_j) by non-negative least squares on dev scenes, weights 1/(v_i + t), t = median of all v (0.00637).

**Dev half, macro over sets** (equal weights = 0.0972, 911 scenes)

| | macro abs e | gain %, 95% scene bootstrap |
|---|---:|---:|
| Hindsight set-level ceiling (uses truth) | 0.0844 | +13.1 [+4.8, +20.3] |
| Truth-free set-level weights | 0.0977 | -0.6 [-3.4, +2.7] |
| Member median | 0.0996 | -2.5 [-4.7, +0.4] |

| Set | scenes dev / judge | equal (dev) | ceiling gain % | truth-free gain % | median gain % |
|---|---:|---:|---:|---:|---:|
| DDAD | 500 / 500 | 0.0877 | +22.6 [+17.8, +27.1] | +3.1 [+2.6, +3.6] | -7.5 [-9.8, -5.3] |
| DIODE | 10 / 10 | 0.1529 | +5.7 [+2.0, +9.4] | +4.7 [+0.4, +8.3] | +2.5 [-0.6, +6.2] |
| ETH3D | 6 / 4 | 0.1080 | +20.8 [-2.7, +47.1] | -2.0 [-9.6, +2.7] | -4.4 [-11.3, +4.8] |
| HAMMER | 4 / 3 | 0.1581 | +10.6 [-82.0, +31.4] | -7.6 [-16.1, +17.9] | +0.2 [-4.8, +31.1] |
| KITTI | 14 / 14 | 0.0498 | +8.9 [+2.1, +18.4] | -2.5 [-5.2, -0.4] | -7.8 [-14.4, -3.2] |
| NYUv2 | 327 / 327 | 0.0582 | +7.6 [+3.9, +11.3] | -2.9 [-3.7, -2.0] | -3.8 [-6.1, -1.5] |
| iBims-1 | 50 / 50 | 0.0655 | +19.3 [+6.2, +31.3] | +5.3 [+2.7, +8.2] | -5.9 [-12.5, -0.6] |

**Verdict.** The ceiling passes (13.1% on dev, bar 8%), so there is something to gain at set level. Truth-free weights recover none of it: -0.6% against a 4% bar, interval includes 0, and 4 of 7 sets get worse (limit 2): ETH3D, HAMMER, KITTI, NYUv2. All three kill conditions fire, by a wide margin, so the judge half was not scored and the local nearest-neighbour version was not run.

**Caveats.**
- Judge half not looked at; no PLAN.md was needed. The result is a dev-half result.
- v was estimated and scored on the same dev scenes (no truth used). The idea asks for estimation on one half and scoring on the other; this in-sample version was run only as the dev step.
- Published runs give per-image median errors only. e_i - e_j stands in for the pixelwise difference, and the mean of member e stands in for the pixel-level ensemble.
- The ceiling is fitted in hindsight on few scenes for ETH3D (6), HAMMER (4) and DIODE (10), so it is optimistic.
- A likely reason, not tested: variances carry no information on member bias, and member errors are correlated, against the independence model. DDAD hindsight puts 0.9 on MetricAnything; the truth-free rule gives it 0.32.
- Only this weight rule was tried. All sets are exposed.
