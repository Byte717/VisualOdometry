# Block C1: result (scored once, 2026-12-23 12:04 EST)

**Verdict: FAIL.** Winner configuration (b), seeds 0, 1, 2; best stop-site step of each. Protocol: raw metric scale error |e|, no camera given, no alignment, sites equal within a set, sets equal, |e| averaged over seeds, photos prepared like training views. All seven benchmark sets were already exposed.

| Condition (all three needed) | Result | Holds |
|---|---|---|
| Better than MoGe-2 on gate sites in at least 5 of 6 families | 5 of 6 (Hypersim is worse) | yes |
| At least 8% lower on the seven sets, interval above 0 | 11.1% [7.3, 14.9]; seeds 10.4, 10.4, 12.6 | yes |
| Lower than MoGe-2 plus one stop-site constant, interval above 0 | 3.8% [-1.3, 8.4]; refitted constant 3.3% [-2.0, 8.1] | **no** |

| Set | MoGe-2 | C1 | Change, % |
|---|---:|---:|---|
| KITTI | .199 | .116 | +41.6 [31.9, 51.0] |
| DIODE | .183 | .155 | +15.4 [8.0, 21.9] |
| iBims-1 | .127 | .110 | +13.8 [5.6, 21.1] |
| DDAD | .122 | .115 | +5.6 [-1.4, 12.0] |
| HAMMER | .205 | .209 | -2.0 [-12.4, 5.5] |
| ETH3D | .095 | .104 | -9.4 [-34.1, 10.7] |
| NYUv2 | .058 | .070 | -21.7 [-30.9, -12.8] |

- **Concentrated:** without KITTI the gain is 3.4% [-0.9, 7.4].
- **One constant (+.0407 in ln) alone gives 7.6%.** That is about two thirds of C1's gain. It does not mean that C1 moves everything farther: it moved ETH3D nearer and left HAMMER almost unchanged.
- **Audit:** applying only C1's set averages gives .126, only its within-set part .142, both .124, MoGe-2 .141. Slope of applied on needed correction within sets: .48 on gate sites, .11 on the benchmarks.
- **Leaks (Amendment 6):** without shared posters and streets still 5 of 6 families, but ARKitScenes falls from 8.2% to 1.9% [-11.3, 13.3].
- **Reported only, exposed photos:** the four-model ensemble plus C1 is 3.2% [0.7, 5.8] better than the ensemble and 2.3% [1.2, 3.4] better than the ensemble plus MoGe-2. Below the 5% mark used for prototypes. ZEDD +28.4%, RELLIS-3D +2.4%, FIORD -18.6%. Original photos: +10.5% [6.4, 14.3].
- **Driver's prediction** (`PREDICTION_driver.md`, committed 11:58:38; the first score files are from 11:32, the verdict from 12:04:10, so it came before the verdict was computed, not before scoring): 9 of 9 ranges hold; it gave this outcome 15% and a pass 35%.

**Not shown:** that the size branch learned something useful beyond one constant on photos from elsewhere. **Not proven:** that it learned nothing; the interval against the constant is wide (-1.3 to 8.4%).

**Consequence:** C2 does not run. The registered search ends here as a negative and diagnostic study. The exploration track continues by the owner's later instruction.
Files: `results/r4_C1/` (verdict, audit, corr, per-photo records), code `c1_score.py`, `c1_audit.py`, `c1_corr.py`.

## Corrections and checks, added after the verdict (2026-12-23)
No number, mark or verdict changed.
- **Two limits that Amendment 5 asks for were missing here:** KITTI, DDAD and HAMMER use an input shape that is only 1.4% of the training samples; the gate sites leave out the views on which MoGe-2 is worst (7 to 11% of the views in three families).
- **Under the rule of Amendment 1** (6 of 7 families, at least 8% on the benchmarks) C1 would have passed. The third condition was added in Amendment 4, before any gate or benchmark score was read, and it decided the verdict.
- **Counted again by a second agent with its own code:** FAIL. Every compared point value agrees. None of 2,304 combinations of site rule, weighting and seed averaging passes with both constants. Scripts: `results/r4_C1/recount/`.
- **Chain check:** winner written before scoring, seeds the only difference, baseline equal on all photos, no photo missing, doubled or locked. The rest was not possible before the cluster login closed at 12:12. **Completed at 14:01 the same day:** b0 and b2 run again on 120 photos give the stored errors (largest difference .0004 on 60 benchmark photos, .002 on 60 gate photos); full hashes match (report, section 14); the logs of the three scoring jobs show no error. b1 was not run again. Output: `results/r4_C1/recount/chk_c1.out.txt`.
- **Two wordings above were corrected:** "before scoring", and "most of the gain is everything a little farther".
- **`results/r4_C1/runs/b0..b2/config.json`:** the cluster user name in the folder paths was replaced by `$USER`. Nothing else changed. SHA-256 before: b0 f0ae604f6ce80f51, b1 637305b92a92cf97, b2 eba7c81c20e2d3de (first 16 characters).
