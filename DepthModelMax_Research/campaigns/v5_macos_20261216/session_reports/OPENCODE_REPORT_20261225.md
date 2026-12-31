# Mac lab handoff — 2026-12-25

**Keep frozen HYB221 as the lead candidate.** Its full scale refit did not get past the tuning gate, so H28e does not tell us whether it would improve depth on development images. A smaller learning rate made the tied model train better and beat the older healed model, but it did not establish a gain over the frozen model. For the next GPU recipe, keep the frozen model as a control and treat the smaller rate as a trial.

HYB221 has **248,061,327 parameters**, **25.03% fewer than ViT-L**, under the **248,176,158** export cap. In the earlier E024 zero-shot run, it was **+1.80 [−4.20, +7.33] lp** behind ViT-L in U raw AbsRel. HYB221 was designated the lead using development-set oracle, K and Kc readouts outside its registered primary. That selection applies to every HYB221 comparison here. None of these development results establishes parity or generalization.

**How to read the numbers.** Unless marked train-only, these are Mac `dev_select` results: **104 frames, 26 groups**, common mask, 1200 tokens, family-mean paired changes with 10,000 group-bootstrap draws and separate one-sided 95% lower and upper bounds in brackets. **U** is unknown camera intrinsics, **K** uses known focal length in the solve, and **Kc** uses known focal length as a scale correction. Raw AbsRel is relative depth error without alignment; negative is better. A log-point (lp) is `100 × ln(error ratio)`. The U oracle aligns scale with reference depth for diagnosis only. Teacher distances compare predicted log scale or log focal length with ViT-L; negative change means closer to the teacher.

## E028 — Did the scale refit help HYB221?

**H28e was not run.** The frozen HYB221 reproduced the earlier E024 row, but its train-only tuning ratio was `0.9753346759248646` against the required maximum `0.9`. That ratio compares the per-image ridge refit with a bias-only fit. Neither HYB221 nor the tied T0 control qualified for a full refit development read. W-ridge passed the tuning gate (`0.7409578211540846`); its U result was inconclusive. H28a and H28e were co-primary with no multiplicity correction.

| Comparison (lp) | U raw | K raw | Kc raw | U oracle |
|---|---:|---:|---:|---:|
| W-ridge full refit vs frozen (H28d) | -5.979849374706314 [-13.474208923923767, 2.434177154173795] | -8.486124837163578 [-15.945229682505706, -0.08945381972305655] | -9.36729579015468 [-17.24399357544459, -0.9790520538202572] | -0.00008387595093461517 [-0.00033677290333081954, 0.00020018979641510306] |
| HYB221 bias-only vs frozen (descriptive) | -1.3115525928594031 [-2.488259520511236, -0.19314071382886436] | 0.6328133124701323 [-0.45500858312785015, 1.9502323108537795] | 1.112415037882431 [0.0024226933789581993, 2.5208758973851587] | 0.000043975483179233485 [-0.0002770117520853122, 0.0004323129582157379] |

In U, the bias-only correction helped HYB221; K moved in the opposite direction by point estimate, so this is an interference-confounded comparison for ranking routes. Its changes in teacher distance were `-0.10941350720477877 [-0.24439756575264723, 0.029231628782495266]` lp for absolute log scale and `0.0 [0.0, 0.0]` lp for absolute log focal length. W-ridge’s full-refit changes were `-2.087266884282818 [-2.8494978174664234, -1.3401531895053473]` and `0.0 [0.0, 0.0]` lp, respectively. The separate, earlier teacher-scale swap took HYB221 from **+1.80 to −2.74 lp** vs ViT-L in U using the teacher at test time. That illustrates room to fix scale; it is not a deployable model or evidence that this last-layer estimator works. Keep HYB221’s original scale path in the base GPU recipe.

## E031 — Did the smaller learning rate fix tied healing?

The original tied model and the smaller-rate run started with identical scored predictions. The config and both teacher-control checks passed. The smaller rate was **4e-6**; the original tied run used **2e-5**.

| Comparison (lp) | U raw | K raw | Kc raw | Verdict |
|---|---:|---:|---:|---|
| H31a: smaller-rate final vs own starting model | -0.6432862401194607 [-3.239358860355989, 1.7065327388298645] | -1.620716080215342 [-4.456286255341936, 1.9098704261771748] | -2.067562257421165 [-4.746273550921399, 1.4143390829701508] | Inconclusive |
| H31b: smaller-rate final vs original healed model | -4.26330968374559 [-7.190243238487685, -0.7270124034336695] | -2.263276872489976 [-5.185398792891243, 0.31915219349583773] | -3.1113317089287284 [-5.7260914360229655, -0.7709945066310238] | Supported in U |

**H31c was supported (train-only).** The measured change in the layers’ outputs was `0.9117` over the run, inside the registered range. The mean training loss fell from `0.0486546301376074554` in the first bin to `0.0453232817817479372` in the last. Over the full run, the descriptive U teacher distances changed by `-0.20895692076818603 [-0.6074480846156668, 0.16779197232271711]` lp for absolute log scale and `-1.0488140531512364 [-1.3611162665471799, -0.7347540148067777]` lp for absolute log focal length. The full U/K/Kc and U-oracle comparisons to ViT-L and ViT-B are in the [E031 comparison table](../experiments/VOD-E031_analysis/comparisons.csv).

**GPU decision:** Amendment 30’s “otherwise” rule applies. If E030 goes ahead, use **4e-6** on the tied factors as an **unconfirmed choice**. The data do not trigger freezing the tied factors or adopting per-matrix learning rates as a proven recipe.

## E029 — Which part of the head refit changed depth error?

This descriptive test replayed the earlier refit with just the scale head or just the dense prediction layers changed. All baseline and fully refitted re-reads matched their original rows. The parts need not add up; each U raw AbsRel change below is relative to the subject’s own frozen heads.

| Subject | All refitted heads (lp) | Scale-only (lp) | Dense-only (lp) | Larger U point change |
|---|---:|---:|---:|---|
| Tied control (T0) | 4.557777056524496 [1.5857122861861466, 6.928979819959453] | -0.23248640735317777 [-1.9460257475070797, 1.1856932799617395] | 4.1935163316587065 [1.9486003918434514, 6.1789572136723985] | Dense |
| Healed width (b2) | -3.775109836962482 [-5.60140586222728, -1.6088805716402568] | -2.860676407900784 [-4.971410765523109, -0.7210430904228126] | -0.7250975596031691 [-2.2051032781916535, 0.7987872300956427] | Scale |
| W-ridge | -3.1541570691192558 [-11.653263566186926, 6.25929190934181] | -7.5854799031613265 [-15.58574205517266, 0.5717420568960999] | -2.965490468051115 [-6.269938620772021, 0.48453267353738116] | Scale |

The dense changes account for most of the tied control’s U regression. The scale-only change is larger for both width models. HYB221 was not part of this decomposition. The evidence does not put joint head refitting into the default tied-model GPU recipe. [Full U/K/Kc and U-oracle results](../experiments/VOD-E029_compose/analysis_h29/summary.json) and [teacher distances](../experiments/VOD-E029_teacherdist/comparisons.csv) accompany these U comparisons.

## Run and resource notes

- E028, E031 and E029 completed without run guard stops. E028’s resume warning was the planned fit-to-read flag change. E031’s separate duplicate analysis invocation found the completed output and failed with `FileExistsError`; the successful analysis artifacts are preserved. E029 logged unsupported MPS autocast being disabled; the MPS reads finished.
- Monitoring samples did not cross the runbook’s memory or swap thresholds. The E031 cleanup removed only the duplicate statistics and resume state; the three milestone checkpoints were retained. E029 finished with `23483577148` scratch bytes; the cleanup receipt and footprint are in [events.jsonl](../events.jsonl).

## Next steps for the lead

1. Keep the frozen HYB221 comparison and register E030 before any heal. If running it, use the unconfirmed smaller tied-factor rate and require a same-protocol gain over frozen HYB221 before treating healing as useful.
2. Keep the failed last-layer refit and the descriptive bias-only result as evidence. If scale remains the limiting factor, separately register a fit that uses upstream image features, with a bias-only comparison.
3. For a parity claim, get owner approval for the independent P6 read, confirm the single frozen export satisfies the **248,176,158** parameter cap, and apply the registered **+3 lp** non-inferiority upper-bound rule and **+8 lp** per-family guardrail. Parity is a separate claim from beating ViT-L.

[Run checklist and evidence](../HANDOFF_STATUS.md) · [Full experiment ledger](../results.csv)
