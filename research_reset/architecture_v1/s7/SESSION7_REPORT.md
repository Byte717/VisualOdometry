# Session 7 — Dense metric consensus: decision experiment

**Decision: reject dense metric consensus (DMC). No GPU expenditure is justified.**

- DMC lost to simply retraining MoGe-2's own CLS scale head:
  - Development set: −10.7% raw AbsRel [−17.7, −3.6].
  - Independent SUN RGB-D: −33.2% [−60.1, −12.0].
- On SUN, DMC was worse than the untouched model.
- Inverse-variance weighting added nothing in-domain. Its only measurable effect was on SUN, inside a failing pathway.
- The one robust positive finding is ordinary decoder fine-tuning with the full upstream objective. That's a control, not a contribution.
- Ordered transport remains an untested secondary hypothesis. Nothing here bears on it.

Protocol, commands and data are in this directory. `PROTOCOL.md` and `groups.json` were frozen at `ee5c48c` before any data was fetched; the code is at `1779ba5`; the results are in `results/`. Every number below is a new MacBook measurement unless marked as historical.

## Answers

| # | Question | Answer |
|---|---|---|
| 1 | Did the earlier 10% fine-tuning gain survive the calibration controls? | **About half did.** Re-running the S6 recipe on the S6 data reproduced the gain: +10.11% [6.61, 13.63] over untouched 1,728 tokens (3 seeds). Against a single log-scale offset fitted on the same 160 images, the gain shrinks to **+5.33% [−2.28, +10.98]**, which is not established; the offset alone gives +5.06%. With the full upstream objective, 800 images and the higher learning rate (`FT_hi`), decoder fine-tuning does beat calibration: dev +10.1% [4.0, 15.7], SUN +13.1% [5.6, 19.9]. |
| 2 | Does dense consensus outperform the original CLS scale pathway? | **No.** The primary candidate `DMC_W` is worse than the retrained CLS head on dev (−10.7%), on the S6 dev set (−19.5%) and on SUN (−33.2%), with every interval below 0. It is also worse than one global offset (dev −4.6% [−13.3, 3.3]; SUN −23.9%). |
| 3 | Does uncertainty weighting improve over uniform aggregation? | **Not in-domain.** dev: `DMC_W` vs `DMC_U` is −0.03% [−6.1, 5.7]. With the same cross-entropy-only head, weighted vs uniform is +0.98% [−2.1, 3.9]. On SUN, weighting helped the cross-entropy head (+12.5% [2.3, 21.6]), but both readouts were far worse than every control. Weighting damps a failure; it doesn't create a gain. |
| 4 | Does the improvement transfer to independent data? | There is no DMC improvement to transfer; DMC degrades on SUN. Decoder fine-tuning trained only on ARKitScenes/AV2 did transfer modestly: `FT_hi@3600` vs untouched default is +5.2% [2.0, 8.1] on SUN, mostly through scale. Calibration offsets did **not** transfer (−9.1% on SUN). |
| 5 | Is the contribution sufficiently distinctive? | No. See the novelty section: uniform consensus is standard relative-to-metric alignment, inverse-variance weighting is textbook, and the closest current work (FoundationGeo) argues for spatial scale fields rather than a global one. The empirical result is negative anyway. |
| 6 | Is GPU expenditure justified? | **No.** Pre-registered criteria 2, 3 and 4 all fail, so criterion 5 (GPU preparation) is not triggered. No GPU experiment is prepared. The independent review's 16 GPU-hour figure is withdrawn rather than recalculated; it was never measured, and nothing now needs it. |

## What was run

**Cohorts.** Groups were frozen before fetching; full definitions are in `PROTOCOL.md`.
- `train`: 635 frames from 80+80 new ARKitScenes visits and AV2 logs.
- `s6_train`: 160 frames, the S6 learning set.
- `inner`: 64 frames, used only for choosing learning rate and epochs.
- `dev`: 160 frames, 20+20 fresh groups. This is the primary ranking set.
- `s6_dev`: 128 frames, used only to reproduce S6.
- `sun`: 218 SUN RGB-D frames, non-NYU sensors, V6 dev bucket, 150 capture-session groups.
- All roles are disjoint by group.

**Exposure, kept separate from scene separation.**
- Every ARKitScenes/AV2 role is a family MoGe-2 trained on, so no generalization claim is made from them.
- SUN RGB-D is absent from MoGe-2's published training list, but it is indoor only. Its V6 dev bucket was previously used to rank V6 candidates, and its grouping is a capture-session proxy.
- V6 confirm/final buckets, NYU and all locked partitions were never fetched.

**S6 reproduction.** All 288 S6 frames were re-fetched on this Mac (Python 3.14, torch 2.13). They are **bit-identical** to `s6/audit.jsonl`: RGB SHA-256 and projected label SHA-256 match 288/288, including the AV2 LiDAR projections. Untouched ViT-L at 1,728 tokens scored raw AbsRel **0.1100**, against 0.10998 recorded in S6. The common masks differ slightly because more arms are intersected here.

**Model and protocol.**
- MoGe-2 ViT-L, official weights (SHA `280741fd…`), MPS fp32, regime U (no intrinsics given). Input is 896-px RGB; labels are 384-px planar z.
- Encoder features were cached in fp16. Decoding from the cache vs fp32 gave at most 1.4e−4 relative depth difference and 0 mask flips (`logs/parity.log`).

**Arms**

| Arm | Description |
|---|---|
| `L1200/1728/3600` | untouched model at three token counts; 3,600 is MoGe's default (`resolution_level=9`) |
| `cal` | one global log-scale offset, +0.0719, fitted on `train ∪ s6_train` |
| `cal_family` | per-dataset offset (ARKit +0.047, AV2 +0.094); a diagnostic, not RGB-only. On SUN it falls back to the global value. |
| `cal_s6` | offset fitted on the S6 learning set at 1,728 tokens (+0.046) |
| `CLS` | pretrained scale MLP retrained on cached CLS tokens, MSE on log scale. Learning rate 1e−5 and 8 epochs chosen on `inner`. |
| `DMC_ce` | 64-bin log-depth head (1.6 M parameters), cross-entropy only. Readouts: `direct` (per-pixel exp E[ℓ]), `uniform`, `weighted`. 3e−4, 8 epochs. |
| `DMC_U` / `DMC_W` | cross-entropy + |ĝ − log s*| through the uniform or weighted aggregator. `DMC_U`: 3e−4, 30 epochs. `DMC_W`: 1e−3, 22 epochs. |
| `FT_s6` | S6 recipe on `s6_train`: 160 steps, batch 1, learning rate 2.5e−6, global/edge/scale losses only |
| `FT_lo` / `FT_hi` | full upstream objective (global, patch_4, patch_16, edge, metric_scale, mask; `normal_map` omitted for lack of GT normals). Neck + points/mask/scale heads trained, one pass at batch 4 (199 updates), warm-up then cosine, learning rate 2.5e−6 / 2.5e−5. |

`FT` arms were trained on 1,728-token features. 3,600-token decoder backpropagation measured 13.1 GB on this 16 GB machine. They are evaluated at 3,600 tokens (primary) and 1,728 (secondary). The encoder stays frozen and there is no augmentation; that is a deviation from upstream training.

**Uncertainty.**
- Every trained arm has three seeds.
- Intervals come from 4,000 hierarchical bootstrap draws: scenes are resampled within each family, and one training seed is drawn per model. Readouts of the same model share that draw.
- Intervals are descriptive and not adjusted for multiplicity.
- The between-seed SD of the composite raw error is at most 0.002 for all FT and CLS arms. DMC is noisier: up to 0.010 on dev and 0.027 on SUN.

## Results

Raw AbsRel is lower-is-better, and the composite is the geometric mean of the two family means. Signed log is the median of log(pred/gt). Aligned is the oracle median-scaled AbsRel, a diagnostic only. F1 is boundary F1 on dense labels (ARKit, SUN). All results are common-mask, regime U, seed means. Full tables: `results/endpoints.json`, `results/comparisons.json`, `results/per_image.csv`.

**Fresh in-domain dev (ARKitScenes + AV2, families MoGe-2 trained on)**

| Arm | Raw | ARKit / AV2 | Signed log | Abs log | Aligned | F1 |
|---|---:|---|---:|---:|---:|---:|
| L3600 (default) | .1283 | .083 / .198 | −.077 | .090 | .0620 | .682 |
| L1728 | .1152 | .071 / .187 | −.053 | .074 | .0615 | .635 |
| L1200 | .1120 | .069 / .182 | −.037 | .067 | .0616 | .617 |
| cal | .1134 | .073 / .176 | −.005 | .059 | .0620 | .682 |
| cal_family (diag.) | .1121 | .071 / .177 | −.006 | .056 | .0620 | .682 |
| **CLS** | **.1072** | .067 / .171 | −.006 | .047 | .0620 | .682 |
| DMC_ce.direct | .1465 | .103 / .209 | −.021 | .073 | .1100 | .011 |
| DMC_ce.uniform | .1247 | .084 / .185 | +.000 | .067 | .0620 | .682 |
| DMC_ce.weighted | .1235 | .085 / .180 | −.007 | .062 | .0620 | .682 |
| DMC_U | .1186 | .080 / .176 | −.010 | .057 | .0620 | .682 |
| DMC_W (primary) | .1186 | .079 / .178 | −.005 | .056 | .0620 | .682 |
| FT_lo@3600 | .1152 | .075 / .178 | −.054 | .074 | .0598 | .676 |
| **FT_hi@3600** | **.1020** | .067 / .156 | −.028 | .052 | **.0583** | **.685** |
| FT_hi@1728 | .0989 | .063 / .155 | −.011 | .046 | .0588 | .630 |

**SUN RGB-D (unseen family for MoGe-2; indoor; never used for fitting or choice)**

| Arm | Raw | Signed log | Abs log | Aligned | F1 |
|---|---:|---:|---:|---:|---:|
| L3600 (default) | .1098 | −.029 | .100 | .0425 | .351 |
| L1728 | .1122 | −.040 | .104 | .0424 | .342 |
| cal (= cal_family) | .1198 | +.043 | .100 | .0425 | .351 |
| CLS | .1115 | +.012 | .096 | .0425 | .351 |
| DMC_ce.uniform | .1900 | −.005 | .171 | .0425 | .351 |
| DMC_ce.weighted | .1664 | −.036 | .155 | .0425 | .351 |
| DMC_U | .1647 | −.043 | .158 | .0425 | .351 |
| DMC_W | .1485 | −.077 | .144 | .0425 | .351 |
| FT_lo@3600 | .1078 | −.014 | .096 | .0422 | .342 |
| **FT_hi@3600** | **.1041** | −.024 | **.094** | .0422 | **.352** |

**Key paired comparisons:** Δ = 100·(1 − candidate/reference); positive means the candidate is better; seed-inclusive 95% intervals.

| Comparison | dev | s6_dev | sun |
|---|---|---|---|
| L3600 vs L1728 | −11.3 [−15.7, −6.9] | −10.2 [−16.1, −5.9] | +2.1 [−0.7, 4.8] |
| cal vs L3600 | +11.6 [3.9, 18.7] | +16.0 [7.2, 26.1] | −9.1 [−17.7, −0.8] |
| CLS vs cal | +5.5 [1.9, 9.0] | +3.6 [−2.5, 9.2] | +7.0 [3.7, 10.0] |
| FT_s6@1728 vs L1728 | — | +10.1 [6.6, 13.6] | — |
| FT_s6@1728 vs cal_s6@1728 | — | +5.3 [−2.3, 11.0] | — |
| FT_hi@3600 vs cal | +10.1 [4.0, 15.7] | +12.1 [−0.7, 21.9] | +13.1 [5.6, 19.9] |
| FT_hi@3600 vs L3600 | +20.5 [16.9, 24.3] | +26.2 [21.0, 31.3] | +5.2 [2.0, 8.1] |
| **DMC_W vs CLS** | **−10.7 [−17.7, −3.6]** | −19.5 [−32.8, −8.4] | **−33.2 [−60.1, −12.0]** |
| DMC_W vs cal | −4.6 [−13.3, 3.3] | −15.2 [−30.8, −2.0] | −23.9 [−50.7, −2.5] |
| **DMC_W vs DMC_U** | **−0.0 [−6.1, 5.7]** | +1.9 [−6.6, 8.9] | +9.9 [−6.0, 25.9] |
| DMC_ce.weighted vs .uniform | +1.0 [−2.1, 3.9] | +0.4 [−3.1, 5.3] | +12.5 [2.3, 21.6] |
| DMC_ce.uniform vs .direct | +14.9 [9.3, 21.0] | +11.8 [3.3, 21.3] | +14.5 [10.0, 19.0] |

**Pre-registered criteria (`PROTOCOL.md`)**

| # | Criterion | Result |
|---|---|---|
| 1 | Fine-tuning survives calibration | S6 recipe: not established. `FT_hi`: yes on dev and SUN. |
| 2 | DMC_W beats CLS and cal by ≥3% | **Fail** |
| 3 | Weighting helps by ≥1% | **Fail** |
| 4 | Transfer | **Fail** |
| 5 | GPU preparation | not triggered |

## Why the mechanism failed

- **The distributions were genuinely learned, so this is a valid negative.**
  - Mean entropy was 1.05–1.43 nats against 4.16 for uniform.
  - In-domain, the cell intervals are roughly calibrated: the `DMC_ce` head covers 49% of labelled pixels in its central 50% interval and 88% in its 90% interval.
  - Predicted SD tracks actual cell error with Spearman ρ ≈ 0.26.
  - Cross-entropy fell from 4.16 to about 1.2 (train) and 1.7–1.9 (`inner`).
  - This is unlike S6's near-uniform heads (3.0 vs 3.87 nats). Source: `results/uncertainty.json`.
- **Spatial correlation destroys the inverse-variance premise.**
  - The weighted consensus treats about 2,700–2,900 effective cells as independent, giving a nominal global log-scale SE of about 0.002.
  - The realized error is 0.04 on dev and 0.12 on SUN: **20–60× the nominal SE**.
  - The per-cell errors share an image-level bias, which is exactly the quantity being estimated. Averaging thousands of correlated local guesses can't remove a bias they all share.
- **Out of domain, the head is confidently wrong.** On SUN its 90% intervals cover only 58–75% of pixels, and its scale errors exceed the CLS pathway's. A head trained on 795 ARKit/AV2 frames learns family-specific metric priors. MoGe-2's CLS head was trained on 24 datasets.
- **Aggregation is not the issue; the source of metric evidence is.**
  - Consensus beats the head's own per-pixel output by 12–15%, because it inherits MoGe's relative geometry: aligned AbsRel is .062 vs .110.
  - But a local metric guess conditioned on frozen features carries less scale information than the global CLS token plus MoGe's pretraining.

## Methodology corrections (review items)

- **Default resolution.** The untouched model at 3,600 tokens is *worse* in-domain than at 1,728 or 1,200 (dev −11.3%). This is entirely metric scale: signed log −.077, with aligned error equal across token counts. Boundary F1 is best at 3,600 (.682 vs .635).
  - On SUN, 3,600 is neutral to slightly better (+2.1% [−0.7, 4.8]).
  - The S6 "pretrained L1728" baseline was therefore not a weak baseline in-domain. The default-resolution scale bias appears specific to the training families.
- **Calibration offsets are family-specific.** A global offset gains 11.6% in-domain but loses 9.1% on SUN. Any in-domain gain that a constant can capture is not evidence of a better model.
- **Training-seed variance** is now inside every interval. All FT/CLS seed SDs are ≤ 0.002.
- **Learning rates and objectives.**
  - New parameters used learning rates chosen on `inner` (DMC 3e−4/1e−3; S6 used a fixed 1e−4 with a 0.05 cross-entropy weight).
  - The full upstream objective was restored for `FT_lo`/`FT_hi`. With it, boundary F1 no longer drops (`FT_hi@3600` .685 vs .682 dev; .352 vs .351 SUN), unlike the S6 recipe.
  - The higher-learning-rate control matters: `FT_lo@3600` is indistinguishable from calibration (−1.6% [−9.3, 5.6]); `FT_hi@3600` is not.
- **Bin coverage.** No ground truth fell below 0.1 m. 199 AV2 LiDAR pixels exceeded 200 m out of 8.6 M dev pixels; they were clamped to the end bin.
- **Weight clipping and hard regions.** Weights were capped at 10× the per-image median; no NaNs or empty-cell images occurred. Every arm is scored on every common-mask pixel, so down-weighting a region cannot improve a score by hiding it. Weights come only from the cross-entropy-trained distribution.

## Novelty review (targeted)

- **FoundationGeo** (arXiv 2607.11588, ECCV 2026) predicts a *pixel-wise* scale field plus a ray-direction correction on top of an affine-invariant point map. Their ablation shows spatial fields beat a MoGe-2-style global scale (avg AbsRel 19.3 vs 20.1). DMC goes the opposite way: dense evidence collapsed to *one* global scale.
- **MetricAnything** (arXiv 2601.22054) is about data. It scales metric pretraining with prompt-conditioned pseudo-labels, uses a distance-balanced log-depth loss, and fine-tunes a MoGe-2 student. It is not an aggregation method.
- **ZoeDepth and AdaBins** predict per-pixel distributions over metric depth bins (metric bins with attractors; adaptive bins) and read out per-pixel depth. Our `DMC_ce.direct` is this family, and it was the worst arm.
- **Confidence-weighted scale recovery** is established:
  - Least-squares or median alignment of relative depth to metric anchors (VI-Depth; Marsal et al.).
  - UniMetric (arXiv 2610.16945): weighted interval scale recovery.
  - PTC-Depth (arXiv 2604.01791): per-pixel scale field with variances and Kalman updates.
  - Aligning a relative model to a metric model's prediction by median ratio is routine practice, and it is exactly `uniform` consensus.
- **What would have been specific to DMC** is training a categorical metric head *through* a variance-weighted global consensus into a frozen affine-invariant map, with the weights coming from the same distribution. That is a thin delta, and the experiment shows it doesn't work here. No novelty is claimed for inverse-variance weighting.

## Limitations

- All learning was on frozen-encoder caches without augmentation, with 795 training frames from two families. A DMC head trained on MoGe-2's full 24-dataset mixture might behave differently. That would be a different, large experiment, and nothing here motivates it.
- SUN is indoor only. No accessible outdoor family is unseen and unexposed: nuScenes requires registration, and KITTI/DDAD/DIODE are exposed diagnostic sets. The SUN V6 dev bucket was used before by V6.
- `FT_*` were trained at 1,728 tokens because of the 16 GB memory limit, with the encoder frozen. Upstream trains the whole model with mixed token counts.
- Intervals are not multiplicity-adjusted. Scene grouping for SUN is a session proxy.
- **The `FT_hi` gains are ordinary fine-tuning.** They are useful as a baseline for any future method but are not a research contribution. They are in-domain except for the modest +5.2% on SUN.

## Reproduction

Run from the repository root with the repo `.venv`. Each command must finish successfully before the next:
1. `python -m research_reset.architecture_v1.s7.assets weights`
2. `python -m research_reset.architecture_v1.s7.cohort fetch` (then `manifest`; it must reproduce `frames.jsonl`)
3. `python -m research_reset.architecture_v1.s7.cache run 3600 1728 1200`
4. `python -m research_reset.architecture_v1.s7.cache compact`
5. `python -m research_reset.architecture_v1.s7.cache parity`
6. `python -m research_reset.architecture_v1.s7.fit aux`
7. `python -m research_reset.architecture_v1.s7.fit calibrate`
8. `python -m research_reset.architecture_v1.s7.fit cls select`, then `cls final`
9. `python -m research_reset.architecture_v1.s7.fit dmc select {W,U,ce}`
10. Run `research_reset/architecture_v1/s7/chain.sh`: DMC finals, 9 FT runs, `score`, `calib`.

Then run the tests: `python -m pytest research_reset/architecture_v1/s7/test_s7.py` (13 tests).

**Compute.** About 1 h 40 min for encoder caching (some of it with the machine throttled), about 1 h 50 min for DMC selection and about 1 h 30 min for the DMC finals. FT runs took 5 min each for `FT_s6` and 39–55 min each for `FT_lo`/`FT_hi`, including evaluation. Peak sampled MPS memory was 13.1 GB during the 3,600-token backprop probe only; training stayed at or below about 6.6 GB.

**Storage and downloads.**
- Downloads: 3.83 GB of the 6 GB cap (ledger `DepthModelMax_Research/.scratch/research_reset_s7/downloads.jsonl`).
- Scratch: peak 21.1 GB of the 25 GB cap. Encoder feature caches (13.8 GB) were removed after scoring; 6.2 GB is retained for re-scoring (`storage.json`).
- No remote compute, no push, no locked partitions.
- Environment changes, as authorized: scipy, pytest, huggingface_hub, pandas and pyarrow in the repo `.venv`.
