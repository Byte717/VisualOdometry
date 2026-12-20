# Session 7 — Independent Review Remediation and Dense Metric Consensus

Verbatim campaign prompt (saved before substantial work), followed by owner authorizations.

---

Read the independent Opus review of Sessions 1–6, the architecture report, and the relevant source code.

The independent verdict is D: abandon the existing encoder-fusion publication path and do not execute s6/gpu_short.json.

We will conduct one focused investigation of the proposed dense metric consensus architecture. Do not begin another open-ended research campaign.

## 1. Environment

The repository has migrated to another Mac.

Verify the current commit, environment and available artifacts. Model weights, datasets and caches may be absent.

Prefer transferring existing checkpoints from the original Mac rather than downloading them again. Report missing assets and request authorization before significant downloads.

All work remains local. No GPU rental, remote computation or Git pushes.

## 2. Correct the experimental methodology

Address the independent review's findings:

- Evaluate the untouched MoGe-2 ViT-L at its default 3,600-token resolution, alongside lower-resolution controls.
- Separate checkpoint training exposure from scene separation.
- Include training-seed variability in uncertainty estimates.
- Use appropriate learning rates for newly initialized parameters.
- Restore the complete published upstream training objectives where applicable.
- Evaluate ordinary fine-tuning and higher-learning-rate controls.
- Include calibration-only baselines.
- Measure raw metric depth, log-scale error, aligned geometry and boundary accuracy.

Do not claim generalization from ARKitScenes or Argoverse training-fold imagery.

## 3. Investigate dense metric consensus

Implement the architecture proposed by Opus.

Predict per-pixel distributions over log metric depth, alongside the pretrained relative geometry representation.

For each valid pixel:

    local_log_scale = expected_log_depth - log(relative_depth)

Aggregate:

    weight = 1 / (predicted_variance + epsilon)

    global_log_scale = sum(weight * local_log_scale) / sum(weight)

    metric_depth = exp(global_log_scale) * relative_depth

Investigate numerical stability, depth-bin coverage, uncertainty calibration, weight clipping and the effects of correlated spatial predictions.

Do not allow the uncertainty predictor to obtain artificially favorable results by suppressing difficult regions.

Train the probability head sufficiently to establish whether meaningful distributions are learned. The nearly uniform distributions from Session 6 are unacceptable evidence for or against this mechanism.

## 4. Required controls

Compare:

- Untouched MoGe-2 at default resolution.
- Ordinary fine-tuning.
- Ordinary CLS scale-head training.
- Global calibration-only offset.
- Per-family calibration offset as a diagnostic, not an RGB-only generalization result.
- Direct probabilistic depth prediction.
- Uniform-weight dense scale consensus.
- Variance-weighted dense scale consensus.

Determine whether spatial aggregation improves results and whether uncertainty weighting contributes anything beyond the distribution mean.

Use at least three seeds for decisive lightweight comparisons.

## 5. Evaluation

Use the frozen S6 manifest for reproducing historical findings only.

Where available, use independent dataset families with documented checkpoint exposure for evaluating generalization. Keep all historical locked partitions untouched.

Measure:

- Raw AbsRel.
- Absolute and signed log-scale error.
- Scale-aligned geometry error.
- Boundary accuracy.
- Training-seed variation.
- Uncertainty versus actual prediction error.

Do not conduct dozens of experiments on the same historical benchmark cohort.

## 6. Novelty

Perform a targeted review of:

- FoundationGeo.
- MetricAnything.
- ZoeDepth.
- AdaBins.
- Probabilistic metric depth estimation.
- Confidence-weighted spatial scale estimation.

Identify precisely what differs from existing approaches.

Do not claim novelty for inverse-variance weighting itself.

## 7. Decision

If dense metric consensus demonstrates a meaningful, reproducible advantage beyond ordinary fine-tuning, calibration and uniform aggregation, prepare the smallest controlled GPU experiment.

If it does not, reject the candidate or explicitly classify the evidence as inconclusive. Do not automatically create another family of scale-correction architectures.

Recalculate the proposed GPU budget. The independent review's 16-hour estimate is unmeasured and must not be treated as established.

Preserve ordered transport as an unvalidated secondary hypothesis.

Produce working code, tests, reproducible results and one SESSION7_REPORT.md.

Answer:

1. Did the earlier 10% fine-tuning gain survive the calibration controls?
2. Does dense consensus outperform the original CLS scale pathway?
3. Does uncertainty weighting improve over uniform aggregation?
4. Does the improvement transfer to independent data?
5. Is the contribution sufficiently distinctive?
6. Is GPU expenditure justified?

Do not initiate GPU training. Do not rewrite the established deployment infrastructure.

This is a focused decision experiment, not another exploratory research cycle.

---

## Owner authorizations (2026-12-20, in-session answers)

- Environment: install `scipy`, `pytest`, `huggingface_hub` into the repository's existing `.venv` (Python 3.14, torch 2.13, MPS). No other environment changes. The original shared environment does not exist on this Mac.
- Weights: download MoGe-2 ViT-L only (Hugging Face, SHA-256 checked against `research_reset/deploy/checksums.txt`).
- Data: (a) re-fetch the frozen S6 manifest; (b) about 1,000 additional ARKitScenes/AV2 training-fold frames from groups not used in S6 and not V6-locked; (c) about 300 SUN RGB-D non-NYU frames from V6 train/dev buckets by ranged reads. Hard caps: **6 GB downloaded in total**, **25 GB temporary disk**, recorded in a ledger.
- Hardware actually present: Apple M5, 16 GiB unified memory (not 32), ~300 GB free disk.
