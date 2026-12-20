# Session 5: Foundation Model Architecture Development

Resume from commits 38f0bba and 1d2bf3d. Read research_reset/CURRENT_STATE.md, FINAL_RECOMMENDATION.md and relevant historical reports.

## Objective

Develop actual architectural improvements to contemporary single-image monocular metric depth models. Accuracy and cross-domain generalization are the priorities. Model size and inference speed are not constraints.

The training infrastructure already exists. Do not rewrite it or conduct another residual-analysis campaign.

## Candidates

Investigate and implement at least two viable architectures:

**A. MoGe-2 + Depth Anything 3:** Combine internal pretrained geometric representations through spatially aligned feature fusion. Feed the fused features into geometry and metric-scale prediction pathways. Investigate concatenation, gated residual fusion and cross-attention.

**B. MoGe-2 + Depth Pro:** Combine global scene geometry with genuinely distinct high-resolution local representations. Investigate multiscale geometric fusion and boundary-aware decoding.

**C. MetricAnything or MoGe-2 with an improved decoder:** Investigate joint metric depth, point maps, inverse depth and probabilistic depth representations. Consider the repository's original mathematical formulation if justified.

Explore better alternatives if discovered.

## Research requirements

- Review actual source code, training recipes and relevant papers.
- Investigate MetaDepth, HyDen-MoGeV2, FuseDepth and other overlapping work.
- Establish what complementary information each pretrained model provides.
- Identify a specific, falsifiable architectural contribution.
- Preserve pretrained initialization wherever possible.
- Primary inference must require only one RGB image, without external camera intrinsics.
- Do not claim novelty without investigating prior work.

## Implementation

Create research_reset/architecture_v1/.

Reuse existing training, data and deployment infrastructure.

Implement working pretrained architectures, not placeholder modules. Support frozen encoders, cached features, trainable fusion, selective unfreezing and gradient checkpointing.

Validate actual checkpoint compatibility, tensor shapes, gradients, numerical stability, initialization parity, memory and parameter counts.

Conduct bounded local learning experiments where feasible. Use fresh development scenes rather than repeatedly optimizing against the historical 191-image cohort.

Do not access locked or contaminated evaluation data.

## Experimental controls

Prepare comparisons against:

- Untouched pretrained models.
- Ordinary fine-tuning.
- Parameter-matched controls.
- Equal-compute controls.
- Fixed prediction ensembles.
- Simple feature concatenation.
- Proposed fusion and its ablations.

Distinguish architectural improvements from additional parameters, stronger initialization or additional training.

## GPU screening plan

Prepare a staged, affordable architecture comparison using the established MoGe-2 data methodology and deployment infrastructure.

Start with short learning-curve comparisons, then extend promising candidates. Include multiple seeds and independent development data.

Target meaningful improvements in raw metric AbsRel, geometry, boundary accuracy and indoor/outdoor generalization.

Aim for 10–20% relative error reduction, while recognizing that a reproducible 5% improvement is valuable. These are targets, not forecasts.

Do not execute remote training.

## Constraints

All work remains local. No cloud provisioning, remote GPUs, Git pushes, large downloads or shared environment modifications. Request authorization for additional weights or datasets.

Do not repeat V6-style scale regressors, camera audits or dozens of tiny residual experiments. Zoom consistency remains an optional secondary candidate.

Do not reject general architectural hypotheses solely because a small frozen-feature experiment fails. Likewise, passing software tests does not establish improved accuracy.

Keep context and tool outputs compact. Read large files selectively, maintain a concise progress summary on disk, and avoid loading entire historical reports into context unnecessarily.

## Deliverables

Produce working source code, tests, configurations and one principal ARCHITECTURE_REPORT.md containing:

- Architectures implemented.
- Diagrams and tensor operations.
- Scientific motivation and novelty.
- Measured local results.
- Negative findings.
- Required controls.
- Recommended GPU screening experiment.
- Compute requirements and remaining blockers.

Conclude with:

A. No credible architecture identified.
B. Credible architecture ready for controlled GPU screening.
C. Demonstrated improvement sufficient for larger-scale training.

Do not select C without controlled accuracy evidence.

The objective is to build a better model, not produce another extensive diagnostic research report. Begin immediately.
