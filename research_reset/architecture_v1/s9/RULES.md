# Session 9 campaign brief

# Objective

Develop a defensible single-image metric depth estimation architecture capable of outperforming contemporary foundation models and supporting a research paper.

Prioritize accuracy and cross-domain generalization. Model size, parameter count, inference latency, and eventual training cost are not architectural constraints.

# Research context

Read the current research state, architecture reports, Session 1–8 results, and relevant historical experiments in the repository.

Do not restart previously rejected research directions without substantive new evidence. In particular, avoid repeating global scale heads, naive feature fusion, dense consensus, or variations of previously unsuccessful approaches.

Session 8 identified spatially structured residual errors that survive nonlinear depth-only alignment. However, their predictability from RGB remains unproven.

# Autonomous research campaign

Work continuously through the following phases. Make experimental decisions independently based on measured results. Do not stop after each phase to request feedback.

## Phase 1: Establish reliable experimental infrastructure

- Audit available datasets, checkpoints, cached predictions, features, and previous experiments.
- Establish a reproducible evaluation pipeline.
- Resolve missing caches where economical.
- Identify fresh indoor and outdoor evaluation datasets without known training exposure.
- Standardize raw metric AbsRel, aligned AbsRel, RMSE, depth accuracy, boundary accuracy, and coverage.
- Prevent dataset leakage and preserve locked evaluation partitions.

## Phase 2: Identify remaining model weaknesses

Investigate where contemporary models fail, including:

- Global metric scale.
- Spatially inconsistent geometry.
- Depth-dependent nonlinear distortion.
- Incorrect relative depth between distant image regions.
- Camera intrinsic sensitivity.
- Indoor versus outdoor generalization.
- Object boundaries and fine geometric details.
- Resolution-dependent behavior.

Quantify the relative importance of these failure modes.

Use oracle experiments, controlled perturbations, and comparisons between existing foundation models. Distinguish errors that are theoretically correctable from errors that are actually predictable from model inputs.

## Phase 3: Determine learnability

Investigate whether identified errors can be predicted using:

- RGB image information.
- Intermediate transformer features.
- Global and local context.
- Existing geometric representations.
- Disagreement between foundation models.
- Multiscale representations.

Use inexpensive supervised probes and lightweight experimental models where appropriate.

Evaluate on scene-disjoint and dataset-disjoint partitions. Compare against appropriate constant, depth-only, and direct prediction controls.

Avoid interpreting within-dataset improvements as evidence of generalization.

## Phase 4: Develop architectural hypotheses

Based on measured evidence, propose multiple genuinely distinct architectural approaches.

Consider modifying existing foundation model architectures, combining complementary model components, improving geometric representations, changing training objectives, and developing better supervision pipelines.

Do not restrict the search to small correction heads.

Investigate the data and supervision strategies used by leading depth estimation papers. Where practical, adopt their proven approaches rather than introducing unnecessary experimental variables.

Evaluate novelty against prior research.

Reject candidates that lack a clear mechanism, meaningful empirical support, or a plausible advantage over ordinary fine-tuning.

## Phase 5: Experimental screening

Implement and evaluate the most promising candidates using affordable local experiments.

Use frozen backbones, cached features, reduced training subsets, or smaller proxy models when appropriate.

These experiments are screening mechanisms, not requirements for the final architecture to be lightweight.

Compare candidates against:

- Unmodified pretrained models.
- Ordinary fine-tuning.
- Matched-capacity direct prediction networks.
- Strong existing model combinations.
- Relevant previously tested architectures.

Perform ablations to isolate the source of any improvement.

If a candidate fails, investigate why and continue with the next plausible direction rather than immediately ending the campaign.

## Phase 6: Final training recommendation

Identify the strongest evidence-backed candidate, if one exists.

Design a complete large-scale GPU training campaign covering:

- Architecture and initialization.
- Training datasets and sampling.
- Training objectives.
- Training stages.
- Baselines and ablations.
- Estimated GPU memory, training time, storage, and cost.
- Evaluation protocol.
- Expected improvements grounded in experimental measurements.
- Potential paper contributions and limitations.

Do not launch paid GPU training without approval.

# Operating constraints

- All immediate experiments must run on the current Mac.
- Prioritize existing datasets, weights, and cached features.
- Minimize model usage by spending more time executing experiments and less time producing intermediate analysis.
- Avoid unnecessary downloads and redundant computation.
- Maintain reproducible scripts, configurations, experiment logs, and checkpoints.
- Do not fabricate results or confuse oracle performance with achievable model performance.
- Stop and request approval only for significant downloads, paid compute, destructive operations, or genuinely blocking issues.

# Autonomous decision-making

You are responsible for driving the research forward, not merely completing a fixed checklist.

If an experiment produces unexpected results, design and execute the appropriate follow-up experiments yourself.

If a hypothesis fails, investigate alternative hypotheses.

If the evidence contradicts the current research direction, change direction.

Continue until you have either:

1. A compelling, empirically supported architecture and a justified GPU training recommendation; or
2. A comprehensive experimental explanation of why the investigated directions are insufficient, alongside the strongest remaining research opportunities.

Do not stop merely because one candidate fails.

# Deliverables

Maintain a persistent research journal and update the repository's current state throughout the campaign so that another agent can resume without repeating work.

Produce one comprehensive final report containing measured results, graphs, architecture diagrams, ablations, failed experiments, literature comparisons, and a clear recommendation regarding large-scale training.

Be scientifically critical. The objective is not to manufacture a positive result, but to find a genuinely competitive research contribution.
