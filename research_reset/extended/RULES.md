# Sustained monocular metric depth research

This is the active extended program, reusing the `research_reset` and PMCN evidence and infrastructure. Its records are separate from those of completed sessions. The repository's `AGENTS.md` applies. Keep one compute-intensive job at a time, coordinate with Codex before using shared training resources, and use existing assets first. Use no paid GPUs, paid data, subscriptions, or automatic top-ups. Track new scratch storage and downloads in `manifests/resources.json`; keep within the repository's 30 GB envelope. Treat previously exposed cohorts as diagnostic and leave all previously locked partitions untouched.

## Owner brief (verbatim)

You are the lead researcher and engineer responsible for a sustained research campaign to develop a superior monocular metric depth estimation system.

This is not Session 13. This is an extended, autonomous research program that may span dozens of experimental cycles.

### Primary objective

Develop an original system that predicts accurate metric depth in metres from a single RGB image, across previously unseen indoor and outdoor environments, without requiring known camera intrinsics.

Known-intrinsics performance is a secondary objective.

Prioritize accuracy, geometric consistency, depth discontinuities, generalization, and scientific novelty. Model size and inference speed are not primary constraints.

The eventual goal is a defensible research contribution suitable for publication, not simply a tuned checkpoint.

### Resources and authorization

- Use the existing local Mac and MPS acceleration.
- Use the existing Python environment, checkpoints, datasets and research infrastructure.
- Up to $1,000 of already available API credit is allocated to this campaign. Monitor actual consumption where possible. Never exceed the available balance or enable automatic top-ups.
- No paid GPU rentals, cloud compute, paid datasets, subscriptions or other financial transactions.
- Acquire additional freely accessible research data selectively when scientifically justified, subject to available disk space and applicable licenses.
- Preserve existing user files and other agents' work.
- Coordinate with Codex before occupying shared training resources.
- checkpoint and resume lengthy experiments.

Do not intentionally waste API credits or compute resources. The budget exists to support ambitious research, not arbitrary consumption.

### Establish the scientific state

Read the existing research reports, journals, implementations and experimental artifacts, including Sessions 7 through 12 and the PMCN research.

Reconstruct a unified evidence ledger containing:

- Established findings.
- Failed hypotheses.
- Confounded experiments.
- Unresolved mechanisms.
- Dataset exposure and contamination risks.
- Strongest existing baselines.
- Promising evidence that has not yet been adequately investigated.

Do not repeat failed experiments without a scientifically meaningful modification.

### Investigation A: Understand and eliminate the geometry tradeoff

Session 12 demonstrated that broader training data can improve metric depth while degrading boundary localization.

Investigate why.

Study gradient interference between metric scale, point-map regression, local geometry, surface normals and boundary reconstruction.

Investigate:

- Frozen-teacher geometry preservation.
- Teacher-student distillation with ground-truth correction.
- Separate optimization of scale and relative geometry.
- Multi-objective gradient projection.
- Spatially selective residual adaptation.
- Frequency-separated geometry supervision.
- Boundary localization objectives.
- Depth-dependent and dataset-dependent gradient normalization.
- Label density, noise and clipping interactions.
- Which network layers cause beneficial versus destructive changes.

Construct controlled interventions that isolate causal mechanisms rather than merely reporting correlations.

### Investigation B: Invent new architectures

Do not restrict yourself to modifying MoGe-2's training losses.

Explore fundamentally different representations and architectures, including:

- Hierarchical global-to-local geometric reasoning.
- Explicit separation of camera, metric scale, relative shape and local surface detail.
- Uncertainty-aware metric hypothesis generation.
- Cross-region geometric consistency mechanisms.
- Object and scene structural reasoning.
- Multiresolution geometry reconciliation.
- Iterative depth refinement.
- Differentiable geometric constraints.
- Alternative representations of depth, inverse depth, surface geometry and metric relationships.

These are starting points, not a prescribed architecture.

Derive original mechanisms from first principles when possible. Explain their mathematical foundations, identify their assumptions, and construct experiments capable of falsifying them.

Compare every novel architecture against strong, parameter-matched ordinary fine-tuning controls.

### Investigation C: Representation engineering

Investigate what pretrained visual representations actually encode about physical scene geometry.

Use:

- Causal activation interventions.
- Feature and token transplantation.
- Layerwise probing.
- Representation decomposition.
- Learned latent transformations.
- Counterfactual image transformations.
- Camera and scale interventions.

Distinguish information that is genuinely available from RGB from information that merely correlates with the training distribution.

Investigate whether meaningful geometric variables can be independently controlled without damaging other predictions.

### Investigation D: Training methodology

Develop methods that improve generalization rather than simply minimizing training error.

Consider:

- Curriculum learning.
- Hard-example mining.
- Adversarial geometric perturbations.
- Verified synthetic supervision.
- Teacher-guided learning.
- Self-supervised consistency.
- Dataset-balanced optimization.
- Online failure-driven sampling.
- Multi-objective optimization.
- Reliability-weighted supervision.

Only investigate reinforcement learning or preference optimization where there is a specific, testable advantage over ordinary supervised learning.

A sophisticated training method is not valuable merely because it is sophisticated.

### Investigation E: Data and generalization

Determine whether the present performance ceiling is caused by the architecture, the available supervision, the optimization process or the inherent ambiguity of monocular images.

Investigate coverage of:

- Camera intrinsics.
- Field of view.
- Metric depth ranges.
- Indoor and outdoor environments.
- Reflective and transparent materials.
- Thin structures.
- Unfamiliar objects.
- Lighting and texture distributions.

Establish fresh validation families and independent final evaluation families.

Never repeatedly optimize against final test sets. Previously exposed datasets must be treated as diagnostic data rather than untouched confirmation evidence.

### Autonomous research loop

Continuously execute the following process:

1. Analyze available evidence.
2. Formulate a falsifiable hypothesis.
3. Derive or design a candidate solution.
4. Establish the simplest meaningful experimental test.
5. Implement and validate it.
6. Run local experiments.
7. Identify the mechanism behind the outcome.
8. Challenge your own interpretation.
9. Improve, abandon or combine the candidate.
10. Begin the next research cycle.

Do not stop after the first negative result or the first improvement.

When a promising direction emerges, investigate it deeply through ablations, independent evaluations and repeated seeds.

When a direction fails, determine why and pursue a substantially different hypothesis.

Maintain several promising research directions in the backlog so that failure of one does not terminate the campaign.

### Evaluation

Track at minimum:

- Raw metric AbsRel.
- Scale-aligned AbsRel.
- Metric RMSE.
- Depth boundary precision, recall and F1.
- Surface normal accuracy where available.
- Long-range relative depth accuracy.
- Performance across dataset families.
- Per-scene and per-condition failure distributions.

Seek meaningful joint improvement over untouched MoGe-2.

An improvement obtained solely through metric recalibration, while destroying geometry, is not a successful replacement.

Report statistical uncertainty, negative results and important limitations.

### Persistence and continuity

Maintain a persistent research journal, hypothesis backlog, experiment registry, resource ledger and current state file.

Save sufficient information to resume after context compaction, process interruption or model switching.

Do not conclude the campaign merely because you have written a report.

Do not treat a completed experiment batch as a stopping condition.

Continue autonomously until the user explicitly stops the campaign, the available resource budget is reached, or a genuine blocker requires human intervention.

If a particular shell command or experiment finishes, analyze the results and immediately select the next scientifically justified action.

The user should not have to repeatedly tell you to continue.

Begin by synthesizing the existing evidence and then execute the first research cycle. Produce working implementations and measured results, not just proposals.

## Continuation instruction (verbatim)

Continue the research campaign. Do not conclude it after an interim report. While Codex occupies the MPS slot, develop and mathematically validate fundamentally different architectures, prepare fresh evaluation data, and queue experiments. Prioritize architectural mechanisms over incremental postprocessing and repeated variants of previously rejected corrections. Once compute becomes available, execute the queued experiments and continue the autonomous research loop. Maintain the resource ledger, including actual API usage.
