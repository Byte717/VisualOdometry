# research_reset — campaign rules

Campaign id: `research_reset_20261218`. Started 2026-12-18 on the owner's MacBook (Apple M5, 32 GB).
Repository HEAD at start: `3f57a57865f08310461dd482f8d5da8d073d5ce4` (plus one pre-existing uncommitted test edit in `depthModelMax/v6/mv/tests/test_av2_eth3d.py`, not ours, preserved).

Scratch root (campaign-owned, disposable): `DepthModelMax_Research/.scratch/research_reset_20261218/`.

## Operating constraints applied in this session (derived from AGENTS.md and the prompt below)
- Local research, implementation and screening only. No cloud, remote GPU, paid API, or training service.
- **No new dataset or checkpoint downloads** (prompt §10: explicit approval required; previous authorisations are not assumed valid). Small source/document retrieval (papers, repository source files) is allowed.
- Locked partitions (V6 `confirm`/`final`, V5 reserved/final sets used for selection) are never read. The V5 macOS 200-image cohort (exposed public benchmarks: NYU, KITTI, ETH3D, DIODE indoor/outdoor) is diagnostic-only data (AGENTS.md §10).
- Historical Lambda results, reproduced results and new MacBook measurements are kept separate.
- Historical V2–V7 code and evidence are read-only.
- One compute-heavy job at a time, with explicit step/time limits.

---

## Full campaign prompt (verbatim)

# MASTER RESEARCH PROMPT — MONOCULAR METRIC DEPTH ESTIMATION: RESEARCH RESET

## 1. Mission

You are acting as a senior machine learning research scientist and engineer specializing in computer vision, monocular metric depth estimation, vision transformers, and geometric learning.

We are resetting the research direction of the existing VisualOdometry project. Despite the repository name, the research scope is exclusively single-image monocular metric depth estimation, with particular emphasis on accuracy and generalization across indoor and outdoor environments.

The ultimate objective is to produce a novel, experimentally defensible improvement over contemporary foundation depth models, conduct substantial GPU training after explicit approval, and publish a research paper.

We do not require a revolutionary architecture. A relatively small architectural modification that consistently improves a strong existing model is entirely acceptable. However, pursue the largest improvement that can reasonably be achieved.

Do not become attached to any particular architecture, including those previously developed in this repository. Let the evidence determine the research direction.

This session is for local research, implementation, and experimental screening only.

---

## 2. Recover all previous research context

Before making architectural decisions, thoroughly inspect the existing repository, previous experiments, checkpoints, research reports, experimental manifests, and implementation history.

Locate and read, wherever available:

- CURRENT_STATE.md
- V6_DEVELOPMENT_REPORT.md
- V6_GENERALIZATION_REPORT.md
- V6_PHYSICAL_EVIDENCE_REPORT.md
- V6_INDEPENDENT_STRATEGIC_REVIEW.md
- RESEARCH_JOURNAL.md
- NEXT_EXPERIMENTS.md
- SESSION2_RULES.md
- Existing preregistration documents
- Metric evidence review reports
- V7 implementations and reports, if present
- Dataset manifests and cached foundation model predictions
- Previous architecture implementations
- Existing Git history and uncommitted changes

Search recursively because these files may exist in nested experimental directories.

Reconstruct the research history, including:

1. Original distance-conditioned probability architecture.
2. Subsequent architecture revisions.
3. Foundation-model integration.
4. Learned metric-scale correction experiments.
5. Oracle scale-correction experiments.
6. Cross-domain generalization failures.
7. Ensemble results.
8. Camera calibration experiments.
9. External physical metric evidence experiments.
10. Remaining unresolved research questions.

Distinguish experimentally verified findings from hypotheses, incomplete experiments, and speculation.

The known historical findings include:

- Learned metric correction heads frequently improved training-domain performance but failed on unseen dataset families.
- Previous V6 development generalization gates failed for all tested foundation models.
- Large oracle improvements indicate that absolute metric scale is an important remaining source of error.
- Camera-based and external object-size-based approaches did not pass their experimental gates.
- A fixed geometric-mean ensemble of ViT-L and FoundationGeo achieved a previously reported composite AbsRel of approximately 0.0959.
- Previous confirmation and final partitions were intentionally left untouched.

Verify these findings against the actual repository rather than blindly trusting this summary.

Do not continue V6 or V7 merely because substantial work has already been invested in them.

Preserve all previous research and experimental artifacts.

---

## 3. Research philosophy

The new research methodology is:

1. Adopt established data methodologies from successful contemporary depth-estimation papers.
2. Identify architectural weaknesses and opportunities in existing foundation models.
3. Design multiple candidate improvements.
4. Evaluate their feasibility and preliminary effectiveness locally.
5. Select the strongest candidate using evidence.
6. Prepare a larger-scale training campaign.
7. Request explicit approval before executing that campaign.
8. Produce a research paper based on reproducible results.

We want to minimize the number of uncontrolled experimental variables.

Do not simultaneously invent a new dataset pipeline, a new backbone, a new decoder, a new loss function, and a new training schedule.

Start from established methods and introduce controlled modifications.

---

## 4. Literature and implementation review

Perform a thorough technical review of the following models, plus any newer relevant architectures that can be verified through primary research sources:

- Depth Anything V2
- Depth Anything 3, particularly its monocular metric model
- Metric3D V2
- UniDepth and UniDepth V2
- Depth Pro
- MoGe and MoGe-2
- FoundationGeo
- MetricAnything
- DINOv2 and DINOv3
- AdaBins
- ZoeDepth
- Relevant recent feature-fusion, depth-distillation, and geometric-learning papers

Use original papers, official repositories, released configurations, and primary implementation sources wherever possible.

Do not rely exclusively on abstracts or AI-generated paper summaries.

For each relevant model, investigate:

### Architecture

- Encoder architecture and pretrained initialization.
- Image resolution and patch size.
- Intermediate feature tensor dimensions.
- Features extracted from each transformer layer.
- Decoder architecture.
- Skip connections and feature-fusion operations.
- Attention mechanisms.
- Relative versus metric depth representations.
- Camera-intrinsic representations.
- Global scene reasoning.
- Local spatial reasoning.
- Scale prediction.
- Surface-normal prediction.
- Uncertainty estimation.
- Parameter count.
- Computational complexity.
- Memory requirements.

### Training methodology

- Training datasets.
- Dataset composition and sampling ratios.
- Synthetic versus real supervision.
- Pseudo-label generation.
- Quality filtering.
- Depth validity masks.
- Image augmentation.
- Camera-intrinsic transformations.
- Loss functions and their weighting.
- Optimizer and learning-rate schedules.
- Frozen versus trainable components.
- Training stages.
- Training resolution.
- Hardware and compute requirements, when disclosed.

### Experimental evidence

- Benchmark performance.
- Cross-domain generalization.
- Known failure cases.
- Ablation studies.
- Limitations acknowledged by the authors.
- Which architectural components actually contribute to improvement.

Create a comprehensive comparison matrix.

Identify promising ideas from different architectures that could be combined without requiring full foundation-model pretraining.

Explicitly distinguish:

- Ideas that have already been published.
- Straightforward engineering adaptations.
- Potentially novel research contributions.
- Ideas whose novelty remains uncertain.

Do not claim that an idea has never been attempted merely because it was not found in a limited literature search.

---

## 5. Data methodology: inherit established practices

We do not want dataset design to become another experimental variable.

Investigate the training-data methodology used by FoundationGeo, MetricAnything, MoGe-2, Depth Anything, Metric3D, and other relevant successful models.

Consider datasets including:

- Hypersim
- IRS
- ARKitScenes
- Taskonomy
- ScanNet++
- Argoverse 2
- Waymo
- MatrixCity
- MidAir
- TartanAir
- MVS-Synth
- UrbanSyn
- BlendedMVS
- MegaDepth
- NYU Depth V2
- KITTI
- DIODE

Determine which datasets are appropriate for training and which are appropriate for independent evaluation.

Do not automatically download these datasets.

Instead:

1. Inventory all locally available datasets and cached data.
2. Determine their actual size and coverage.
3. Identify what can be reused.
4. Investigate dataset access, licensing, and storage requirements.
5. Produce a proposed training dataset manifest.
6. Develop a standardized data interface.
7. Implement lightweight validation of the interface using existing local data.

The unified interface should support:

- RGB image.
- Metric depth.
- Validity mask.
- Camera intrinsics when available.
- Depth convention and units.
- Dataset identifier.
- Scene identifier.
- Camera identifier when available.
- Ground-truth quality metadata.
- Source and split provenance.

Correctly handle the distinction between optical-axis depth and Euclidean distance from the camera.

Preserve the physical meaning of depth during image cropping, resizing, and camera-aware augmentation.

Avoid leakage between train and evaluation splits, especially neighboring frames from the same scene or trajectory.

Audit the published training data of every inherited checkpoint. An evaluation dataset used during foundation-model pretraining must not be described as strictly zero-shot at the dataset-family level.

The primary deployment task remains RGB-only inference. Camera metadata may be used during training, but known camera intrinsics must not silently become a required inference input.

Once established, the data methodology must remain fixed across controlled architecture experiments.

---

## 6. Diagnose contemporary foundation models

Before inventing an architecture, determine what existing models actually get wrong.

Use locally available checkpoints, cached features, cached predictions, and ground truth wherever possible.

Compare the following where resources permit:

- FoundationGeo.
- MetricAnything.
- Depth Anything 3 Metric.
- MoGe-2.
- UniDepth V2.
- Depth Pro.
- Metric3D V2.
- Existing ViT-B and ViT-L metric models.
- Previous fixed ensembles.

Do not download all these models simply to complete the table.

Investigate errors involving:

- Absolute metric scale.
- Relative geometric structure.
- Depth discontinuities.
- Fine objects and thin structures.
- Near versus far surfaces.
- Indoor versus outdoor environments.
- Unusual camera focal lengths.
- Object and scene semantics.
- Large textureless regions.
- Reflective and transparent surfaces where valid ground truth exists.

Calculate useful metrics where supported:

- AbsRel.
- SqRel.
- RMSE.
- Log RMSE.
- SILog.
- Delta-1, Delta-2, and Delta-3.
- Scale-aligned AbsRel.
- Per-image metric-scale error.
- Depth-boundary accuracy.
- Inference latency.
- Memory consumption.

Separate global scale error from residual relative geometry error.

Investigate whether the models have genuinely complementary strengths.

For example, determine whether one model predicts better scene scale while another predicts more accurate local geometry.

Measure the correlation of model errors rather than assuming that ensembling will help.

Oracle experiments may be performed on permitted development data to quantify potential improvement, but oracle information must never enter a deployable model.

---

## 7. Architecture brainstorming

Do not limit yourself to the following candidates. They are starting points for investigation, not predetermined solutions.

Develop at least four genuinely distinct architectural or learning-method candidates.

### Candidate A: Bidirectional global-local feature fusion

Investigate modifying a strong pretrained depth architecture so that global scene reasoning and local geometric reasoning interact before depth prediction.

Potential structure:

```text
                 RGB IMAGE
                     |
             PRETRAINED ENCODER
                     |
        +------------+------------+
        |                         |
  Local geometry features   Global scene features
        |                         |
        |<--- Feature exchange -->|
        |                         |
        +------------+------------+
                     |
              DEPTH DECODER
                     |
              METRIC DEPTH
```

Investigate:

- Cross-attention between intermediate features.
- Gated feature fusion.
- Residual feature refinement.
- Global context tokens.
- Spatially varying feature modulation.
- Multiscale bidirectional feature exchange.
- Efficient low-rank attention.
- Fusion at different decoder stages.

Determine whether an existing model already implements equivalent functionality.

Prefer lightweight modifications to a shared pretrained backbone over duplicating multiple full-size encoders.

A particularly interesting starting point is an identity-preserving residual module:

```text
F_modified = F_original + gate × refinement(F_original, context)
```

Initialize the module so that inserting it does not substantially alter the original pretrained model's predictions.

Ensure that initialization still allows meaningful gradient flow.

Determine whether the added module produces benefits beyond those obtained simply by adding more trainable parameters.

### Candidate B: Hierarchical metric geometry representation

Investigate combining global metric scale prediction with spatially varying metric refinement.

One possible representation is:

```text
Predicted depth = relative depth × exp(global + regional + local)
```

The regional and local terms should be constrained so they cannot arbitrarily distort relative geometry or duplicate the global component.

Investigate identifiability, appropriate normalization, regularization, and geometry preservation.

However, previous learned metric-correction failures make this direction relatively high risk.

Do not implement another standalone post-processing scale regressor without compelling new evidence.

Investigate whether joint feature learning inside the architecture addresses the previous failures.

### Candidate C: Complementary foundation-model distillation

Investigate whether different pretrained models can provide complementary learning signals.

For example:

```text
Teacher A: metric accuracy
Teacher B: relative geometry
Teacher C: boundary precision
Teacher D: uncertainty or geometric consistency

                  |
                  v

          Single student model
```

Rather than merely averaging teacher depth maps, investigate supervising different properties of the student's representation.

Possible approaches:

- Geometry-specific supervision.
- Teacher disagreement.
- Reliability-weighted distillation.
- Feature distillation.
- Surface-normal supervision.
- Boundary-aware distillation.
- Multi-resolution supervision.

Establish whether teacher specialization is supported by actual measurements.

The final student should ideally require only one backbone during inference.

Check whether teacher predictions introduce bias, supervision leakage, or circular evaluation.

### Candidate D: Cross-view metric geometry supervision

Investigate whether geometry learned from multiple calibrated observations can improve single-image metric depth estimation.

Multiple views, camera poses, or metric 3D information may be available during training.

Inference must still require only one RGB image.

Investigate:

- Cross-view feature consistency.
- Metric reconstruction supervision.
- View-invariant scene representations.
- Geometric consistency losses.
- Distillation from multi-view foundation models.

Explicitly identify where metric information originates. Multiple views alone do not necessarily resolve absolute scale.

Determine whether this direction offers a sufficiently specific contribution beyond existing multi-view distillation research.

### Additional candidates

Independently propose alternative directions.

These could include:

- Modifying decoder skip connections.
- Better intermediate-layer feature selection.
- Geometry-conditioned attention.
- Improved depth representations.
- Learned multiscale decoding.
- Efficient adapters.
- Joint geometry and metric learning.
- Improved uncertainty-aware learning.
- Single-backbone feature specialization.
- Novel training objectives derived from measured failure cases.

Do not force the final proposal to resemble the original probability-based architecture.

If the original mathematical ideas can be incorporated naturally and experimentally justified, consider them. Otherwise, discard them.

---

## 8. Candidate selection

Evaluate each candidate based on:

1. Expected accuracy improvement.
2. Expected cross-domain generalization.
3. Experimental motivation.
4. Potential research novelty.
5. Similarity to existing published methods.
6. Implementation complexity.
7. Training compute requirements.
8. Inference compute requirements.
9. Compatibility with pretrained checkpoints.
10. Ability to conduct controlled ablations.
11. Ability to test locally.
12. Risk of repeating previous research failures.

Do not choose the most complicated architecture merely because it appears more innovative.

A single effective modification to a contemporary model is preferable to a complicated system with unclear experimental benefits.

Identify the two or three strongest candidates for implementation and local screening.

If the evidence favors a candidate not listed above, pursue it.

---

## 9. Implement local experimental prototypes

Create an isolated new research directory, preferably:

```text
research_reset/
```

Do not overwrite or destabilize the existing implementation.

The new code should be modular, configurable, and easy to integrate with the selected foundation architecture.

Implement lightweight prototypes of the strongest candidates.

Where practical, test the actual foundation-model integration rather than only testing abstract toy architectures.

Use existing cached features when appropriate, but explicitly document the limitations of frozen-feature experiments.

Each candidate should have a corresponding unmodified baseline and appropriate control experiments.

At minimum, compare:

```text
B0: Original pretrained architecture.

B1: Original architecture with ordinary fine-tuning.

B2: Parameter-matched architectural control.

C1: Proposed architectural modification.

C2: Proposed architectural modification with relevant ablation.
```

Use the same data, training schedule, optimizer, loss, preprocessing, and evaluation wherever possible.

Distinguish equal-step and equal-compute comparisons when a modification changes computational cost.

Do not compare a trained modified model solely against an untrained original model and attribute the entire improvement to architecture.

---

## 10. Local testing requirements

This session must not initiate large-scale training.

Use local computational resources responsibly.

If running on macOS, use the existing environment where applicable:

```bash
source /Users/Shared/Code/Globals/globalEnv/bin/activate
```

Avoid heavyweight local PyTorch workloads.

Prioritize:

- Static code analysis.
- Existing cached-feature experiments.
- Tensor-shape validation.
- Small forward passes.
- Small backward passes.
- Synthetic-data unit tests.
- Tiny real-data sanity checks.
- Numerical stability checks.
- Gradient-flow analysis.
- Parameter counting.
- Memory profiling.
- Small overfitting tests.
- Bounded development-data experiments.
- Lightweight frozen-feature comparisons.

Before conducting any nontrivial local training, estimate runtime and memory requirements.

Do not launch long jobs, create unattended background processes, or run multiple memory-intensive experiments simultaneously.

Do not use cloud resources, remote GPUs, paid APIs, or training services.

Do not download additional datasets or large checkpoints without explicit approval. Small source-code files and research documents may be retrieved when necessary, subject to existing repository permissions and download restrictions.

Do not assume that previously consumed download or experiment authorizations remain valid.

### Required implementation tests

Verify:

- Input and output tensor dimensions.
- Compatibility with pretrained weights.
- Preservation of initial baseline predictions where intended.
- Correct gradient propagation.
- Finite outputs and gradients.
- Mixed-precision compatibility where relevant.
- Correct valid-pixel masking.
- Positive depth predictions.
- Non-square image support.
- Stable behavior across supported image resolutions.
- Deterministic behavior under fixed seeds.
- Checkpoint saving and restoration.
- Correct train and evaluation modes.

Add automated tests.

If actual foundation-model integration cannot be tested locally, state this clearly. Passing synthetic tests is not evidence of improved depth accuracy.

---

## 11. Experimental rigor and approval criteria

The eventual research claim must survive independent evaluation.

Use previously exposed development data only for exploratory work.

Where feasible, construct fresh exploratory validation splits from permitted data, grouped by scene, trajectory, or dataset family.

Do not access or inspect the existing locked confirmation or final partitions.

Do not tune the architecture based on final test results.

When affordable, use three random seeds and report individual seed results.

Report:

- Per-dataset results.
- Per-family results.
- Dataset-balanced aggregate metrics.
- Per-image paired improvement.
- Scene-clustered uncertainty estimates.
- Worst-performing dataset.
- Regression cases.
- Parameter overhead.
- Inference overhead.
- Training overhead.

The eventual target is a consistent relative reduction in AbsRel compared with a strong, identically trained baseline.

Use the following provisional interpretation:

- Less than 2% improvement: weak evidence.
- 2–5% improvement: worth investigating.
- 5–10% improvement: promising.
- 10–15% improvement: strong.
- Greater than 15% improvement: excellent, but investigate confounding factors and robustness carefully.

These are decision guidelines, not automatic proof of statistical significance.

Do not extrapolate a small local experiment into a claim of state-of-the-art performance.

Do not reject a plausible architecture solely because an extremely small frozen-feature experiment fails to capture its intended end-to-end learning mechanism.

Explicitly distinguish implementation feasibility from accuracy validation.

---

## 12. Prepare a scalable training pipeline

For the strongest candidate, prepare a technically complete training plan.

Include:

- Selected pretrained checkpoint.
- Architecture modifications.
- Exact trainable components.
- Frozen components.
- Dataset manifest.
- Dataset sampling.
- Image resolution.
- Batch size.
- Gradient accumulation.
- Optimizer.
- Learning-rate schedule.
- Loss functions.
- Mixed precision.
- Gradient clipping.
- Checkpointing.
- Validation frequency.
- Resume functionality.
- Experiment tracking.
- Reproducible random seeds.
- Evaluation protocol.

Use published training recipes where feasible.

Do not invent arbitrary hyperparameters when established settings are available.

Investigate staged training:

```text
Stage 0: Reproduce pretrained baseline.

Stage 1: Train newly introduced modules.

Stage 2: Selectively unfreeze decoder components.

Stage 3: Fine-tune selected backbone layers if justified.

Stage 4: Evaluate cross-domain generalization.

Stage 5: Larger-scale training following explicit approval.
```

This staged structure is a suggestion. Modify it if the selected architecture requires a different approach.

Estimate:

- Total trainable parameters.
- Estimated GPU memory.
- Images processed per second.
- GPU hours.
- Storage requirements.
- Dataset download requirements.
- Estimated training cost.
- Cost of control experiments.
- Cost of ablations.

Where no real throughput measurement is available, provide ranges and clearly identify assumptions.

Do not execute cloud training.

---

## 13. Required deliverables

Produce the following documents within the new research directory:

```text
research_reset/
├── CURRENT_STATE.md
├── PREVIOUS_RESEARCH_REVIEW.md
├── LITERATURE_REVIEW.md
├── FOUNDATION_MODEL_COMPARISON.md
├── DATA_METHODOLOGY.md
├── DATASET_MANIFEST.json
├── FAILURE_MODE_ANALYSIS.md
├── ARCHITECTURE_CANDIDATES.md
├── NOVELTY_REVIEW.md
├── ARCHITECTURE_DECISION.md
├── LOCAL_EXPERIMENT_REPORT.md
├── EXPERIMENTAL_PROTOCOL.md
├── TRAINING_PLAN.md
├── COMPUTE_BUDGET.md
├── RESEARCH_JOURNAL.md
├── FINAL_RECOMMENDATION.md
├── configs/
├── models/
├── data/
├── experiments/
├── evaluation/
├── tests/
└── figures/
```

Adjust the directory organization if necessary, but preserve all required deliverables.

Generate actual technical diagrams and graphs wherever useful, preferably using Matplotlib, Mermaid, Graphviz, or another reproducible diagramming method.

Include:

- Existing architecture diagrams.
- Proposed architecture diagrams.
- Tensor-flow diagrams.
- Feature-fusion diagrams.
- Parameter comparison graphs.
- Error decomposition graphs.
- Model error correlation graphs.
- Experimental comparison graphs.
- Training loss curves, if available.
- Training compute estimates.

Every graph must clearly distinguish measured results from hypothetical or illustrative values.

The documentation must be understandable to an independent computer vision engineer who has never seen this project before.

Provide equations with clearly defined variables.

---

## 14. Final recommendation

At the end of the session, deliver a decision-oriented report answering:

1. What have we learned from the previous research?
2. Which contemporary foundation model should we build upon?
3. Why is that model the best starting point?
4. Which architectural modifications were investigated?
5. Which were actually implemented?
6. Which were successfully tested?
7. Which approaches were rejected and why?
8. What is the most promising remaining architecture?
9. What is its potentially novel contribution?
10. What existing research overlaps with it?
11. What experimental evidence supports it?
12. What evidence is still missing?
13. What datasets should we use?
14. How should we train it?
15. How expensive will training be?
16. What is the realistic potential for improvement?
17. What are the greatest technical risks?
18. Are we ready for a controlled GPU pilot?
19. Are we ready for large-scale training?
20. What exact experiment should happen next?

Use one of the following conclusions:

```text
A. NOT READY
More architectural research or local validation is necessary.

B. READY FOR CONTROLLED GPU PILOT
The implementation and experimental design are ready,
but substantial training is not yet justified.

C. READY FOR LARGE-SCALE TRAINING
Sufficient controlled experimental evidence demonstrates
that larger-scale training is justified.
```

Do not select C merely because the code runs.

If no candidate shows sufficient evidence of improvement, recommend against large-scale training.

A negative result is preferable to wasting the remaining compute budget.

---

## 15. Operating instructions

Work independently and thoroughly.

Do not stop after producing a literature review or a list of hypothetical architectures. Proceed to implementation and appropriate local testing wherever feasible.

Do not request approval for routine research, local code changes in the isolated research directory, or lightweight tests.

Investigate unexpected experimental outcomes rather than ignoring them.

Challenge your own architectural proposals.

Do not fabricate experimental results, citations, model capabilities, or training performance.

Do not modify historical experimental reports to make previous outcomes appear more favorable.

Do not access locked evaluation partitions.

Do not push code remotely.

Do not initiate paid or remote computation.

Maintain a research journal that records decisions, failed approaches, hypotheses, and experimental results.

The objective is not to produce the most impressive-sounding architecture. It is to identify the modification with the strongest evidence that it can improve contemporary monocular metric depth estimation.

Begin by auditing the existing repository and recovering the complete research context. Then proceed through the literature review, data methodology, architectural investigation, prototype implementation, and local experimental screening.

Stop at the compute authorization boundary with a complete recommendation for the next research session.

---

# Session 2 (2026-12-19) — prompt summary and binding constraints (verbatim headings, condensed body)

**RESEARCH RESET — SESSION 2.** Read the complete research_reset reports and current state before beginning. Avoid repeating the V4–V7 pattern of designing residual correction mechanisms around a small, heavily exposed cohort. Strategy unchanged: inherit established data methodology; improve a strong existing architecture; validate with controlled experiments; approve substantial training only when justified.

1. **Limited download authorization:** up to **7 GB cumulative** of public pretrained model weights for E020; local computation only. Download FoundationGeo-1.1 first, verify, implement/restore its adapter, run the preregistered audit. If FoundationGeo passes the existing stopping criterion, do not download the remaining models solely to complete E020; otherwise proceed sequentially within the allowance. Maintain a download/storage ledger; avoid duplicate checkpoints, redundant caches, unnecessary intermediates. **No dataset downloads, remote/paid computation, or substantial training.**
2. **Complete E020** with the preregistered protocol and thresholds. Verify: corresponding visible pixels; intrinsics transformed correctly under crop/resize; optical-axis depth vs Euclidean distance not conflated; known- and unknown-intrinsics reported separately; interpolation/input-resolution effects distinguished from camera effects; consistency improvements distinguished from accuracy improvements; locked scenes excluded before loading any sample. The nine exposed ETH3D images remain documented as contaminated. A positive E020 establishes a failure mode, not a solution, and does not authorize GPU training. If FoundationGeo substantially resolves the inconsistency, investigate its training methodology and deprioritize zoom-consistency research.
3. **Implement established training methodology (primary objective)**, MoGe-2 as reference: dataset adapters, published sampling weights, scene-aware sampling, camera-aware transforms, valid masks, metric/relative conventions, normal supervision where supported, original losses, original optimisation, mixed precision, gradient accumulation, selective freezing, checkpoint/resume, provenance and evaluation isolation, baseline vs modified configurations. Validate with local data and synthetic fixtures; state what is exactly reproducible and what needs unavailable data/dependencies/hardware; no claims of full reproduction from configs or smoke tests.
4. **Reopen architectural exploration** across MoGe-2, FoundationGeo, MetricAnything, DA3, UniDepthV2, Depth Pro, Metric3Dv2 at source/tensor level: A component transplantation; B geometry-aware decoding; C representation learning (do features hold geometric information decoders fail to use? no "another attention module"); D depth representations/heads (probability ideas only if mathematically justified); E independent proposals. For each: precise change, mechanism, prior work, overhead, pretrained compatibility, controls, local vs non-local testability.
5. **Avoid tiny-benchmark overfitting:** the 191-image cohort is for debugging/diagnostics/rejecting broken code, not architecture selection by repeated optimisation; frozen-feature failures are not definitive against end-to-end mechanisms; software correctness is not accuracy evidence.
6. **Implement up to three** strongest architectural modifications integrated into the foundation model, with fine-tuning and parameter-matched controls; prefer one informative experiment over many low-value runs; small-data runs only for a specific preregistered question.
7. **Redesign the GPU pilot** as staged (0 loader/trainer/hardware validation; 1 throughput/memory; 2 short paired runs; 3 intermediate dev evaluation; 4 extended training for promising candidates; 5 replication/ablations/large scale) with minimum viable compute per stage; consider smaller backbones, selective freezing, progressive unfreezing. Do not execute without authorization.
8. **Deliverables** (update research_reset, concise): E020 audit report; updated architecture investigation; updated novelty review; training pipeline implementation report; dataset preparation readiness report; prototypes + tests; updated staged pilot; storage/download ledger; updated CURRENT_STATE.md and FINAL_RECOMMENDATION.md. Remove disposable scratch after validation.
9. **Final decision:** which data methodology is actually implemented; which architecture to build on; which modifications merit realistic-scale testing and their evidence; what E020 established; what remains unknown; cheapest meaningful GPU experiment; exact authorization required next. Do not conclude by default that more residual analysis is needed.

---

# Session 3 (2026-12-19) — prompt summary and binding constraints (condensed)

**RESEARCH RESET — SESSION 3: TRAINING INFRASTRUCTURE VALIDATION.** Read FINAL_RECOMMENDATION, STAGED_PILOT, DATASET_READINESS, TRAINING_PIPELINE_REPORT, CURRENT_STATE. Established: no architectural modification has shown an accuracy gain; MoGe-2 is the reference architecture; the upstream training methodology is integrated; camera inconsistency exists across audited models; zoom consistency is a possible, unproven direction. **Primary objective: a fully functional, trustworthy training pipeline.** No further broad literature review, residual-analysis campaign or architecture brainstorming.

1. **Environment.** Determine hardware and compatibility; prefer existing RTX 4080/3090 for engineering validation if available and practical. If cloud hardware is needed, give exact hardware, cost and configuration BEFORE provisioning; cloud is NOT authorised. Validate accelerate, MoGe `pipeline` package, h5py, OpenEXR, pyarrow in an **isolated virtual environment**; do not modify shared environments.
2. **Real datasets.** Smallest practical real samples to validate the six adapters: Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy, Argoverse 2. Verify access and licensing BEFORE downloads; do not accept agreements on the owner's behalf; no complete datasets. Verify per dataset: image/depth alignment, depth units, optical-axis vs range depth, validity masks, intrinsics, normal orientation, scene identifiers, invalid-depth handling, perspective transformations, upstream MoGe-2 compatibility. Visual comparisons (RGB, depth, normals, masks) of real samples. Preserve published sampling weights, renormalised for subsets.
3. **Pipeline validation (once hardware and data permissions are provided; ≤ 5 GPU-h).** Checkpoint inference parity; upstream-vs-port loss parity; real-data loading; forward/backward; mixed precision; accumulation; optimiser; EMA; freezing; checkpoint/resume equivalence; memory; training and validation throughput; short sanity training with original MoGe-2 + published objective (engineering sanity, not an accuracy result).
4. **Measured costs.** Use measured throughput. GPU-hours, storage, cost for: ordinary fine-tuning; zoom-consistency experiment; parameter-matched architecture experiment; intermediate scale; larger scale. Include data loading, evaluation, checkpointing, seeds. Verify that the E-test (8 runs × 5,000 steps) fits the budget.
5. **Experimental independence.** Audit proposed evaluation datasets against the published training sources of inherited checkpoints. Distinguish unseen images / scenes / cameras / dataset families; no "zero-shot" claim without provenance. Preserve locked partitions; the nine contaminated ETH3D images stay excluded and documented.
6. **Do not prematurely discard architectural directions.** Preserve negative evidence, but distinguish: implementation failure; linear-probe failure; frozen-feature failure; general hypothesis disproven. Do not claim the last from the first three. **Do not implement new architectures this session.**
7. **Prepare, do not execute, the pilot.** Keep baseline, equal-compute control and zoom-consistency arms and the preregistered thresholds. Revise the budget from measured values. Do not proceed to Stages 2–3; the zoom experiment needs separate authorisation.
8. **Storage.** Reuse research_reset; no duplicate datasets/checkpoints/artifacts; remove disposable scratch; download ledger; report peak and retained disk; **no additional foundation-model weights**.
9. **Deliverables.** Update TRAINING_PIPELINE_REPORT, DATASET_READINESS, COMPUTE_BUDGET, STAGED_PILOT, CURRENT_STATE, FINAL_RECOMMENDATION; concise final report answering seven questions (pipeline works? datasets validated? faithful? throughput/memory? cost of a controlled experiment? limitations? ready for architecture tests?).

Do not initiate substantial training. Do not push. Do not modify historical evidence. **Stop at any authorisation boundary involving new downloads, dataset agreements or remote compute.**

## Session 3 interpretation of the download boundary (recorded before any download)
The prompt asks for the smallest practical real-data samples but gives no byte allowance. Working rule adopted: (a) only openly licensed (no click-through, no account, no form) sources, only via range-requests / single-file fetches of a few MB each; (b) hard cap **1 GB cumulative** for the session, enforced by the fetch helper; (c) agreement-gated datasets (ARKitScenes, Taskonomy, Argoverse 2, and any other requiring registration) are NOT downloaded — they stop at the boundary and are reported as such; (d) Python packages for the isolated venv are counted in the ledger; (e) no model weights. Anything beyond this needs the owner.

---

# Session 4 (2026-12-20) — prompt summary and binding constraints (condensed)

**RESEARCH RESET — SESSION 4: PRE-GPU PREPARATION.** Resume from commit 371f226. The owner will obtain a CUDA machine (possibly paid). Almost all engineering, dataset preparation, dependency resolution and validation must happen BEFORE the GPU is provisioned; no paid GPU-hours on routine engineering. Objective: a training-ready deployment package needing minimal intervention.
1. Complete dataset preparation locally: investigate official tools for ARKitScenes, Argoverse 2, Taskonomy, IRS (selective scenes/assets, partial archives, range requests); present licence agreements to the owner together; no acceptance without authorisation; **additional local download allowance 2 GB** (ask before exceeding), delete disposable sample archives after validation; validate the remaining four adapters on real data.
2. Automate the whole data pipeline in one reproducible CLI (acquisition, selective download, extraction, depth conversion, calibration, alignment, masks, MoGe-format conversion, scene splits, published weights, integrity checks, resumable downloads, corruption detection, storage management, manifests, per-dataset provenance; sample-validation vs full-pilot modes); investigate CPU-staged/persistent-storage preparation.
3. Reproducible Linux CUDA environment (pinned Python/PyTorch/CUDA/deps, upstream MoGe commit, repo commit, checkpoint checksums, install script, Dockerfile, CPU-compatible preflight); no installs into the shared env; investigate CUDA-specific failure points (mixed precision, gradient checkpointing, optimizer restore, device placement, upstream loss); **do not claim CUDA compatibility is experimentally verified**.
4. Minimal CUDA startup check (10-20 min): CUDA/memory, checkpoint load, real batch, inference parity, fwd/bwd, finite grads, mixed precision, optimizer update, save/resume, short post-warmup throughput, measured full-step time -> predicted runtime and cost; on failure save logs, identify blocker, stop.
5. Prepare the actual controlled experiment (pretrained baseline, fine-tuning control, equal-compute control, selected objective, identical mixture/eval, fixed seeds, checkpointing, live logs, resource monitoring, automatic budget enforcement, intermediate evaluation, early termination, resume). Retain zoom consistency but present the strongest available candidate and why it deserves the GPU spend. No broad residual analysis.
6. One-command deployment: setup_environment.sh, prepare_data.sh, preflight.sh, train.sh, status.sh, stop.sh, export_results.sh (or equivalent): idempotent, resumable, timestamped logs, CPU prep separated from GPU execution, persistent storage, max runtime and cost controls, recoverable checkpoints/results.
7. Readiness criteria; do not report full readiness if essential datasets/environment components are unresolved.
8. Deliverables: GPU_READINESS.md, DATASET_READINESS.md, DEPLOYMENT.md, updated acquisition scripts, environment files, launchers, COMPUTE_BUDGET.md, CURRENT_STATE.md, FINAL_RECOMMENDATION.md. Concise. Preserve historical evidence and locked partitions. **Do not provision GPUs, execute remote training, or push.**

## Owner decisions recorded in session 4 (via the question tool, 2026-12-20, verbatim choices)
- **Accepted by the owner:** ARKitScenes (Apple licence), Argoverse 2 (CC BY-NC-SA 4.0 + Argoverse Terms of Use), Taskonomy (Taskonomy Dataset EULA). The agent accepted nothing itself; the acceptance is the owner's, relayed in this conversation.
- **Taskonomy access path:** direct public URLs (datasets.epfl.ch), no name/email form (owner's choice; noted that clause 2 of the EULA refers to 'this form or the official method').
- **IRS:** the owner will download one small scene archive manually from the OneDrive link; the agent will validate on it when it appears. Until then IRS is unvalidated.
- Download allowance for this session: 2 GB cumulative (datasets, containers and wheels all counted); ask before exceeding.
