<!-- The owner's brief of 2026-12-28, verbatim.  Repository rules (AGENTS.md) also apply. -->

# Continuation of current depth research

Continue the experiments currently running. Do not restart, interrupt, or discard the existing miniature Depth Pro and MoGe architecture experiments.

Once they are complete, use their implementations, datasets, training configurations and evaluation pipelines as the experimental foundation for the following research direction.

## Objective

Develop a new monocular metric depth estimation architecture inspired by three mechanisms:

- V-JEPA 2.1's predictive representation learning.
- Depth Pro's separation of focal length estimation and canonical depth.
- Shared-weight recurrent transformers, inspired by looped language models.

The ultimate objective is to outperform contemporary monocular metric depth foundation models through architectural improvements.

The immediate objective is to determine whether the proposed architecture is sufficiently promising at small scale to justify expensive GPU training.

Maintain independent scientific judgment. Reject or substantially modify my proposed architecture if the evidence warrants it.

## 1. Establish the experimental controls

Use the miniature Depth Pro and MoGe models currently being trained as primary architectural baselines.

Preserve their:

- Training and validation datasets.
- Scene-disjoint splits.
- Image resolutions.
- Data augmentations.
- Optimization protocols.
- Evaluation masks.
- Training budgets.
- Evaluation infrastructure.

Record the parameters, FLOPs, training time, convergence curves and accuracy of each baseline.

Keep architectural improvements separate from improvements caused by pretraining, training data, parameter count or additional computation.

Where exact matching is impossible, provide both parameter-matched and compute-matched comparisons.

Do not assume small-scale architectural rankings will necessarily persist at foundation-model scale.

## 2. Proposed architecture

Investigate an architecture consisting of:

```text
                    RGB Image
                        |
           +------------+------------+
           |                         |
     Visual Encoder            Focal Estimator
           |                         |
     Visual Features             Camera Rays
           |                         |
           +------------+------------+
                        |
            Initial Scene Estimate
                        |
          +-------------v-------------+
          |                           |
          | Shared Recurrent Core     |
          |                           |
          | Relative Geometry Update  |
          | Global Scale Update       |
          | Hidden State Update       |
          | Predictive Consistency    |
          |                           |
          +-------------+-------------+
                        |        ^
                        +--------+
                        |
                  Depth Decoder
                        |
                Metric Depth Map
```

Implement components at a scale comparable to the miniature Depth Pro and MoGe baselines.

Do not immediately download or use a billion-parameter JEPA encoder. Initially investigate whether the training methodology and architectural principles of JEPA can improve the small models already being developed.

### A. JEPA visual representation learning

Investigate two fundamentally different uses of JEPA:

1. JEPA as a self-supervised pretraining methodology for the visual encoder.
2. JEPA as an active predictive mechanism within the depth architecture.

For miniature JEPA pretraining:

- Use a context encoder.
- Use an exponential-moving-average target encoder.
- Mask spatial regions before contextual encoding.
- Predict target latent representations from visible context.
- Investigate V-JEPA 2.1's dense prediction loss and intermediate-layer supervision.
- Use the same underlying encoder architecture as the relevant supervised control.

Compare training from scratch, JEPA pretraining followed by supervised depth training, and joint predictive/depth training.

Account for the additional training compute in JEPA pretraining. Any improvements must also be compared against a supervised baseline receiving an equivalent total training budget.

### B. Focal length estimation

Implement a separate miniature focal length estimator inspired by Depth Pro.

Where intrinsics are known, use them directly.

For unknown intrinsics, estimate focal length from the image and initially assume a centered principal point and square pixels.

Investigate Depth Pro's canonical inverse-depth formulation:

C(u,v) = f / (W * Z(u,v))

Therefore:

Z(u,v) = f / (W * C(u,v))

Where:

- f is focal length in pixels.
- W is image width.
- C is canonical inverse depth.
- Z is optical-axis metric depth.

Also investigate explicit camera rays:

r(u,v) = inverse(K) * [u,v,1]^T

Compare:

- No camera conditioning.
- Focal length conditioning.
- Explicit camera ray conditioning.
- Ground-truth intrinsics.
- Estimated intrinsics.
- Canonical inverse-depth normalization.
- MoGe-style point-map geometry.

Correctly adjust camera intrinsics during cropping, resizing and augmentation.

Focal length and absolute scene scale are separate quantities. Do not assume accurate focal estimation resolves monocular metric scale ambiguity.

### C. Recurrent architecture

Introduce a shared-weight recurrent transformer between the visual encoder and depth decoder.

Use a small core containing approximately 2-4 transformer blocks, adjusting the width and number of attention heads to match the current miniature models' computational budgets.

Maintain:

- Fixed visual evidence E.
- Recurrent spatial hidden state H_t.
- Relative log-depth q_t.
- Global log-metric-scale s_t.
- Global scene tokens.
- Optional uncertainty estimates.

Initialize these states from the encoded image and camera information.

At each iteration, reuse the same transformer weights to update the scene representation.

For example:

H_(t+1) = H_t + F_theta(H_t, E, rays, q_t, s_t)

q_(t+1) = center(q_t + delta_q_t)

s_(t+1) = s_t + delta_s_t

Z_t = exp(q_t + s_t)

Here, center subtracts the mean of the relative log-depth representation to prevent redundant encoding of global scale.

Use an inference-available normalization mask.

The recurrent model should continuously reference the original visual features, avoiding uncontrolled drift from the observed image.

Investigate gated residual updates, iteration embeddings and intermediate supervision.

Evaluate 1, 2, 4, 8 and potentially 16 iterations.

Compare against:

- Ordinary feedforward decoding.
- Parameter-matched deeper transformers.
- Compute-matched untied transformers.
- Shared-weight recurrence.
- Recurrence with and without explicit intermediate depth predictions.

Determine whether recurrence genuinely helps, or whether the same additional computation would be better spent on ordinary transformer layers.

### D. Geometry-conditioned JEPA refinement

Investigate a more ambitious mechanism where the current predicted geometry helps predict withheld visual features.

Given a depth prediction Z_t, construct a 3D point representation:

P_t(u,v) = Z_t(u,v) * inverse(K) * [u,v,1]^T

Use the current scene geometry and visible context to predict target latent representations.

Compute discrepancies between predicted and observed target features.

Feed these discrepancies into the recurrent refinement network to investigate whether they provide a useful signal for correcting geometry.

Explicitly test whether:

- Correct geometry produces better feature predictions than incorrect geometry.
- The predictor ignores the geometry input.
- Masked features leak through contextualized encoder representations.
- The predictor simply learns semantic completion.
- Feature discrepancies correlate with actual depth errors.
- Reducing feature discrepancy improves depth predictions.
- The mechanism provides any useful information about metric scale.

Construct controlled geometry perturbations to test these hypotheses cheaply.

A globally scaled 3D scene can produce the same RGB image. Consequently, ordinary single-view feature consistency cannot uniquely determine metric scale.

Consider additional learned physical size and scene-scale priors if necessary.

If this predictive refinement mechanism fails its basic tests, remove or redesign it.

## 3. Experimental sequence

Avoid immediately constructing one enormous architecture containing every proposed component.

Use the existing miniature models to establish a controlled sequence of cumulative and independent ablations.

Suggested initial experiments:

| Experiment | Architecture |
|---|---|
| B0 | Existing miniature MoGe |
| B1 | Existing miniature Depth Pro |
| E1 | Matched encoder with supervised depth training |
| E2 | E1 with JEPA pretraining |
| E3 | E1 with shared recurrent refinement |
| E4 | E1 with explicit focal and camera-ray conditioning |
| E5 | JEPA + recurrence |
| E6 | Focal conditioning + recurrence |
| E7 | JEPA + focal conditioning + recurrence |
| E8 | Best preceding architecture + predictive geometric refinement |

You are encouraged to revise this matrix based on the currently running experiments, architectural redundancy and expected information gained.

Keep the initial experiment count manageable.

If an individual component fails, investigate why before incorporating it into larger combinations. Consider interactions where there is a defensible reason that two components may work better together.

## 4. Architectural variations

Investigate promising variations of the following:

**Recurrence location**

- Within the visual encoder.
- Between the encoder and decoder.
- Within the depth decoder.
- Within the global scale estimator.
- Alternating global scale and local geometry refinement.

**Representation**

- Direct metric depth.
- Canonical inverse depth.
- Relative geometry plus global metric scale.
- Explicit point maps.
- Radial distance.
- Probabilistic depth distributions.

**Parameter sharing**

- Fully shared recurrent blocks.
- Partially shared blocks.
- Shared attention with iteration-specific MLPs.
- Shared blocks with iteration-specific normalization.
- Untied transformer blocks.

**JEPA methodology**

- Pretrained encoder.
- Auxiliary training objective.
- Active inference-time feature prediction.
- Geometry-conditioned latent prediction.
- Prediction at multiple spatial resolutions.

**Metric scale**

- Single global scale estimate.
- Region-specific scale proposals.
- Global combination of uncertain regional estimates.
- Multiple competing scene-scale hypotheses.
- Learned physical size priors.

Conduct a targeted search guided by mathematical reasoning and preliminary evidence. Avoid a brute-force Cartesian product of every variation.

## 5. Evaluation

Alongside the existing evaluation metrics, report:

- Raw metric AbsRel.
- Scale-aligned AbsRel.
- Absolute global log-scale error.
- RMSE.
- Delta 1.
- Focal length estimation error.
- Boundary accuracy.
- Surface normal accuracy where available.
- Accuracy per recurrent iteration.
- Parameter count.
- FLOPs.
- Training time.
- Peak memory.

Evaluate indoor and outdoor scenes separately.

Evaluate known and unknown intrinsics separately.

Use completely held-out dataset families wherever practical.

Report paired comparisons across the same images and scenes.

Track learning curves at multiple training checkpoints. Determine whether architectural differences persist, increase, or disappear as training progresses.

Where feasible, repeat promising experiments across multiple random seeds.

## 6. Investigate scaling behavior

The purpose of the miniature Depth Pro and MoGe implementations is to provide evidence about whether larger training runs are worthwhile.

Investigate how model performance changes with:

- Parameter count.
- Training dataset size.
- Training duration.
- Image resolution.
- Encoder depth.
- Recurrent iteration count.

If practical, evaluate the strongest architectures at three modest model sizes.

Construct plots of error versus parameters, training FLOPs and inference FLOPs.

Determine whether proposed improvements:

- Only accelerate early convergence.
- Improve final converged accuracy.
- Provide better parameter efficiency.
- Continue to improve with additional inference computation.
- Appear to benefit from increased model capacity.

Avoid extrapolating precise foundation-model accuracy from small-model results.

Identify evidence that would support a larger GPU experiment and evidence that would make it unjustified.

## 7. Literature and novelty

Research relevant existing approaches, particularly:

- JEPA and V-JEPA 2.1.
- Geometry-aware predictive world models.
- Depth Pro and Depth Pro 2.
- MoGe.
- IEBins and recurrent depth estimation.
- Universal Transformers.
- Recurrent-depth transformers.
- Learned iterative optimization.
- Analysis-by-synthesis.
- Geometry-conditioned feature prediction.
- Inference-time computation scaling.

Determine whether the proposed combinations or mechanisms have already been investigated.

Do not claim novelty simply because the architecture combines three existing techniques.

The desired contribution is a new, empirically supported mechanism for improving monocular metric depth estimation.

## 8. Compute constraints

Continue the current local experimental workflow.

Do not interrupt experiments that are currently running.

Reuse existing datasets, preprocessing, cached features and dependencies wherever possible.

Keep new downloads and local computational requirements modest.

Do not launch paid GPU training or substantial additional downloads without authorization.

There are no architectural size or latency restrictions for the eventual production-scale research model. The purpose of the miniature models is inexpensive scientific validation.

## 9. Deliverables

Produce:

1. Completed results from the currently running miniature baselines.
2. A critical architectural assessment.
3. A literature and novelty assessment.
4. Complete mathematical and tensor-level architecture specifications.
5. Implementations of the most promising miniature architectures.
6. Controlled ablations.
7. Training curves and comparative evaluation graphs.
8. Parameter and compute scaling analysis.
9. Evidence-based recommendations for larger GPU experiments.
10. Reproducible configurations for the strongest architecture.

Save all additional research in a separate directory while retaining compatibility with the existing evaluation infrastructure.

Do not overwrite historical results.

## Final directive

Continue the current experiments first.

After completing them, pursue the proposed research direction using the established miniature architecture benchmark.

You are authorized to question, modify or reject my proposed architecture.

Do not manufacture predicted accuracy improvements from unrelated published benchmarks.

The final objective is to discover a genuinely superior monocular metric depth architecture, regardless of whether it resembles the architecture I initially proposed.
