# Brief D, received 2027-01-02 (saved verbatim as pasted by the owner, before any work on it)

Before proceeding to large-scale training using the reconstructed frontier-model training datasets, conduct a final architectural investigation of three promising directions:

1. Looped transformers.
2. Mixture of experts.
3. Coupled iterative camera, scale and geometry estimation.

Review the existing experiment history, implementations and results before starting. Reuse existing infrastructure and avoid duplicating completed experiments. Preserve the current best-performing architecture as the baseline.
1. Looped transformers
Investigate whether iterative computation with shared weights improves monocular metric depth estimation.
Implement and investigate:

* Weight-shared transformer blocks operating repeatedly on latent image features.
* Recurrent geometry refinement, where each iteration receives the previous depth prediction and original image features.
* Recurrence with persistent hidden states.
* Global residual connections to the original encoder features.
* Iteration-dependent embeddings or conditioning.
* Intermediate supervision versus final-iteration-only supervision.
* Fixed iteration counts of 1, 2, 4 and 8.
* Training with variable iteration counts to investigate inference-time compute scaling.

Investigate different placements of the recurrent blocks, including the encoder output, intermediate features and geometry decoder. Preserve pretrained DINOv2 weights wherever possible.
Compare against independent, non-weight-shared transformer blocks with matched computational budgets. Determine whether improvements result from recurrence itself, increased computation or increased parameter count.
Measure whether additional inference iterations continue improving accuracy beyond the iteration counts encountered during training, or whether they cause degradation.
Review relevant research, including Déjà View, LoopViT, Universal Transformers and iterative monocular depth refinement methods. Develop additional variants where justified.
2. Mixture of experts
Investigate whether conditional computation and learned specialization improve accuracy and generalization across heterogeneous environments and cameras.
Explore three primary configurations:
A. Metric scale experts

* Multiple scale prediction heads.
* Learned image-level routing.
* Soft mixtures and sparse expert selection.
* Shared relative geometry prediction with specialized metric scale estimation.

B. Geometry decoder experts

* Multiple geometry refinement modules.
* Image-level versus spatially varying routing.
* Shared geometry features with specialized local refinement.

C. Transformer experts

* Replace selected feed-forward transformer layers with expert MLPs.
* Evaluate 2, 4 and 8 experts where computationally feasible.
* Compare top-1, top-2 and soft routing.
* Investigate shared experts alongside routed experts.
* Preserve the pretrained backbone through appropriate initialization or introduce MoE layers outside it.

Do not assume that experts must correspond to indoor, outdoor or predefined scene categories. Allow specialization to emerge naturally.
Investigate load balancing, expert collapse, routing stability, expert diversity and generalization to unseen cameras and dataset families.
Inspect expert activation patterns across:

* Indoor and outdoor scenes.
* Camera focal lengths and fields of view.
* Near-field and far-field geometry.
* Scene complexity.
* Synthetic and real-world images.
* Different spatial regions within the same image.

Compare against dense models matched for active computation and, separately, total parameter count. Account for actual GPU runtime and routing overhead, not just theoretical FLOPs.
Recognize that mixture-of-experts architectures may require greater data diversity to demonstrate their benefits. Do not conclusively reject a promising configuration solely because it fails to specialize on a small, homogeneous dataset.
Review V-MoE, Soft MoE, ZoeDepth and other relevant conditional-computation research. Investigate additional routing strategies if justified by the results.
3. Coupled iterative camera, scale and geometry estimation
Investigate a unified architecture where camera intrinsics, metric scale and relative geometry are estimated jointly and progressively refined through interactions with one another.
Conceptually, initialize:

* Relative geometry representation G₀.
* Metric scale estimate S₀.
* Camera representation C₀.

At each iteration, update:
Gₖ₊₁ = G_module(F, Gₖ, Sₖ, Cₖ)
Sₖ₊₁ = S_module(F, Gₖ₊₁, Sₖ, Cₖ)
Cₖ₊₁ = C_module(F, Gₖ₊₁, Sₖ₊₁, Cₖ)
where F represents the original encoded image features.
This is a conceptual starting point, not a mandatory implementation. Investigate alternative update orders and simultaneous updates.
Explore:

* Explicit focal length estimation.
* Dense camera-ray representations.
* Camera-conditioned geometry features.
* Geometry-conditioned metric scale prediction.
* Geometry-conditioned camera estimation.
* Separate global and spatial refinement pathways.
* Residual updates in log-depth and log-scale space.
* Learned confidence or uncertainty for each estimate.
* Shared versus independent parameters across refinement iterations.
* Cross-attention and lightweight conditioning mechanisms between components.
* Known-intrinsics and unknown-intrinsics operating modes.

Prevent scale and camera representations from becoming redundant or unidentifiable. Investigate normalization, explicit supervision and consistency constraints where appropriate.
Use geometrically correct transformations of camera intrinsics when performing cropping, resizing or other image augmentations.
Evaluate whether the architecture addresses our previously observed weaknesses:

* Metric scale ambiguity.
* Sensitivity to camera focal length.
* Generalization to unseen cameras.
* Correlation of scale errors across foundation models.
* Relative geometry degradation.

Compare against simpler one-pass and independently predicted camera/scale/geometry baselines to establish whether iterative coupling contributes meaningful improvements.
Experimental methodology
For all three directions:

1. Review existing experiments and relevant literature.
2. Identify the most promising initial variants.
3. Implement them using the existing training and evaluation infrastructure.
4. Validate implementation correctness, gradient flow, numerical stability, checkpointing and resumption.
5. Conduct initial small-scale ViT-S screening experiments.
6. Analyze results and failure modes.
7. Refine promising architectures based on empirical observations.
8. Queue follow-up experiments automatically.
9. Confirm successful candidates using ViT-B and multiple seeds.
10. Test combinations of independently successful modifications, with appropriate ablations.

Do not simply execute the initial list and stop. Treat these as research directions and iteratively improve them based on actual experimental evidence.
Keep controlled comparisons consistent in:

* Training images and sampling.
* Pretrained backbone initialization.
* Augmentations.
* Training duration and image exposures.
* Evaluation images and masks.
* Optimizer settings, except when a modification genuinely requires different settings.

Include both equal-compute and equal-data-exposure comparisons where appropriate.
Report:

* Raw metric AbsRel.
* Scale-aligned geometry error.
* Metric scale error.
* RMSE and other established evaluation metrics.
* Known-camera and unknown-camera performance.
* Unseen-camera and unseen-dataset performance.
* Parameter count.
* Active parameter count for MoE architectures.
* FLOPs.
* Measured training and inference throughput.
* Peak VRAM usage.
* Variation across seeds.

Preserve the existing sealed evaluation sets. Do not use them for architecture selection or repeated development evaluations.
Experiment scheduling
Inspect the existing GPU experiment queue and current hardware utilization. Append the new experiments without interrupting ongoing jobs.
Construct a dependency-aware queue so that inexpensive screening runs precede expensive confirmation experiments. Automatically advance promising variants to refinement or confirmation stages, while avoiding unnecessary repetitions of clearly unsuccessful designs.
Ensure failed jobs are diagnosed, logged and retried only when appropriate. Maintain resumable checkpoints and an accurate progress report.
Investigate opportunities to improve GPU utilization without compromising experimental validity.
Final objective
Determine whether any of these three architectural directions offers a sufficiently compelling accuracy, generalization or scaling advantage to incorporate into our final architecture before frontier-scale training.
The ultimate priority is monocular metric depth accuracy, not parameter efficiency alone. Efficiency is valuable because it permits greater model capacity, higher resolution and more training within our available computational budget.
Do not force a positive conclusion. If a simpler dense, non-recurrent architecture remains superior, retain it.
Do not launch the full frontier-scale training campaign yet. Complete this investigation, queue all justified follow-up experiments, and prepare a final evidence-based architectural recommendation for large-scale training.
