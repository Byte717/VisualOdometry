# Session 6 — Architecture Screening

Resume from commit 6fde97c. Read ARCHITECTURE_REPORT.md and the current implementations.

The objective is to identify the strongest architecture for controlled GPU training, not to develop more speculative designs.

## Authorization

- Local computation only.
- Up to 4 GB of additional model weights.
- Up to 2 GB of fresh development data.
- Delete disposable caches after use.
- No CUDA rental, remote training, Git pushes or shared environment modifications.

## Tasks

1. Complete the MoGe-2 + DA3 implementation with real pretrained weights. Investigate whether DA3-Large or DA3-Metric-Large provides more useful complementary features before downloading. Verify RGB-only inference without ground-truth intrinsics.

2. Investigate Depth Pro feature fusion if it fits the remaining weight and memory budget.

3. Retain and refine the existing B/L spatial fusion and ordered metric transport architectures. Do not abandon them based solely on eight procedural scenes.

4. Obtain approximately 200–500 fresh real-world RGB-depth samples, covering indoor and outdoor environments and distinct scenes. Audit checkpoint training exposure. Separate learning and evaluation scenes before experimentation. Preserve all locked partitions.

5. Compare:
   - MoGe-2 ViT-B and ViT-L independently.
   - MetricAnything, where available.
   - Fixed prediction ensembles.
   - Higher-resolution single-encoder controls.
   - Simple feature concatenation.
   - Gated fusion.
   - Cross-attention fusion.
   - MoGe-2 + DA3.
   - Ordered metric transport.

6. Conduct bounded cached-feature training experiments with fair controls. Measure learning curves, raw AbsRel, relative geometry, global scale error and boundary accuracy.

7. Determine whether denser spatial features provide gains beyond simply increasing input resolution. Distinguish the contribution of fusion from additional pretrained parameters.

8. Review relevant prior art and identify the most defensible research contribution.

9. Select at most two architectures for actual GPU screening. Integrate them into the existing deployment system, with ordinary fine-tuning controls, equal-compute comparisons and staged training budgets.

Do not repeat V6-style residual investigations, rewrite the training infrastructure or optimize against the old 191-image cohort.

Do not require definitive generalization evidence from tiny local experiments. Establish whether there is sufficient technical and preliminary experimental motivation for a bounded GPU comparison.

Update ARCHITECTURE_REPORT.md with measured results, architecture diagrams, negative findings, novelty, recommended candidates and exact GPU experiment configurations.

The next session will be an independent Opus review. Make the implementation and evidence sufficiently clear for an external researcher to audit.
