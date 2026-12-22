# Ranked hypotheses

1. **Local affine inverse-depth reconstruction.** Plane geometry predicts affine inverse axial depth in image coordinates. Reconstruct at native image coordinates with robust plane fits, fitted on frozen coarse predictions and steered by image boundaries. Compare against unchanged predictions, RGB-independent plane fits and RGB-guided constant-depth interpolation. Require mostly positive effects on textureless regions and preservation of sharp boundaries.
2. **Gauge-constrained shape borrowing.** A second frozen model can contain useful relative shape despite a mismatched scale or inverse-depth origin. Fit a robust positive-slope inverse-depth gauge in the image, preserve the primary scale, and train a small readout to estimate which corrections are trustworthy. Compare to direct geometric mean, log-gauge alignment, constant-weight inverse-gauge blending and a matched learned log-gauge model.
3. **Physical height anchoring with abstention.** Recover metric scale from the offset of a supported, approximately horizontal plane in a monocular reconstruction and a broad camera-height prior. Compare to no correction and a fixed correction. Availability, floor-vs-table ambiguity and sensitivity to camera height are endpoints. This prior is a known geometric mechanism and a diagnostic rather than a novelty claim.
4. **Novel-view consistency under calibrated camera translations.** Render same-scene views from existing RGB-D for training only, supervise metric displacement and consistent geometry in visible correspondences, and compare single-view inference to an exposure-matched ordinary depth head. Consider after the cached-prediction queue, subject to the size of locally available training supervision and CPU cost.

## Priority update

- **Running H08.** Transfer representational invariance from paired appearances into the pretrained scale head. If family and external replay support the effect, confirm on withheld archived ARKitScenes and Argoverse examples. Gate against frozen ViT-B and ordinary real-only calibration simultaneously.
- **Next H09.** A disjoint procedural holdout with changed geometry, material cues and camera motion. Confirm the failure-driven curriculum at longer budgets and more seeds, using only training probes to choose its sampling distribution.
- **Next H10.** Iterative reconstruction under a rasterized camera reprojection verifier. The first RL screen produced no-op policies. Test a verifier with fixed physical correspondence support on a weaker frozen estimator, where the action oracle can establish the refinement ceiling. Match optimizer updates, rollout length and observations with differentiable objectives. At test time use a single RGB.
- **Conditional.** Pairwise preference optimization if a controlled hard-verifier benefit persists and best-of-pair supervised reranking leaves headroom. Evolutionary search after an objective or an inductive bias clears held groups.

## Disposition after confirmation

1. **Calibrated metric/shape separation.** Retain the fixed metric response with recovered-camera relative shape. Its accuracy matched the learned gate on the separate real cohort. Next evidence should cover other calibrated optics and physical sites. Keep the 40 confirmation groups out of fitting and ranking.
2. **FOV-specific adversarial sampling.** The extreme-FOV benefit replicated, while the average effect did not. Any extension should verify camera coverage on real held views with the same ordinary-sampling control.
3. **Representation mediation.** Early patch-to-CLS propagation is a measured mechanism. Train a causal invariance objective only if it preserves useful scale interventions and compare it against ordinary supervision.
4. **Verifier learning.** The strongest complete-selection result remained synthetic. Put further RL and preference experiments behind evidence that the verifier contributes to real depth accuracy beyond best-metric supervision.
