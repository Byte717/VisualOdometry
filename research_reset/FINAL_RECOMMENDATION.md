# Final recommendation — research_reset session 1 (2026-12-18)

## Conclusion: **A. NOT READY**
More validation is needed before GPU money is spent. No architectural modification showed local support, and the one evidence-backed direction (camera-consistent metric scale) has a real, measured target but no accuracy evidence yet. Its decisive next check needs **no training** — only an inference audit of other frontier models — and should precede any pilot. The pilot design, protocol, configuration and loss code are prepared so that a positive audit leads directly to a controlled GPU pilot.

## Answers
**1. What have we learned from the previous research?** Across V4–V6 (≥ 9 mechanism classes, 3 foundations), corrections learned from 10³–10⁴ images of 2–9 domains learned dataset/camera offsets and failed on unseen families (e.g. V4-A1 ETH3D +115 %, V6 zero-shot ARKit +41…+64 %). Absolute scale dominates the error: an oracle global scalar removes 55–75 % of it; 62–80 % of the scale-error variance is between views of one scene and is shared across foundations (corr ≈ 0.7). Camera, object-size and multi-view consensus evidence failed their gates. The untrained ViT-L + FoundationGeo geometric-mean ensemble (LOFO composite 0.0959) remains the best measured deployable system. All verified (PREVIOUS_RESEARCH_REVIEW.md).

**2. Which foundation model should we build upon?** MoGe-2 ViT-L (ViT-B for ablations), with FoundationGeo-1.1 as the transfer target.

**3. Why?** Full public training recipe and code (the published `configs/train/v2.json` is saved with its hash) — essential for an identically trained baseline; reproduced locally to < 0.001 median per-image AbsRel difference; best single model on the V6 LOFO cohort (0.1009 vs FG 0.1088); FoundationGeo uses the same decoder design and insertion points.

**4. Which modifications were investigated?** A: bidirectional global–local exchange (GLX) with ablations (exchange only, scale readout only); B: identifiable hierarchical (global × zero-mean regional) metric field; C: complementary multi-teacher distillation; D: cross-view metric supervision; E: camera-consistent metric scale via a label-free zoom-consistency objective; F: multi-layer skip fusion; G: distributional scale head.

**5. Which were implemented?** A (all three variants), B, the parameter-matched control, E (per-image screen version and a batched, pilot-ready version), the MoGe-2 adapter, the unified data interface and the evaluation suite.

**6. Which were successfully tested?** All implemented code passes 32 automated tests, including exact reproduction of the pretrained model at initialisation with real weights, gradient flow, determinism, checkpointing and masking. Screens: E012 (60 runs, 0 failures), E013, E014. Successful as software; unsuccessful as accuracy improvements.

**7. Which approaches were rejected and why?** GLX: worse than plain fine-tuning (+5.7 % [+2.4, +10.3]) and than a parameter-matched control, and no mechanism (the ViT is already global). Regional field: published (FoundationGeo), and a small-data learned correction (the historic failure mode). Multi-teacher distillation: scale errors correlate at 0.84–0.85 across five architecture families, so teachers are not complementary where it matters. Cross-view supervision: V6 E0 inconclusive/negative, crowded prior work, untestable locally. Distributional head: no decision gain (V6).

**8. Most promising remaining direction?** Camera-consistent metric scale: fine-tune MoGe-2 with its own recipe plus a label-free, solver-aware zoom-consistency loss (and, only if the audit implicates the scale pathway, a camera-aware scale readout).

**9. Potentially novel contribution?** (i) The measurement that a decoupled metric model's metric depth changes by 10–12 % (log) under a pure 1.5× zoom and that zoomed views are 50 % less accurate, mechanistically located in the imperfect cancellation between the CLS scale pathway (−0.12) and the relative/shift pathway (+0.07 with estimated focal, +0.14 with the true focal); MoGe-2 is trained *with* FOV-crop augmentation, so independent augmentation does not produce paired consistency. (ii) An output-level, label-free consistency objective targeting it. Novelty is moderate/uncertain (NOVELTY_REVIEW.md).

**10. Overlapping research?** UniDepth/UniDepthV2 geometric invariance loss (feature level); self-supervised multi-resolution consistency (e.g. RA-Depth); Depth Pro 2 multi-view self-consistency with GT poses; FoundationGeo focal-coverage analysis and focal-diverse renders; DIMED's shared scale failures.

**11. Supporting evidence?** Mechanism only: E001 (191 images, ViT-B and ViT-L, both regimes), FoundationGeo's published focal-coverage degradation, and E014 showing the objective is optimisable end-to-end (−29 % train-pair inconsistency at weight 5).

**12. Missing evidence?** Whether other frontier models (FoundationGeo with focal-diverse training, UniDepthV2, DA3-Metric, MetricAnything) share the inconsistency; whether consistency training on the full data mixture improves accuracy on base-unseen and long-focal data (local runs: −0.3 % ± noise, and accuracy costs at high weight); measured GPU throughput; a thorough novelty search.

**13. Datasets?** The MoGe-2 24-dataset mixture with its published weights (≈ 117 k-frame stratified subset for a pilot); development ranking on base-unseen families (SUN RGB-D non-NYU sensors and TUM — V6 train/dev buckets only — and nuScenes validation); the 10 standard benchmarks only as a veto gate; a fresh pre-registered final cohort (DATASET_MANIFEST.json, DATA_METHODOLOGY.md).

**14. How to train?** TRAINING_PLAN.md: fine-tune all parameters with the upstream losses and augmentations, MetricAnything's MoGe-2 fine-tuning rates (2.5e-6 / 2.5e-5, 1k warm-up), 10k iterations, batch 32, bf16 encoder, EMA, 2 seeds; arms B1, B1x (equal compute), E, E-sym, E-scaleonly; ViT-B then ViT-L then FoundationGeo.

**15. How expensive?** Pilot ≈ 105–420 A100-hours (≈ $130–1,050 at an assumed $1.2–2.5/h) plus ≈ 160 GB training subset and ≈ 25 GB development data on the GPU machine; full retraining ≈ 7,700 A100-h is not proposed (COMPUTE_BUDGET.md). No GPU throughput was measured.

**16. Realistic potential?** Modest. If the audit confirms a general inconsistency, the plausible gain is concentrated on long-focal / narrow-FOV and zoomed imagery; FoundationGeo's data-side remedy moved its 7-benchmark mean AbsRel only 15.0 → 14.8 while lifting DIODE δ1 55 → 70. Expect ≤ 2–5 % on mixed benchmarks and possibly 5–15 % on camera-shifted evaluations — a hypothesis, not a measurement. The dominant shared view-level scale error is not addressed by any candidate.

**17. Greatest technical risks?** (a) The objective is satisfied by trading accuracy for consistency (seen locally at high weights); (b) the inconsistency is already removed by focal-diverse data in newer models (FoundationGeo), erasing the contribution; (c) the effect is too small to separate from seed noise at pilot scale; (d) data-pipeline effort for 24 datasets; (e) evaluation exposure (all standard benchmarks are exposed for this project).

**18. Ready for a controlled GPU pilot?** **No — not yet.** The protocol, configuration and loss code are ready, but the trainer integration and the 24-dataset pipeline are specified, not implemented or tested, and the cheaper audit gate (E020) has not been run.

**19. Ready for large-scale training?** **No.** No candidate shows evidence of improvement.

**20. Exact next experiment — E020: camera-consistency audit of frontier metric models (inference only; MacBook; needs owner approval to download ≈ 5–7 GB of public weights).**
- Models: FoundationGeo-1.1 (re-download; checksum in the V6 deletion ledger), UniDepthV2-L, MetricAnything (MoGe-2-initialised student), DA3-Metric-L (known-K regime only), plus the local MoGe-2 ViT-B/L results already measured.
- Data: the 191 non-locked images of the local cohort (exposed, diagnostic only); no training.
- Measurements (identical to E001): metric |Δ| and mean Δ under central zooms k ∈ {1.25, 1.5, 2}; scale error of zoomed vs full views; per-pathway decomposition where the model exposes it; regimes U and K.
- **Gate (pre-registered here):** proceed to the controlled GPU pilot (EXPERIMENTAL_PROTOCOL.md, ViT-B stage only) **if** at least two of the non-MoGe-2 models show mean |Δ| ≥ 0.07 log at k = 1.5 (U, or K for DA3) **and** a ≥ 25 % increase of scale error on zoomed views. **Stop the direction** if FoundationGeo shows |Δ| < 0.04 (the published focal-diverse data already solves it; adopt that data instead).
- In parallel (no compute): the novelty search listed in NOVELTY_REVIEW.md, and porting the zoom-consistency hook into the upstream trainer with a fake-data smoke test on the GPU machine.
