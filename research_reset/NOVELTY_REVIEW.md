# Novelty review

Scope of the search: primary papers and code listed in LITERATURE_REVIEW.md (read this session), the project's earlier literature verifications (V6 strategic review §13, V7 proposal §13) and two targeted web searches (scale-token/cross-attention metric depth; MoGe-2 scale-head variants). This is **not** an exhaustive search; absence of a match is not evidence of novelty.

| Candidate | Closest published work | What is already published | What might be new | Classification |
|---|---|---|---|---|
| A. GLX (two-way global-token ↔ patch exchange + scale readout) | SAM two-way transformer decoder; UniDepth(V2) camera-conditioned cross-attention; UniScale (2602.23224) metric-scale head over image/camera/aggregated patch tokens (multi-view, VGGT); X-Lens calibration tokens; PxDepth context-modulated pixel blocks; ZoeDepth/AdaBins global mini-ViT bins | global tokens attending to dense features; dense-token scale heads | inserting it identity-preservingly into MoGe-2/FoundationGeo with a parameter-matched control | **Straightforward engineering adaptation** |
| A-ablation C2b (dense-evidence scale readout only) | UniScale; MAGE global scale branch (2612.17342, project record); MoGe-2's own conv-head ablation | yes | no | **Published in variants** |
| B. Identifiable hierarchical field (global × zero-mean bounded regional field) | FoundationGeo pixel scale field (2607.11588); FoundationGeo's own future-work list ("hierarchical spatial fields") | spatial scale fields | the explicit zero-mean/low-rank identifiability constraint | **Novelty uncertain, small** |
| C. Property-specific multi-teacher distillation | Distill Any Depth (2502.19204); MetricAnything; DA3 teacher–student; agglomerative multi-teacher feature distillation (AM-RADIO/Theia [K]) | multi-teacher depth distillation | teacher-to-property assignment from measured specialisation | **Published in variants**; measured evidence against |
| D. Cross-view metric supervision | Depth Pro 2 (2611.26603) multi-view self-consistency with GT poses; Scale4D; StableDepth; EpiDistill (2607.15600) | yes | scale-free consensus labels (tested in V6, inconclusive) | **Crowded** |
| E. Label-free zoom-consistency of *metric* output | UniDepth geometric invariance loss (feature-level, between two geometric augmentations); self-supervised resolution-consistency (RA-Depth [K]); scale-equivariance / crop-consistency regularisers in SSL [K] | invariance/consistency losses across augmentations | (i) measurement that decoupled scale/relative models (MoGe-2) cancel camera changes imperfectly (|Δ| 0.10–0.12 log at 1.5× zoom, error +50 %), (ii) an output-level, solver-aware consistency objective on unlabeled crops targeted at this mechanism, (iii) controlled evidence that it improves camera-shifted metric accuracy | **Potentially novel empirical contribution; method novelty moderate/uncertain** |

## Honest assessment for a paper
- None of the architectural modifications (A, B) is likely to be publishable on novelty alone; they could be publishable only with a clear, controlled, multi-seed improvement over an identically trained baseline on unseen families.
- The strongest *scientific* story available is diagnostic + targeted: "current metric foundation models are not camera-consistent; the inconsistency is mechanistically located in the decoupled scale/relative design; a label-free consistency objective (± a camera-aware scale readout) reduces it and improves accuracy on camera-shifted benchmarks". Its novelty depends on (a) a more thorough search of 2025–2026 consistency-regularisation literature before writing, and (b) the size of the controlled effect.
- Any paper must cite UniDepth/UniDepthV2, FoundationGeo, MoGe-2, Depth Pro 2, DIMED, and the self-supervised consistency literature.

## Open novelty checks to do before a pilot (owner time, no compute)
1. Search for "scale equivariance" / "zoom consistency" / "crop consistency" losses in metric depth 2024–2026 (CVPR/ICCV/ECCV/NeurIPS/ICLR, arXiv).
2. Read UniDepthV2's invariance loss definition (feature vs output level; which augmentations).
3. Check whether MoGe-3, MetricAnything or Depth Pro 2 report zoom/crop-consistency metrics.

---

## Session 2 update (2026-12-19)

| Candidate | Closest published work | Already published | Possibly new | Classification |
|---|---|---|---|---|
| P1 layer-separated multi-resolution fusion in MoGe-family decoders | DPT reassemble/fusion (Ranftl et al., ICCV 2021); Depth Anything V2/V3 DPT heads; MetricAnything inverted skips (deep → fine); Depth Pro multi-scale patch fusion | separate multi-resolution use of ViT layers | the controlled comparison inside a decoupled affine-point-map model (MoGe-2/FoundationGeo sum their layers) with a parameter-matched "same paths, summed input" control | **Engineering transplant**; value would be empirical only |
| P2 normal-guided geometric refinement | IronDepth (Bae et al., BMVC 2022; depth propagation with predicted normals); Metric3D v2 joint depth–normal ConvGRU; GeoNet (CVPR 2018); NDDepth (ICCV 2023); P3Depth (CVPR 2022) | normal-guided depth propagation and joint depth–normal refinement | applying it in affine point-map space after the model's own focal/shift solve, identity-initialised on a pretrained checkpoint | **Engineering transplant** |
| P3 explicit camera-aware scale | Metric3D canonical camera, DA3-Metric (d·f/300), UniDepth/UniDepthV2 camera prompting | yes | — | **Published** |
| E zoom-consistency objective | UniDepth geometric-invariance loss; self-supervised multi-resolution consistency | partially | E020 measurement across MoGe-2 B/L, FoundationGeo, DA3 with interpolation controls; output-level, solver-aware loss | **Empirical finding possibly new; method novelty moderate/uncertain** (search still incomplete) |

No session-2 candidate is novel as a mechanism. A publishable contribution would have to rest on controlled evidence (Stages 2–4 of STAGED_PILOT.md) or on the camera-consistency analysis, not on the modules themselves.
