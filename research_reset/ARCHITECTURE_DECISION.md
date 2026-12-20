# Architecture decision

## Decision
1. **Base model:** MoGe-2 ViT-L (ablations on MoGe-2 ViT-B, as MoGe-2's own ablations), with FoundationGeo-1.1 as the transfer target. Reasons: complete public training recipe and code (needed for an identically trained baseline), exact local reproduction, best single model on the V6 LOFO cohort (0.1009), and FoundationGeo shares the insertion points (FOUNDATION_MODEL_COMPARISON.md §5).
2. **No architectural modification is selected.** None of the implemented architectural candidates earned support, and none has a mechanistic argument strong enough to justify GPU spending without it.
3. **One direction is retained as the leading hypothesis, but not yet funded:** *camera-consistent metric scale* (candidate E, a label-free zoom-consistency training objective), because it targets a measured, specific failure of the base model. It is gated by a zero-training cross-model audit (FINAL_RECOMMENDATION.md, E020) before any GPU pilot.

## Evidence per candidate
| Candidate | Implemented | Tested locally | Outcome | Decision |
|---|---|---|---|---|
| A. GLX global–local exchange (+ ablations C2, C2b) | yes (`models/modules.py::GLX`) | yes: identity, gradients, overhead; E010/E012 screens | worse than plain fine-tuning (+5.7 % [+2.4, +10.3], E012) and than the parameter-matched control (+1.9 %); ViT already mixes all tokens globally, so the module re-routes but adds no information | **Rejected** (may be revisited only as a camera-aware scale readout, see below) |
| B2 control: local residual convs | yes | yes | +1.9 % vs B1 | control only |
| B. Identifiable hierarchical field | yes (`RegionalField`) | yes (E010, superseded): raw +0.7 %, shape +4.4 % | small-data learned correction: the V5/V6 failure mode; spatial fields are published (FoundationGeo) | **Rejected as a contribution**; inherited automatically if FoundationGeo becomes the base |
| C. Multi-teacher property distillation | no | H001 analysis | scale errors correlate 0.84–0.85 across 5 families; committee worse than best single model under K | **Rejected as primary** (possible later data engine) |
| D. Cross-view metric supervision | no | — (needs posed data) | V6 E0 inconclusive/negative; crowded prior work | **Deferred** |
| E. Camera-consistent metric scale (label-free zoom consistency) | yes (`models/losses.py`, screen arm C4) | E012 (3 seeds), E013, E014 | mechanism real (MoGe-2 metric depth changes by |Δ| 0.10–0.12 log under 1.5× zoom; zoomed views 50 % less accurate); objective optimisable; **no local accuracy gain** (−0.3 %, CIs include 0), costs accuracy at high weight on 140 images | **Leading hypothesis, not funded**; gate: E020 audit |
| F. Multi-layer skip fusion | no | — | published; detail not scale | not selected |
| G. Distributional scale head | no | — (V6 tested) | no decision gain | not selected |

## Why not a bigger architecture
The measured error budget is dominated by a per-image global scale error shared by every frontier family (FAILURE_MODE_ANALYSIS §1). Modules that re-route information inside one network (A) cannot create information the encoder lacks; spatial fields (B) address the smaller, outdoor far-range component and are published; distillation (C) is bounded by shared teacher errors. The one failure we could locate mechanistically — camera (zoom) inconsistency in the decoupled scale/shift design — is a training-signal problem first and an architecture problem second.

## Reserve architectural variant (only if E020 implicates the scale pathway)
*Camera-aware scale readout:* log s = MLP([c ; g(f̂, P̃)]) where f̂ is the detached solved focal and g pools the detached normalised relative point map, trained with the zoom-consistency objective, so that the scale pathway can represent the cancellation explicitly instead of inferring zoom from the CLS token. Zero-initialised residual on the original head (identity at init). Its local proxy (C2b, dense-evidence readout without camera input) did not help on small data (+4.0 %, E010), so it is not proposed without new evidence.


## Session 3 addendum (2026-12-19): scope of the negative evidence
No new architecture was implemented. The rejections above are rejections of *particular implementations under particular test conditions* (frozen-encoder small-data screens, a linear probe, a training-free propagation, analyses of existing records). They do not establish that layer-wise decoding, geometry-aware refinement, camera modules, global-local exchange or consistency objectives cannot help when trained end-to-end on a diverse mixture. FINAL_RECOMMENDATION.md section 4 tabulates, per experiment, what level of claim the evidence supports.
