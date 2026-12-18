# Architecture and learning-method candidates

Base model throughout: MoGe-2 (FOUNDATION_MODEL_COMPARISON.md §5). Symbols:

| Symbol | Meaning |
|---|---|
| I | RGB image, H × W |
| F ∈ ℝ^{C×h×w} | fused encoder map at 1/14 resolution: F = Σ_l W_l · T_l, T_l = patch tokens of ViT block l (ViT-L: l ∈ {5, 11, 17, 23}, C = 1024) |
| c ∈ ℝ^C | CLS token of the last selected block |
| P(u) = (x, y, z) | affine-invariant point map at pixel u |
| f̂, t | focal and z-shift recovered from P by the solver (or t at the known focal) |
| s = exp(MLP(c)) | metric scale |
| D(u) = s · (z(u) + t) | metric planar depth (metres) |

## Existing architecture (MoGe-2)

```mermaid
flowchart LR
  I[RGB image] --> E["DINOv2 ViT (patch 14)"]
  E -->|"blocks 5,11,17,23 → 1x1 conv → sum"| F["F (C×h×w)"]
  E -->|CLS of last block| c[CLS c]
  F --> N["Conv neck (×2 upsampling ×4, UV concat)"]
  N --> Ph[points head] --> P["P = (x,y,z) affine-invariant"]
  N --> Mh[mask head]
  N --> Nh[normal head]
  c --> S["MLP → log s"]
  P --> Sol["focal/shift solver → f̂, t"]
  Sol --> D["D = s (z + t)"]
  S --> D
```

Measured weakness (FAILURE_MODE_ANALYSIS §3): under a 1.5× zoom the scale MLP changes log s by −0.12 on average while the relative/shift pathway changes log median(z + t) by only +0.07 under unknown intrinsics (+0.14 with the true focal): metric depth on identical pixels changes by |Δ| = 0.10 (ViT-L) – 0.12 (ViT-B) log, comparable to the full per-image scale error.

---

## Candidate A — GLX: identity-preserving bidirectional global–local exchange

**Mechanism.** K global tokens G ∈ ℝ^{K×d} (G₀ = W_c c, G₁…G_{K−1} learned) exchange information with the patch tokens X = W_in F + W_pos uv:

1. local → global: G ← G + CrossAttn(G, X); G ← G + MLP(G)
2. global → local: ΔX = CrossAttn(X, G)
3. residual injection: F′ = F + W_out ΔX, **W_out = 0 at init** (exact identity, non-zero ∂L/∂W_out at step 0)
4. scale readout: log s′ = MLP_c(c) + MLP_g(G₀), last layer of MLP_g zero-initialised

```mermaid
flowchart LR
  F["F (C×h×w)"] --> X["X = W_in F + W_pos uv  (N×d)"]
  c[CLS] --> G0["G₀ = W_c c"]
  Q["learned queries G₁..G₇"] --> G
  G0 --> G["global tokens G (K×d)"]
  X -->|keys/values| A1["CrossAttn: G ← G + Attn(G, X)"]
  G --> A1 --> M["G ← G + MLP(G)"]
  M -->|keys/values| A2["CrossAttn: ΔX = Attn(X, G)"]
  X --> A2 --> O["W_out ΔX  (W_out = 0 at init)"]
  F --> Plus(("+")) 
  O --> Plus --> F2["F′ → MoGe neck"]
  M --> R["MLP_g(G₀) (zero-init)"] --> L["log s′ = MLP_c(c) + MLP_g(G₀)"]
```

Tensor shapes (ViT-B, 1200 tokens, 4:3 image): F 768×30×40, X 1200×256, G 8×256, attention cost O(N·K·d) = 1200·8·256 ≈ 2.5 M MACs per head-pass (negligible vs the ViT). Parameters: 1.71 M (ViT-B, d = 256), ≈ 1.9 M (ViT-L) — 1.6 % / 0.6 % of the model.

**Challenge to the idea.** The ViT encoder already performs global self-attention in every block; the fused map and the CLS token are globally contextualised. GLX therefore cannot add *information*; it can only re-route it (dense evidence into the scale readout; a compact global summary into the decoder). Expected benefit is small unless the scale readout is the bottleneck. Existing models with equivalent functionality: UniDepth(V2) camera-conditioned attention in the decoder; SAM-style two-way decoders; UniScale's token-aggregating scale head; X-Lens calibration tokens.

**Ablations.** C2 = exchange only (no scale readout); C2b = scale readout only (one-way, F unchanged); B2 = parameter-matched local residual convolutions (no global exchange).

## Candidate B — Hierarchical metric field (identifiable global + regional scale)

D(u) = s · exp(r(u)) · (z(u) + t), with r = r_max · tanh(·) predicted on an 8 × (8·W/H) grid from the neck's second level, bilinearly upsampled, and **re-centred so that its mask-weighted mean is exactly 0**: Σ_u w(u) r(u) = 0. Hence r cannot duplicate the global scale (identifiability) and |r| < 2 r_max (r_max = 0.25) bounds its distortion of relative geometry. Zero-initialised output → identity at init. 148 k parameters (ViT-B).

Relation to published work: FoundationGeo predicts an unconstrained pixel-wise scale field and reports 20.1 → 19.3 → 18.8 (global → field → field + field losses) at 5 % data. The zero-mean, low-rank constraint is the only difference. Measured motivation: outdoor far-range compression (−0.03 to −0.12 log at 40–80 m). High risk of repeating the small-data failure if trained on small data; at scale it is likely to reproduce FoundationGeo's (published) gain.

## Candidate C — Complementary multi-teacher distillation

Student supervised by property-specific teachers (scale from the best-scale teacher, shape from the best-shape teacher, boundaries from the sharpest). **Measured evidence against it as a primary direction:** per-image scale errors correlate at median 0.84–0.85 across five architecture families on HAMMER; an all-member committee was 35 % *worse* in |log-scale| than the best single model under known K; shape specialisation exists (UniDepthV2 best shape, worst scale) but shape error is 5–10× smaller than scale error indoors. Circularity risk: teacher training sets overlap evaluation sets (DA3 on DDAD). Status: **not selected**; retained as a data-engine option (pseudo-labels for unlabeled images) for a later stage.

## Candidate D — Cross-view metric supervision

Train a single-view student with losses from multiple posed views. Metric information must come from metric poses (VIO/LiDAR/GT) or depth sensors; scale-free poses only give *relative* scale consistency. Tested in V6 S5/E0 with sparse ARKit views: consensus labels INCONCLUSIVE (coverage 21 %), point estimates on the failure side; metric-pose arm +244 %. Overlap with Depth Pro 2 (multi-view self-consistency with GT poses), Scale4D, StableDepth, EpiDistill. Status: **deferred** — not locally testable (no posed data), weak prior evidence, crowded prior work.

## Candidate E — Camera-consistent metric scale (zoom-equivariance objective)

**Mechanism (training objective, architecture-neutral).** For an image I and its central zoom I_k (crop 1/k and resize back; focal × k, depth unchanged), penalise the change of predicted metric depth on corresponding pixels:

L_zc = ( log median_{u∈W} D(I)(u) − log median_{u′} D(I_k)(u′) )²,

where W is the crop window and both D use the model's own detached focal/shift solve — **no labels**. It can therefore be applied to any unlabeled image (and to the zoom/crop augmentations already present in the MoGe recipe). Combined with the standard supervised losses.

**Measured motivation:** E001 (|Δ| 0.10–0.12 log; zoomed-view scale error +50 %); FoundationGeo's focal-coverage finding (published). **Closest prior work:** UniDepth's geometric invariance loss (feature-level, camera-prompted); self-supervised multi-resolution consistency (e.g. RA-Depth [K]); Depth Pro 2 multi-view consistency with GT poses.

**Risk.** A consistency loss can be satisfied by making the scale *insensitive to content* (collapse toward a constant) — must be monitored by accuracy, not only by consistency. Under unknown intrinsics, perfect zoom-invariance requires the focal estimate to scale exactly with zoom; the objective pushes the relative/shift and scale pathways to cancel.

## Candidate F (additional) — Multi-layer skip fusion into the neck
Replace the single summed 1/14 map by DPT-style multi-resolution skips (or MetricAnything's inverted skips). Published (DPT, MetricAnything); expected to help detail, not scale; not locally testable (requires full retraining of the neck). **Not selected.**

## Candidate G (additional) — Distributional scale head
Probability distribution over log-scale bins (AdaBins-style; the project's original V1/V2 ideas were compatibility scores, not probabilities). V6 measured: distributions carry information (NLL 2.51 vs 3.04) but do not improve point decisions; abstention never helped. **Not selected** for accuracy; can be added as an output for uncertainty.

---

## Pre-screen assessment (before local results)
| Criterion | A: GLX | B: field | C: multi-teacher | D: cross-view | E: zoom-consistency |
|---|---|---|---|---|---|
| Expected accuracy gain | small | small–moderate (outdoor) | small (shared errors) | unknown | moderate on camera-shifted data |
| Expected cross-domain generalisation | unclear | unclear | bounded by teachers | unclear | **targets a camera shift** — the published dominant OOD failure |
| Experimental motivation | weak (ViT already global) | measured far-range compression | measured: **against** | V6 E0 against | **measured mechanism** |
| Novelty | low | low (FoundationGeo) | low | crowded | moderate / uncertain |
| Implementation complexity | low | low | high (teacher inference) | high | low |
| Training compute | +~1 % | +~0 % | high (teachers) | high (sequences) | +1 forward per pair |
| Inference compute | +~1–2 % | ~0 | 0 (single student) | 0 | **0** |
| Checkpoint compatible (identity at init) | yes | yes | yes | yes | n/a (objective) |
| Controlled ablations | yes (C2, C2b, B2) | yes | hard | hard | yes (weight 0 vs >0) |
| Locally testable | feasibility + weak accuracy | feasibility + weak | no | no | **mechanism yes** (label-free metric) |
| Risk of repeating V5/V6 failure | medium | **high** (learned correction) | medium | medium | low–medium (label-free) |

Selected for local implementation and screening: **A (C1, ablations C2, C2b)**, **B (C3)**, **E (C4)**, with controls **B0, B1, B2**.
