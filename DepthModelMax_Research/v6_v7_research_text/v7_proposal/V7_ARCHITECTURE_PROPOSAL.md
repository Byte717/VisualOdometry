# DepthModelMax V7 — Clean-Slate Architecture Proposal (contingency design)

**File:** `DepthModelMax_Research/v7_proposal/V7_ARCHITECTURE_PROPOSAL.md`
**Date:** 2026-12-18
**Status:** design only. V6 remains the active campaign. Nothing here changes V6.

**Restrictions honoured in this session:**
- No V6 source or research file was modified.
- No training, no inference, no MPS.
- No dataset or weight downloads, no package installs.
- No confirmation or final partition was read, and nothing was committed or pushed.
- The running V6 process (`session5/src/fetch_ark_e0.py`, V6 experiment E0) was not touched.
- All new numbers come from CPU analysis of existing train/dev outputs. The code is in Appendix A.
- Temporary files: one intermediate pickle in the OpenCode temp directory, deleted after use. No permanent code, table or figure was created.

## Evidence labels

| Label | Meaning |
|---|---|
| **[M]** | Measured V4–V6 project result (file cited in §13) |
| **[R6]** | Re-analysis from `V6_INDEPENDENT_STRATEGIC_REVIEW.md` (CPU, existing outputs) |
| **[R7]** | New CPU analysis in this session on existing outputs (Appendix A) |
| **[Lit]** | Literature, with source and verification status in §13 |
| **[Math]** | Derivation given in the text |
| **[Inf]** | Plausible inference, not tested |
| **[Hyp]** | Untested hypothesis |
| **[Judg]** | Reviewer judgement |

**Units and conventions** (identical to V6):
- Depth is planar *z* in metres.
- **U** = unknown intrinsics; **K** = known intrinsics.
- *y\** is the AbsRel-optimal log-scale correction of a view, an oracle quantity. Positive *y\** means the prediction is too near.
- The "committee" is the per-pixel geometric mean of MoGe-2 ViT-L and FoundationGeo-1.1.

---

## 1. Summary

**What V7 is.** V7 changes **what the network is asked to learn**.

- Every V4–V6 model learned a *view-dependent* quantity: metric depth, or a per-image scale correction. It was supervised with per-image depth labels.
- V7 instead learns **view-invariant physical quantities**:
  - the metric height above the supporting floor or ground of horizontal surfaces (tabletops, counters, seats, kerbs, ceilings);
  - the metric dimensions of object instances;
  - the gravity direction.
- Labels for these come from gravity-aligned 3D data, 3D object annotations, sourced physical standards and language-model world knowledge. None of these labels depends on the camera, the viewpoint or the capture rig.
- Metric depth is then **computed** by a small differentiable solver, the *Metric Reconciliation Layer* (MRL). It reconciles those predictions with the camera rays and the relative geometry of a frontier model. The result is fused, by learned uncertainty, with a conventional implicit metric pathway.
- Single image at inference. *K* is used when known and estimated when not.

**Why this mechanism.**
- V6 showed that learned scale corrections absorb **camera-family and dataset offsets**: dataset identity is decodable at 0.98, and every learned head regressed on held-out ARKitScenes by +18…+118 % [M].
- A view-invariant target removes that shortcut by construction. The height of a kitchen counter does not change with the camera, the viewpoint, the sensor or the dataset.
- Projective geometry, which *does* depend on camera and viewpoint, is computed analytically, not learned.
- The same principle has measurably improved cross-setup generalisation in narrower settings:
  - BEVHeight: height-to-ground instead of depth for roadside cameras [Lit];
  - GVDepth: canonical vertical-position plus object-size fusion across driving rigs [Lit];
  - CHARM3R: regressed and ground-based depth have *opposite* error trends under camera-height change, so averaging them generalises [Lit].
- V7 generalises the principle to all scenes, all cameras and dense metric depth.

**Independence from V6.**
- V7 uses no multi-view data, no poses and no consensus labels.
- Its information channel is physical-world knowledge, which is different from V6's.
- Its central hypothesis remains testable and viable if V6's consensus distillation (E0/E2) and metric-pose supervision (Session 5) fail. Metric-pose supervision has in fact already failed its Phase-2 criteria: label-free absolute-scale correlation with the oracle was −0.08…0.21 on AV2 [M, Session 5].
- §10 lists which V6 outcomes would also count as evidence against each V7 component.

**What the evidence says right now: unfavourable for the simplest form of the idea.** [R7]

I measured hand-engineered explicit object rulers in the committee's geometry on this project's data. The test used *oracle* object localisation and oracle gravity: projected 3D cuboids on AV2, and GT-measured visible extents on SUN.

1. **The rulers are noisier than the committee's implicit scale.**

   | Data | Ruler error with oracle object size (robust SD) | With category-prior size (robust SD) | Implicit scale, per-view robust error |
   |---|---|---|---|
   | Argoverse 2 | 0.097 per view; per object 0.125, bias +0.13 | 0.127 | 0.050 (committee) |
   | SUN/TUM (oracle visible extents) | 0.083 | — | 0.067 (ViT-L, K regime) |

2. **They carry almost no linear information about the correction the committee needs.**

   | Data | corr(ruler-implied correction, oracle correction *y\**) | Spearman |
   |---|---|---|
   | AV2, 884 views | 0.06–0.08 | 0.23–0.33 |
   | SUN/TUM, 37 views | −0.02 | 0.39 |

   - Fusing them with the committee does not help on AV2, even after leave-one-log-out bias correction.
   - The positive error correlation with the committee (+0.28 SUN, +0.43 AV2) is about what a non-informative cue would produce. It is **not** evidence of complementarity.

3. **Caveats.**
   - AV2's per-view target is itself noisy: its *y\** moves by sd 0.07–0.13 under GT-support re-weighting [M, ITR-07].
   - The dense-GT SUN sample is tiny.
   - For well-resolved vehicles the measurement noise falls to 0.06, and size uncertainty (0.15 with category priors) then dominates.

**Therefore.** The simplest version of the idea is not supported on our data: object rulers with hand-engineered measurement. For V7 to be worth building, three things must be shown:
- *plane-level* quantities can be measured precisely in current relative geometry: support-surface heights, ceiling, kerbs, lanes. **X1**, zero training.
- *learned, image-conditional* physical targets transfer across camera families without family offsets. **X2.**
- the explicit pathway adds information beyond the implicit one at matched data. **X3.**

None of these is shown yet.

**Verdict on convincingness** [Judg]. V7 has a scientifically defensible reason to exist:
- a different, view-invariant learning target, which removes the camera/dataset-offset shortcut that defeated V4–V6;
- a different information channel (physical-world knowledge);
- literature support in fixed-camera driving, plus a recent large-scale gain from physical rulers used as *labels* (MAGE).

It is **not yet a convincing design**. The only direct measurements of explicit physical cues on our data are negative on both precision and information content. Implementation beyond two cheap tests is not justified:
- **X1**, zero-training oracle and category-height reconciliation;
- **X2**, frozen-feature leave-one-family-out (LOFO) transfer of physical targets versus depth-scale targets.

**Cheapest test of the central hypothesis: X2.**
- Train identical small heads on identical frozen features, under the V6 LOFO protocol, to predict either (a) the per-image depth scale or (b) support-surface heights and object sizes.
- The central hypothesis predicts that (b) shows no family-offset learning on held-out families. (a) is already known to show offsets of up to 0.19 log.
- X2 also predicts that the fused metric pathway improves the LOFO composite.
- MacBook scale: a few days of engineering, ≈ 1–2 h of MPS feature extraction, minutes of CPU head training, small label downloads, no GPU.

---

## 2. Evidence that constrains V7

### 2.1 What V4–V6 established (summarised; details in the V6 reports and the strategic review)

| Finding | Value | Source |
|---|---|---|
| Learned corrections improve in-distribution and fail across camera families | ≥ 9 mechanism classes; ARKit +18…+118 %; LOFO best = constant (−3.8 %) | [M] S1–S4, V4/V5 |
| Dataset identity decodable from frozen tokens | 0.98 balanced accuracy | [M] S2 |
| Camera-numbers-only head reproduces 80 % of the in-distribution gain, then fails LOFO | −15.4 % in-dist; +1.3 % LOFO | [M] S2 |
| Scale-error variance is mostly within-scene (view-level) | Ensemble: family 8 % / scene 23 % / view 70 % (U) | [R6] |
| View-level error is shared by foundations, content-dependent and not explained by simple view statistics | Within-scene corr of view deviations ViT-L vs FG 0.42–0.78; \|corr\| with predicted median depth ≤ 0.10 | [R6] |
| Known intrinsics remove only part of the error | Ensemble −15.2 %; 75 % of scale variance persists under K | [M] S3, [R6] |
| Metric-pose cross-view labels do not recover absolute scale per pair | corr −0.08…0.21 (AV2); AbsRel +36…+100 % when applied | [M] Session 5 |
| Relative scale between views is recoverable | corr 0.74–0.86 | [M] Session 5 |
| Consensus labels (V6 primary): realistic audit E0 | **Running at the time of writing; no result** | V6 `session5/e0/` |
| Hand-sourced object-size priors: coverage | 3.7 % of views for 3 sourced categories; predicted-side valid instances in 38/134 balanced views (ARKit 1/24, AV2 0/24) | [M] S3 |
| Plausible GT floor visible | 74 % of views pooled; ARKit 46 %, AV2 94 %, SUN sensors 34–69 % | [M] S3 `gravity_vs_gt_floor.csv` |
| Relative geometry is already good | Scalar-aligned AbsRel ≈ 0.02 (ARKit), 0.045–0.05 (dev) | [M] |
| Outdoor error is largely not global scale | AV2: scalar oracle removes 21 % of error; > 40 m compressed 4–10 % | [R6] |

### 2.2 New analysis X0: explicit physical rulers versus the implicit scale [R7]

**Question.** Is explicit physical evidence, measured in the committee's own geometry, (a) precise and (b) complementary?

**X0-a: SUN RGB-D / TUM** (S3 detections, n = 37 views, 97 instances, ViT-L, K regime).
- Each instance's *GT-measured visible extent* is taken as an oracle size. This is the best case for size knowledge.
- The implied correction log(e_GT/e_pred) is compared with the view's oracle *y\**.

| Per-view estimate | median \|error\| | robust SD | RMS |
|---|---|---|---|
| Foundation as is (\|*y\**\|) | 0.069 | 0.067 | 0.091 |
| Ruler (median of instances) | 0.049 | 0.083 | 0.331 (6/37 views with \|correction\| > 0.3) |
| Fused 0.5·ruler (clipped ±0.3) | 0.050 | 0.056 | 0.109 |

corr(*c*, *y\**) = −0.02 (Spearman 0.39). The information-content table below interprets this.

**X0-b: Argoverse 2** (all 1,275 train/dev views).
- Object localisation: GT 3D cuboids projected to 2D hulls. This is *oracle localisation*.
- Committee dense depth (session-3 half-resolution maps); depth-mode gating; vertical extent along the true ego "up".
- Prior size: median height of the category in the **other** logs (leave-one-log-out).
- Coverage: 884 views with ≥ 1 valid object; 2,635 objects (1,669 cars, 817 pedestrians, 90 buses, 59 large vehicles).

| Subset | Oracle-size error vs *y\**: median / robust SD | Category-prior size: median / robust SD | View *y\** robust SD |
|---|---|---|---|
| All objects | +0.133 / 0.125 | +0.142 / 0.171 | 0.054 |
| ≥ 1,000 dense pixels | +0.074 / 0.062 | +0.086 / 0.146 | 0.052 |
| Cars ≥ 1,000 px | +0.078 / 0.059 | +0.083 / 0.160 | 0.049 |
| Per view (median of objects; 3.0 objects/view) | robust 0.097, RMS 0.382 | robust 0.127 | robust 0.050, RMS 0.155 |

**Information content of the ruler-implied correction *c*** (does it predict the needed correction *y\**?):

| Data | Pearson corr(*c*, *y\**), oracle / prior sizes | Spearman, oracle / prior | Within-log Pearson |
|---|---|---|---|
| AV2 per view | 0.07 / 0.06 | 0.33 / 0.23 | 0.07 / 0.06 |
| AV2 per object, ≥ 1,000 px | 0.08 / 0.04 | — | — |
| SUN/TUM per view | −0.02 | 0.39 | — |

**Fusion with the committee** (per view, AV2):

| Variant | Robust error |
|---|---|
| Committee alone | 0.050 |
| w·*c*, w = 0.25–0.5 | 0.056–0.078 |
| Same, after leave-one-log-out bias correction | 0.056–0.067 (oracle sizes), 0.061–0.078 (prior sizes) |

Restricting to views with ≥ 3 objects (423 views) does not change the conclusion.

Error correlation between ruler estimate and committee estimate (errors *c* − *y\** and −*y\**): +0.28 (SUN), +0.43 (AV2). For a cue that carries no information about *y\**, this correlation is σ_y/√(σ_c² + σ_y²), about +0.45 on AV2. **The observed value is therefore consistent with an almost uninformative cue, not with complementary information.**

**What X0 shows.**
1. **Hand-engineered extent measurement is biased and noisy.** There is a +0.07…+0.13 bias (extents measured short) and robust SD 0.06–0.12 even with oracle object sizes and oracle localisation.
2. **Category priors are too broad.** For cars the prior-size scatter (0.15–0.17) is about 3× the committee's per-view error.
3. **Ruler-implied corrections carry almost no linear information about *y\**.** There is weak rank information (Spearman 0.23–0.39).
4. **Caveats limit the strength of this negative.**
   - AV2's per-view *y\** is a noisy target: sparse-LiDAR support re-weighting moves it by sd 0.07–0.13 [M, ITR-07], so *any* cue would correlate poorly with it.
   - The dense-GT SUN sample has 37 views.
   - ARKitScenes, the best dense-GT family, could not be tested because its 3D box annotations are not local.
5. **Design constraints for V7:**
   - object rulers are demoted to a secondary site type;
   - an image-conditional size predictor would need ≲ 0.05 log uncertainty;
   - measurement must be learned or plane-based, not endpoint-based;
   - dense *plane-level* quantities (support heights, ceilings, kerbs, lane widths) are the only site type with a plausible precision argument. **They are untested: X1.**

X0 is a measurement of a crude, oracle-localised explicit pathway. It establishes difficulty. It neither refutes nor supports learned plane-level measurement.

### 2.3 External evidence most relevant to V7 (verified 2026-12-18; §13)

| Work | Relevance |
|---|---|
| **MAGE** (arXiv 2612.17342, 2026-12) | Closest prior art. A VLM agent finds "accidental rulers", retrieves size distributions from the web and fuses them into a MAP global scale. It labels 100K frames from 2.3 M clips (acceptance ≈ 7–18 %) and trains a *global scale branch* on frozen MoGe-3 geometry. Reported average AbsRel 24.2 % below MoGe-2 on 7 benchmarks. **Physical evidence is used offline as labels and then amortised.** |
| **GVDepth** (ICCV 2025) | Driving. A vertical-position canonical representation plus an object-size cue, fused probabilistically, generalises across five datasets from single-dataset training. Vertical cue beat size cue in 18/25 train/test pairs; fusion beat size in 24/25 |
| **BEVHeight** (CVPR 2023); **CoBEV**; **CHARM3R** (ICCV 2025) | Height-to-ground is more robust than depth under extrinsic change. Height and depth are complementary. Regressed and ground-based depth extrapolate in opposite directions with camera height |
| **Omni3D / Cube R-CNN** (CVPR 2023) | 234k images, 3 M metric 3D boxes, 98 categories, six source datasets. "Virtual depth" for intrinsics invariance |
| **DepthLM** (ICLR 2026 oral) | Standard VLMs reach expert metric-depth accuracy with focal unification and sparse text supervision. Image diversity matters more than label density. Without focal unification, VLMs cannot separate cameras |
| **MetricAnything**; **FoundationGeo**; **DA3**; **Depth Pro 2**; **DIMED** | Data scale and diversity move metric accuracy. Focal coverage matters. Remaining failures are mostly scale, shared across models and content-dependent ("empty table"; poster walls) |
| **MD2E** (CVPR 2026); **UniDAC** (CVPR 2026); **MQ-Depth** (MM 2026) | Edge-spectrum scale proxy; relative depth plus spatially varying scale; MLLM semantic-physical priors in a diffusion transformer |

**Implication.** Every component of V7 has precedent:
- invariant targets: BEVHeight/GVDepth;
- object metric sizes: Omni3D/MAGE;
- probabilistic cue fusion: GVDepth/MAGE;
- spatially varying scale: FoundationGeo/UniDAC.

V7's possible contribution lies in three places:
1. using **view-invariant physical quantities as the primary learning target for general (indoor + outdoor, any camera) dense metric depth**, with an **online** differentiable reconciliation (not only offline labelling as in MAGE);
2. **controlled evidence**, at matched data and backbone, that this beats amortised regression on unseen camera families;
3. **standards-based label harmonisation**.

No novelty is claimed beyond what the matched experiments demonstrate.

---

## 3. The ideal learning problem

### 3.1 Variables

| Symbol | Meaning | Units |
|---|---|---|
| *I* | RGB image, H × W | — |
| *s* | The physical scene: geometry, semantics, physical attributes | — |
| ν | Capture nuisance: intrinsics *K*, camera pose relative to the scene (height above support *H_c*, pitch, roll), sensor, processing, dataset protocol | mixed |
| *I* = Γ(*s*, ν) | Image formation | — |
| *u*, *r(u)* = *K*⁻¹[u;1] | Pixel and its ray (*r_z* = 1) | —, — |
| *D(u)*, *X(u)* = *D(u) r(u)* | Planar depth and metric 3D point (camera frame) | m |
| *X̂(u)*, ẑ(u) | Relative 3D point and depth, defined up to a global scale λ: *X* = λ*X̂* | — |
| *g* | Unit "up" vector in the camera frame (gravity) | — |
| *ŷ(u)* = ⟨*X̂(u)*, *g*⟩ | Relative height of a point relative to the camera | — |
| *H_c* | Metric height of the camera above the dominant support (floor/ground) | m |
| *h(u)* = λ*ŷ(u)* + *H_c* | Metric height of a point above the support | m |
| *S_o*, ê_o | Metric and relative vertical extent of object instance *o* | m, — |
| *a(s)* | Any **intrinsic** physical attribute: support heights of surfaces, object dimensions, standard spacings | m |
| ℓ = log λ | Log scale | log m |

### 3.2 What is observable and what requires learned priors [Math]

1. **Similarity invariance.** Γ(*s*, ν) is unchanged when the scene and the camera translation are scaled by λ. Absolute scale λ is never observable from projective geometry. Knowing *K* does not change this.
2. **Observable without metric priors**, given strong learned shape priors:
   - relative 3D shape *X̂* (frontier scalar-aligned AbsRel ≈ 0.02–0.05 [M]);
   - the gravity direction *g* (vertical lines, horizon, floor normals);
   - the focal length (perspective, up to the shape-error limit);
   - semantic identity of surfaces and objects;
   - **ratios** of physical quantities within one image, for example table height / door height = ê_table/ê_door. Ratios are λ-free.
3. **Requires learned priors:** λ itself. Every prior-based route to λ is one of three types:
   - **(P1) intrinsic-attribute priors** p(*a* | appearance of the entity). Properties of the *world*: doors, counters, cars, seats, kerbs, ceilings.
   - **(P2) capture priors** p(ν | image). Properties of the *capture protocol*: typical camera height, distance to subject, pitch, focal length of a dataset's rig.
   - **(P3) gist priors** p(λ | scene type). A mixture of P1 and P2.
4. **Converting a prior into scale.** Any intrinsic attribute fixes the scale through a measurement in relative geometry, λ = *a*/â (for example *S_o*/ê_o, or (*h*₁ − *h*₂)/(*ŷ*₁ − *ŷ*₂)). P2 priors fix it through, for example, λ = *H_c*/(−*ŷ*_floor).

### 3.3 Why depth-supervised models learn the wrong prior [Math + M]

For training distribution *P*(*s*) *P*_train(ν | *s*), the regression optima are

$$f_D^*(I)=\mathbb E_{P_{\text{train}}}\big[d(s,\nu)\mid I\big]=\int d(s,\nu)\,p_{\text{train}}(s,\nu\mid I)\,ds\,d\nu,\qquad f_a^*(I)=\int a(s)\,p(s\mid I)\,ds .$$

- *f_D\** integrates the **capture posterior** *p*_train(ν | *I*). With dataset identity decodable at 0.98 [M], that posterior concentrates on the training dataset's capture protocol: camera height, distance distribution, focal, sensor biases.
- On a new camera family, *P*_test(ν) ≠ *P*_train(ν). *f_D\** then applies the wrong protocol prior. This is exactly the V6 failure: heads applied +0.10…+0.19 log on ARKit, whose true offset was +0.008 [M].
- *f_a\** depends on ν only through how well the image identifies the entity. It does **not** depend on the capture protocol, because *a(s)* does not.

**Proposition (informal)** [Math]:
- If (i) the entity is recognisable under the test capture conditions, (ii) the attribute labels are free of capture-dependent bias, and (iii) â is measured analytically from relative geometry, rays and gravity, then the scale λ = *a*/â has **no learned dependence on ν**.
- Its error comes only from attribute uncertainty σ_a, measurement noise σ_m, and coverage.

This is a target-choice route to invariance, rather than a penalty-based one. Penalty-based routes (IRM/DRO-style, identifier removal) were tested in V6 and failed [M].

**Where the proposition breaks:**
- Labels derived from biased sensors carry the bias. Remedy: standards-based harmonisation (§7.3).
- Entity populations differ across regions and cultures (office desks versus dining tables).
- Measurement noise σ_m may be large. X0 says it is large for endpoint-based object extents.
- Scenes without measurable entities fall back to P2/P3.

### 3.4 Precision budget: when can explicit physics beat the implicit scale? [Math]

Take *k* physical cues with per-cue log-scale error variance σ_c² = σ_a² + σ_m² and pairwise error correlation ρ_c. The explicit estimate has variance

$$\sigma_e^2=\sigma_c^2\Big(\rho_c+\frac{1-\rho_c}{k}\Big).$$

Fused with the implicit estimate (σ_i, error correlation ρ_ei), the optimal combination has

$$\sigma_f^2=\frac{\sigma_e^2\sigma_i^2(1-\rho_{ei}^2)}{\sigma_e^2+\sigma_i^2-2\rho_{ei}\sigma_e\sigma_i}.$$

**Worked numbers.**

| Setting | Inputs | σ_e | Fused σ_f | Implicit alone |
|---|---|---|---|---|
| Measured (X0, AV2 cars, category priors) | σ_a ≈ 0.15, σ_m ≈ 0.06–0.12, ρ_c ≈ 0.37 (S3 shared-object error [M]), *k* = 3 | ≈ 0.12–0.14 | ≈ 0.046–0.047 (ρ_ei = 0; optimistic, since X0 suggests the cue is nearly uninformative) | 0.050 |
| **Required for V7 to matter** | σ_a ≤ 0.05 (image-conditional), σ_m ≤ 0.04 (plane-level), *k_eff* ≥ 3, ρ_c ≤ 0.3; σ_i ≈ 0.09 (ARKit-like) | ≈ 0.045 | ≈ 0.040 (ρ_ei = 0) | 0.09 |

- With measured inputs, fusion gives essentially nothing, as observed.
- With the required inputs, fusion gives about −55 % scale error on structure-rich views.

These requirements are the falsifiable intermediate targets of X1 and X2.

### 3.5 The ideal representation and supervision

| Element | Role | Supervision | New information? |
|---|---|---|---|
| Relative geometry *X̂* | Shape, measurement substrate | Inherited from a frontier model plus affine-invariant losses | No (already solved) |
| Rays / focal | Projective geometry | Known *K*; otherwise estimated | Partly |
| Gravity *g* | Defines heights | IMU/scan gravity, synthetic | Yes (cheap, accurate) |
| **Support-height field *h(u)*** at horizontal "sites" | Intrinsic P1 attribute | Gravity-aligned 3D data; standards | **Yes** |
| **Object-dimension field *S(u)*** | Intrinsic P1 attribute | 3D boxes (Omni3D-class), scan instances, VLM size priors | **Yes** |
| Implicit gist/scale prior | Fallback for structure-poor views | Harmonised depth labels, NLL | Partly (P2-contaminated) |
| Explicit reconciliation (MRL) | Computes λ, depth warp, focal and camera height from the above | End-to-end through depth loss | — |

Counterfactual supervision is used only where the counterfactual is *exact*: the same physical point rendered under different camera height, pitch, focal or crop must receive the same *h* and *S*. Scene-scale counterfactuals are excluded; they are image-invariant (§3.2).

**What V7 deliberately does not do** (tested negative in V6):
- invariance or equivariance penalties on depth-scale outputs;
- learned focal consensus;
- identifier removal;
- robust/DRO objectives on small cohorts;
- post-hoc scale heads on frozen features trained with depth labels.

---

## 4. Competing V7 designs

Five concepts follow. A–D are developed in full; E is brief.

### Concept A — Physical-Quantity Fields with a Metric Reconciliation Layer (PQF-MRL), fused with an implicit pathway

| Aspect | Content |
|---|---|
| **Mathematical foundation** | §3.2–3.4: learn intrinsic attributes (P1); compute λ analytically; fuse with the implicit prior by uncertainty |
| **Information available** | Appearance, mapped to intrinsic attributes learned from 3D-world labels, standards and VLM priors. Relative geometry, rays and gravity, computed. Implicit gist prior |
| **Metric inference mechanism** | Robust MAP over θ = (ℓ, β, φ, *H_c*, γ): log scale, depth-warp exponent, log-focal correction, camera height, gravity correction. Reconciles predicted heights and sizes with relative geometry; prior from the implicit pathway (§6) |
| **Architecture** | Geometry encoder (FoundationGeo-initialised DINOv3 ViT-L); language-aligned semantic encoder (SigLIP2-class); gated cross-attention fusion; dense heads (relative geometry, gravity, site probabilities, heights, sizes, endpoint votes, implicit scale); MRL (no parameters) |
| **Training data** | Gravity-aligned metric 3D (scans, synthetic); 3D boxes (Omni3D-class); harmonised depth; counterfactual renders; unlabeled images for self-training |
| **Supervision / objectives** | Heteroscedastic NLL on heights, sizes and gravity; invariance on exact counterfactual pairs; end-to-end depth loss through the MRL; uncertainty calibration |
| **Expected generalisation** | Robust to camera/protocol shift on structure-rich views (floor/ground plus horizontal surfaces: 46–94 % of views by family [M]); equal to the implicit pathway elsewhere |
| **Failure modes** | Measurement noise (X0); population shift of furniture and vehicles; gravity failures (GeoCalib on ARKit only 57.7 % within 15° [M]); multi-level scenes; close-ups without support; label bias from sensors |
| **Closest research** | GVDepth, BEVHeight/CoBEV/CHARM3R (driving/roadside); Omni3D/Cube R-CNN (metric boxes); MAGE (rulers as labels); Hoiem 2006 and Single View Metrology in the Wild (camera height plus objects); FoundationGeo/UniDAC (spatial scale) |
| **Potential contribution** | View-invariant physical targets as the primary metric pathway for *general* dense metric depth; online differentiable reconciliation jointly with focal, gravity and depth warp; matched-control evidence against amortised regression on the same physical labels; standards-based label harmonisation |

### Concept B — Image-free metric world prior ("scale by plausibility")

| Aspect | Content |
|---|---|
| **Mathematical foundation** | ℓ\* = argmax_ℓ log *p*_world(e^ℓ *X̂*, semantics) + log *p*(ℓ \| *I*). *p*_world is learned **without images** from metric 3D scene data, rendered as partial single-viewpoint point clouds with *randomised* virtual cameras |
| **Information** | The metric statistics of 3D layouts: room heights and widths, furniture arrangement, street cross-sections, building storeys. Learned from 3D data that has no capture-protocol confound |
| **Mechanism** | A point-cloud network Φ takes a normalised, semantically labelled partial cloud and outputs *p*(ℓ). It is trained by random global rescaling (target = log of the applied scale) plus a noise model of monocular relative-geometry errors (depth warp, smoothing, holes) |
| **Architecture** | Point Transformer-class backbone (≈ 50–100 M), semantic one-hot plus normals as inputs, a distribution head over ℓ (and β). At test time: committee relative cloud plus 2D semantic segmentation lifted to 3D |
| **Data** | Indoor: HM3D/Matterport3D/ScanNet(++)/3D-FRONT/Structured3D/ProcTHOR-class. Outdoor: procedural cities, LiDAR maps (KITTI-360/Waymo-class), map statistics. Access and licences must be checked |
| **Supervision** | Synthetic rescaling only. No image–depth pairs |
| **Expected generalisation** | Immune to image and camera confounds by construction. Sensitive to the 3D-data domain gap and to monocular shape errors |
| **Failure modes** | A dollhouse has the same proportions as a house, so scale comes only from semantics-conditioned size statistics. Partial views carry little layout. Outdoor 3D data is scarce. The noise model may mismatch real errors |
| **Closest research** | Layout priors (ATISS, DiffuScene, LEGO-Net), holistic scene understanding (Total3DUnderstanding), semantic scale priors in SfM. I found no image-free metric prior used for monocular metric depth: **insufficient evidence for novelty** |
| **Potential contribution** | A metric prior free of capture-protocol confounds, with error structure plausibly different from image foundations |

### Concept C — Language-grounded metric inference (VLM-native)

| Aspect | Content |
|---|---|
| **Mathematical foundation** | *p*(ℓ \| *I*) from a VLM's world knowledge. Either (C1) the VLM outputs calibrated size distributions for referenced entities, which feed an MRL-like fusion, or (C2) the VLM directly emits metric depth at visually prompted points (DepthLM) and is fused with frontier relative geometry |
| **Information** | Web-scale language and vision knowledge of sizes, including product-level identity (car models, furniture lines) |
| **Mechanism** | Visual prompting, focal unification (DepthLM's essential ingredient), sparse supervision. Size queries per detected entity |
| **Architecture** | 3–12 B VLM; frontier geometry; fusion via MRL |
| **Data** | Sparse depth points (DepthLM: one labelled pixel per image suffices); size QA from 3D boxes; VLM-proposed size intervals (MAGE) |
| **Expected generalisation** | Language priors are camera-agnostic, but VLMs need focal unification to separate cameras [Lit, DepthLM] |
| **Failure modes** | Hallucinated sizes; pixel-grounding errors; MAGE's 7–18 % acceptance suggests most images lack usable rulers; large inference cost (not a constraint); licences |
| **Closest research** | DepthLM, MAGE, MQ-Depth, UniMetric, RSA/TR2M |
| **Potential contribution** | Mostly engineering, unless used as a size-knowledge source inside Concept A |

### Concept D — De-confounded end-to-end direct metric foundation (conventional; also the control)

| Aspect | Content |
|---|---|
| **Mathematical foundation** | Canonical-camera metric depth (Metric3D/DepthLM focal unification); dataset-level nuisance offsets as latent variables absorbed during training only (mixed effects); family-balanced massive data |
| **Information** | Same as the frontier: depth labels from many sources |
| **Mechanism** | Amortised regression |
| **Architecture** | FoundationGeo-style (DINOv3 ViT-L, point map, scale field) |
| **Data** | MetricAnything-scale corpora (10⁶–10⁷ images) |
| **Expected generalisation** | Follows data diversity (scaling trend [Lit]) |
| **Failure modes** | No new information. Offsets are absorbed only to the extent they are dataset-level. V6 ITR-02 offsets at head scale did not help [M] |
| **Closest research** | MetricAnything, FoundationGeo, UniDepthV2, Metric3D v2 |
| **Role in V7** | **The matched control** (same backbone, same images, depth labels only). Not a research bet |

### Concept E — Generative posterior over metric scenes (brief)

A conditional diffusion model samples multiple metric hypotheses, which are scored by physical plausibility (Concept A or B scores). It gives multimodality and sharp detail (MQ-Depth [Lit]), but **adds no new metric information by itself** and is expensive.

**Rejected as primary:** complexity without an identified information gain. A sampler over ℓ is retained implicitly through the MRL posterior.

---

## 5. Comparison and selection

Scores are reviewer judgement [Judg], 1–5 (5 = best).

| Criterion | A: PQF-MRL | B: world prior | C: VLM-native | D: direct (control) | E: generative |
|---|---|---|---|---|---|
| Attacks the camera/dataset-offset failure (V6) | **5** (target invariance) | 5 (no images in prior) | 3 (needs focal unification) | 2 (offsets absorbed only if dataset-level) | 2 |
| New information beyond frontier depth models | 4 (3D-world labels, standards) | 4 (3D-only statistics) | 4 (language knowledge) | 1 | 1 |
| Evidence the information is usable at the needed precision | **2** (driving literature positive; X0 negative for crude object rulers) | 1 (none) | 3 (DepthLM, MAGE results) | 4 (scaling trend) | 1 |
| Cheapest decisive test | **5** (X1 zero-training; X2 frozen features, MacBook) | 2 (needs 3D data and point-network training) | 3 (VLM inference, GPU-friendly) | 1 (needs scale) | 1 |
| Independence from V6 outcome | 5 | 5 | 5 | 4 | 4 |
| Risk of being "existing methods combined" | Medium | Low | High | High | Medium |
| Fine geometry / boundaries | Inherits frontier geometry; smooth scale field | Inherits | Pointwise; sharp per DepthLM | Native | Strong |
| Cost to frontier-scale model | Medium–high | Medium | High | Highest | Highest |

**Selection.**
- **Concept A is V7.** It is the only design that removes the measured failure mechanism by construction (§3.3). It has a zero-training kill test (X1) and a MacBook-scale test of its central claim (X2). It degrades gracefully to the implicit pathway when physical evidence is absent.
- **B is the backup design** if X1 shows that plane-level measurement in current relative geometry is too imprecise. B uses whole-layout statistics, not local measurements, so it fails differently.
- **C contributes** VLM size priors to A's training (weak labels) and an optional, separately tested scale cue.
- **D is the matched control** in every A experiment.

---

## 6. The V7 system (Concept A, full design)

### 6.1 Architecture diagram

```
                     single RGB image I (3×H×W)            optional intrinsics K (used only in the MRL / canonical transform)
                              │
          ┌───────────────────┴─────────────────────────┐
          ▼                                             ▼
 Geometry encoder E_g                           Semantic encoder E_s
 DINOv3 ViT-L/16, init FoundationGeo-1.1 (MIT)  SigLIP2-So400m-class, language-aligned, frozen in Stages A–B
 taps l ∈ {6,12,18,24}: T_g^l ∈ R^{N×1024}      T_s ∈ R^{M×1152} → bilinear resample to the N-token grid
 N = (H/16)(W/16) ≈ 1,600–2,500                  (object identity, materials, open-vocabulary "what")
          └────────────► gated cross-attention fusion, 4 blocks, d=1024, zero-initialised gates ◄────────┘
                                         F^l ∈ R^{N×1024}  (geometry + semantics)
                                                    │
     ┌─────────────────┬───────────────────┬────────┴───────────┬───────────────────────┬────────────────────┐
     ▼                 ▼                   ▼                    ▼                       ▼                    ▼
 Relative geometry  Gravity / camera   Site head            Physical heads          Endpoint head        Implicit metric head
 (FG decoder)       g ∈ S², κ_g         π_h(u) ∈ [0,1]       height μ_h, b_h         o_top(u), o_bot(u)   FG scale field +
 P̂(u)∈R³, m(u),     φ̂, σ_φ (U only)     support class        size μ_S∈R², b_S        ∈ R² (pixel offsets) global token:
 ray corr Δ(u)                          c(u) ∈ {floor/ground, p_full(u)                                     ℓ_impl, σ_impl
 at H/2×W/2                             raised, ceiling, none}
     └─────────────────┴───────────────────┴────────┬───────────┴───────────────────────┴────────────────────┘
                                                    ▼
                         Metric Reconciliation Layer (MRL): robust MAP, 0 learned parameters
                         unknowns θ = (ℓ, β, φ, H_c, γ) ∈ R^6;  8 unrolled IRLS–Gauss–Newton steps;  Σ_θ = (JᵀWJ)⁻¹
                                                    ▼
                 log D(u) = ℓ + β·log(ẑ(u)/z̃) + log ẑ(u; φ)      σ²_logD(u) = ∇_θ log D(u)ᵀ Σ_θ ∇_θ log D(u) + σ²_shape(u)
                                                    ▼
                    optional Stage-D detail refiner (scale field fixed) → metric point map X(u) = D(u) r(u)
```

### 6.2 Components, tensor dimensions and parameter counts (pilot configuration)

| Component | Input → output | Parameters | Trainable in stage |
|---|---|---|---|
| Image pre-processing | RGB, aspect preserved, short side 512–640 → patch-16 grid, N ≈ 1,600–2,500 | 0 | — |
| E_g (DINOv3 ViT-L/16, FoundationGeo init) | 3×H×W → 4 × (N×1024) | ≈ 304 M | A: frozen (LoRA r = 16 optional); B: low LR (1e-5) |
| E_s (SigLIP2-So400m-class) | 3×H'×W' → M×1152 | ≈ 400 M | Frozen (A, B); optional low-LR in C |
| Fusion (4 gated cross-attention blocks) | (N×1024, N×1152) → N×1024 per tap | ≈ 50 M | A, B, C |
| FG relative-geometry decoder (inherited) | F → P̂ (3), m (1), Δ (2) at H/2×W/2 | ≈ 9 M | Frozen in A; B with an anchor loss |
| DPT physical decoder (shared trunk, 256 ch) | F → 256×H/2×W/2 | ≈ 25 M | A, B, C |
| Heads (1×1 conv) | 256 → π_h (1), class (4), μ_h/log b_h (2), μ_S/log b_S (4), p_full (1), o_top/o_bot (4) | < 0.1 M | A, B, C |
| Global heads (MLP on pooled F) | → g (3), log κ_g (1), φ̂/log σ_φ (2), ℓ_impl/log σ_impl (2) | ≈ 5 M | A (g, φ̂), B (ℓ_impl) |
| MRL | sampled sites (≤ 2,048 height pixels, ≤ 512 instances) → θ\*, Σ_θ | 0 | — (differentiable) |
| **Total** | | **≈ 0.8 B** (≈ 0.1 B trainable in A; ≈ 0.4 B in B) | |

**Scaling options** (only if Stage-2 data scaling is still improving): E_g → DINOv3 ViT-H/7B; E_s → a VLM vision tower.

### 6.3 Geometry and camera

- **Relative geometry.** The FoundationGeo point map *P̂(u)* with its ray-direction correction. The z-shift is solved at focal *f*, giving relative depth ẑ(u; φ) and relative points *X̂(u; φ)* = ẑ(u; φ) *r(u; φ)*. Changing the focal is propagated by re-solving the shift in closed form (MoGe solver) inside the MRL step.
  - **K regime:** φ fixed at log(*f*_true/*f*₀), σ_φ → 0.
  - **U regime:** φ̂ comes from the point-map solver and a learned correction, with σ_φ predicted.
- **Why *K* is not a network input.** V6 showed camera numbers act as dataset identifiers [M]. In V7, *K* enters only the analytic geometry (rays, MRL) and the implicit head's canonical-focal transform (Metric3D/DepthLM style).
- **Gravity.** *g* comes from a global head plus a geometric refinement: in the MRL, floor/ground site normals must align with *g*, contributing the γ residual. Training labels come from IMU/scan gravity and synthetic renders. The GeoCalib ARKit failure (57.7 % within 15° [M]) is a warning, so *g* carries a calibrated uncertainty κ_g.

### 6.4 Physical-quantity fields (the learned core)

**Height sites.**
- A pixel *u* is a *height site* if its surface is horizontal within 10° of *g* **and** its class is floor/ground, raised horizontal (table, counter, seat, bed, shelf top, kerb, platform, vehicle roof) or ceiling.
- For sites, the head predicts *h(u)* (metres above the support directly below) as a Laplace distribution in the transformed space *t(h)* = log(*h* + 0.3 m). This handles floor (*h* = 0) and ceilings (≈ 2.4–3 m) with one parameterisation.
- Labels exist **only at sites**. Wall and arbitrary pixels are unsupervised. Their heights are not intrinsic: they depend on *H_c* and λ, which would reintroduce the capture shortcut (§3.3).

**Object dimensions.**
- For pixels on instances, the head predicts log vertical extent and log largest horizontal extent of the *whole* instance, each as a Laplace (μ_S, b_S).
- It also predicts *p_full(u)*, the probability that the instance's vertical extent is fully visible (not truncated or occluded).
- Endpoint votes *o_top(u)* and *o_bot(u)* point to the instance's highest and lowest visible points along projected gravity. Votes from one instance are clustered, and the cluster median gives the relative extent ê_o.
- This is a *learned* measurement, replacing X0's hand-engineered extents.

**Implicit pathway.**
- ℓ_impl and σ_impl come from the inherited FoundationGeo scale field (median over valid pixels) plus a global token MLP.
- It is trained only in Stage B, with NLL on harmonised, family-balanced depth labels.
- It is a **prior** in the MRL, never the sole metric source when physical evidence exists.

### 6.5 Metric Reconciliation Layer (MRL)

**Unknowns** θ = (ℓ, β, φ, *H_c*, γ):
- ℓ: log global scale;
- β: depth-warp exponent, which corrects range-dependent compression (AV2: > 40 m compressed 4–10 % [R6]);
- φ: log-focal correction (U only);
- *H_c* > 0 (softplus): camera height above the support;
- γ ∈ R²: tangent-plane gravity correction.

The local scale is λ(*u*) = exp(ℓ + β log(ẑ(u)/z̃)), with z̃ the median relative depth.

**Evidence units.**
- Height-site pixels are clustered into planar segments *j* (by predicted height, normal and image adjacency). Each segment contributes **one** robust residual with variance inflated by the within-segment spread. This prevents thousands of correlated pixels from posing as independent evidence. In §3.4 terms, it keeps *k_eff* honest.
- Each instance *o* with *p_full* > 0.5 contributes one residual.

**Residuals.**

$$r_j^{h}=\frac{\mu_{h,j}-\big[\lambda_j\,\hat y_j(\phi,\gamma)+H_c\big]}{b_{h,j}},\qquad \hat y_j=\langle \hat X_j(\phi),\,g(\gamma)\rangle$$

$$r_o^{S}=\frac{\mu_{S,o}-\ell-\beta\log(\hat z_o/\tilde z)-\log\hat e_o(\phi,\gamma)}{b_{S,o}}$$

$$r^{i}=\frac{\ell-\ell_{\text{impl}}}{\sigma_{\text{impl}}},\quad r^{\beta}=\frac{\beta}{0.05},\quad r^{\phi}=\frac{\phi-\hat\phi}{\sigma_\phi}\ (\text{U}),\quad r^{H}=\frac{\log H_c-\log 1.4}{0.8},\quad r^{\gamma}=\frac{\|\gamma\|}{\sigma_\gamma}.$$

The prior on *H_c* is deliberately weak and platform-agnostic: a factor of about 2.2 at 1σ.

**Objective.** With ρ(r) = c² log(1 + r²/c²) (Cauchy, c = 2):

$$E(\theta)=\sum_j\rho(r_j^h)+\sum_o\rho(r_o^S)+(r^i)^2+(r^\beta)^2+(r^\phi)^2+(r^H)^2+(r^\gamma)^2 .$$

- **Solver:** 8 iterations of IRLS Gauss–Newton with Levenberg damping. The 6×6 system is negligible in cost.
- **Initialisation:** θ₀ = (ℓ_impl, 0, φ̂, *H_c* from floor sites in the implicit depth if present else 1.4 m, 0).
- **Gradients:** unrolled.
- **Uncertainty:** Laplace approximation Σ_θ = (JᵀWJ)⁻¹.
- **Evidence strength** *G* = σ²_impl/Σ_θ[ℓ,ℓ] measures how much the physical evidence informs the scale beyond the implicit prior.

**Identifiability** [Math]:
- One support level (floor only) constrains only the combination *H_c* = −λ ŷ_floor, so ℓ falls back to the implicit prior through *r^i*.
- Two distinct support levels (floor plus tabletop, road plus kerb or vehicle roof), or one complete instance, identify ℓ.
- Sites at ≥ 2 distinct depths identify β.
- Floor/ground planarity at different ranges should identify β on its own. A compressed far range places far ground points too near on the same image rows, which lifts the reconstructed ground toward the camera. [Math; effect size on real data is a hypothesis tested in X1 on AV2]
- Degenerate views (close-ups, posters, aerial without objects) automatically return the implicit pathway, with *G* ≈ 1.

**Output.**

$$\log D(u)=\ell^*+\beta^*\log\frac{\hat z(u;\phi^*)}{\tilde z}+\log\hat z(u;\phi^*),\qquad \sigma^2_{\log D}(u)=\nabla_\theta\log D(u)^\top\Sigma_\theta\nabla_\theta\log D(u)+\sigma^2_{\text{shape}}(u).$$

The metric field is smooth (two parameters plus focal), so **all boundary and thin-structure detail comes from the relative geometry and is preserved exactly**. A global positive scale preserves pixel-pair depth ratios; V6 verified this to 2.6e-7 [M].

An optional low-resolution (6×8) spatial log-scale residual field with a strong smoothness prior can be added in Stage C. It is enabled only if X3 shows that it reduces held-out error.

### 6.6 How each component contributes to accuracy

| Component | Error it targets | Expected contribution | Tested by |
|---|---|---|---|
| FoundationGeo relative geometry (inherited) | Shape, boundaries, thin structures | Keeps frontier shape quality (scalar-aligned ≈ 0.02–0.05) | X3 geometry checks |
| Height and size fields (invariant targets) | View-level and family-level scale error caused by capture-protocol priors | Removes capture-protocol shortcut; scale from world knowledge | X2 (offset index), X3 |
| Semantic encoder | Object identity → size knowledge, open vocabulary | Lower σ_a (§3.4) | X2/X3 ablation A2 |
| Segment-level evidence and robust MRL | Measurement noise, correlated pixels, outliers (X0 failure mode) | Honest *k_eff*; outlier rejection | X1 |
| β (depth warp) | Range compression outdoors | Corrects far-range bias | X1 on AV2; X3 |
| φ (focal) | U-regime focal error (13–30 % of scale variance [M]) | Physical sites constrain focal (horizontal planes must be level) | X3 U vs K |
| Implicit prior | Structure-poor views | No regression where physics is silent | X3 stratified analysis |
| Exact counterfactual invariance | Viewpoint/camera leakage into the physical heads | Lower family bias of *h*, *S* | Ablation A4 |
| Harmonised labels (§7.3) | Sensor/label offsets across datasets | Removes label-borne family offsets | D0 audit; X2 |

### 6.7 Training stages and objectives

**Stage A — physical pretraining.** E_g frozen (optional LoRA), E_s frozen. Train fusion, physical/site/endpoint heads and gravity.

$$\mathcal L_A=\mathcal L_h+\mathcal L_{\text{site}}+\mathcal L_S+\mathcal L_{\text{full}}+\mathcal L_{\text{end}}+\mathcal L_g+\lambda_{\text{inv}}\mathcal L_{\text{inv}}+\lambda_{\text{vlm}}\mathcal L_{\text{vlm}}$$

| Term | Definition |
|---|---|
| ℒ_h | mean over height sites of \|t(h_gt) − μ_h\|/b_h + log 2b_h (Laplace NLL) |
| ℒ_site | BCE on π_h plus cross-entropy on support class |
| ℒ_S | Laplace NLL on log dimensions, only for complete instances |
| ℒ_full | BCE on completeness |
| ℒ_end | Smooth-L1 on endpoint offsets |
| ℒ_g | von Mises–Fisher NLL |
| ℒ_inv | Over exact counterfactual pairs (*u* ↔ *u'*: same physical point under a different crop/resize, or a re-render with a different camera height, pitch or focal): \|μ_h(u) − μ_h'(u')\|/b + \|μ_S(u) − μ_S'(u')\|/b, stop-gradient alternating |
| ℒ_vlm | Laplace NLL toward VLM-proposed size intervals for instances without 3D labels; scale parameter ≥ 0.15; weight 0.1 |

**Stage B — metric integration, end to end through the MRL.**

$$\mathcal L_B=\mathcal L_A+\lambda_D\,\mathcal L_{\text{depth}}+\lambda_{\text{rel}}\,\mathcal L_{\text{rel}}+\lambda_{\text{cal}}\,\mathcal L_{\text{cal}}$$

| Term | Definition |
|---|---|
| ℒ_depth | mean_u Huber_{0.05}(log *D(u)* − log *D*_gt(*u*)) on harmonised depth data, family-balanced |
| ℒ_rel | Affine-invariant point-map loss to the frozen FoundationGeo teacher, plus feature distillation (anti-forgetting) |
| ℒ_cal | −log 𝒩(ℓ\*_oracle; ℓ_post, Σ_θ[ℓ,ℓ]): uncertainty calibration of the MRL |

Gradients reach the physical heads *through the MRL*, so they learn to produce votes that are useful *after* reconciliation. The implicit head learns to be a calibrated prior.

**Stage C — physics-verified self-training on unlabeled images** (the scalable data engine; hypothesis H2).
- **Acceptance rule** for an unlabeled image:
  - evidence strength *G* ≥ 4;
  - posterior sd(ℓ) ≤ 0.04;
  - ≥ 3 independent evidence units with Cauchy-inlier fraction ≥ 0.6;
  - |ℓ\* − ℓ_impl| ≤ 2σ_impl.
- **Accepted images give pseudo-labels** (ℓ\*, β\*). The implicit head is trained on them (amortisation, MAGE-like). The physical heads receive a scale-free **ratio consistency** loss: Σ over instance pairs of \|(μ_S,o − μ_S,o') − (log ê_o − log ê_o')\|. Within-image ratios are λ-free observables (§3.2).
- Every batch keeps ≥ 50 % labelled data as an anchor against drift.

**Stage D — detail refinement (optional).** A high-resolution relative-geometry refiner is trained on synthetic dense GT (MoGe-3-like [Lit]). The metric field stays fixed.

### 6.8 Pseudocode

```python
# ---------- inference (single image) ----------
def v7_infer(img, K=None):
    Tg = E_g(img)                                    # 4 x (N,1024)
    Ts = resample(E_s(img), Tg[-1].grid)             # (N,1152)
    F  = fuse(Tg, Ts)                                # 4 x (N,1024)
    geo = fg_decoder(F)                              # P_hat(3,H/2,W/2), mask, ray_corr
    g, kappa, phi_hat, s_phi, l_impl, s_impl = global_heads(F)
    site, cls, mu_h, b_h, mu_S, b_S, p_full, o_top, o_bot = phys_heads(F)
    phi0 = log(K.fx / f_ref) if K is not None else phi_hat
    s_phi = 0.0 if K is not None else s_phi
    segs  = cluster_height_sites(site > 0.5, cls, mu_h, geo.normals(g), max_px=2048)   # planar segments j
    insts = cluster_endpoint_votes(p_full > 0.5, o_top, o_bot, max_inst=512)           # instances o
    theta = (l_impl, 0.0, phi0, 1.4, zeros(2))
    for it in range(8):                                                                 # differentiable IRLS-GN
        zhat, Xhat = solve_shift_and_points(geo.P_hat, focal=f_ref * exp(theta.phi))    # MoGe/FG closed form
        r, J = residuals_and_jacobian(theta, segs, insts, zhat, Xhat, g,
                                      mu_h, b_h, mu_S, b_S, l_impl, s_impl, phi0, s_phi)
        W = cauchy_weights(r, c=2.0)
        theta = theta - solve(J.T @ (W * J) + lm_damping * I, J.T @ (W * r))
    Sigma = inv(J.T @ (W * J))
    logD = theta.l + theta.beta * log(zhat / median(zhat)) + log(zhat)
    var_logD = grad_theta(logD).T @ Sigma @ grad_theta(logD) + shape_var(geo)
    return exp(logD), sqrt(var_logD), evidence_strength(Sigma, s_impl)

# ---------- one Stage-B training step ----------
def stage_b_step(batch):                             # batch: images, harmonised depth, physical labels, cf-pairs
    out = v7_forward_with_mrl(batch.img, batch.K_or_None)          # as above, keeping intermediates
    L  = phys_nll(out, batch.phys) + inv_loss(out, batch.cf_pairs) + vlm_prior_loss(out, batch.vlm)
    L += lam_D * huber(log(out.D) - log(batch.D_gt), 0.05).masked_mean(batch.valid)
    L += lam_rel * affine_invariant_point_loss(out.P_hat, teacher_fg(batch.img)) + feat_distill(out, teacher_fg)
    L += lam_cal * gaussian_nll(oracle_log_scale(out, batch.D_gt), out.theta.l, out.Sigma[0, 0])
    L.backward(); clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
```

### 6.9 Inference procedure and outputs

- One forward pass of both encoders, then the heads, then the MRL (8 iterations of a 6×6 solve).
- **Outputs:** metric depth *D(u)* and point map *X(u)*; per-pixel log-depth uncertainty; θ\* (scale, depth warp, focal, camera height, gravity) with covariance; evidence strength *G*; the list of evidence units used.
- *G* and the evidence list make every metric estimate **auditable**: which tabletop or vehicle fixed the scale.
- **Latency** is dominated by the two ViT encoders, ≈ 2× FoundationGeo. Latency is not a constraint here.

---

## 7. Data strategy

### 7.1 What each data source teaches

| Source (examples; access and licences to verify) | Provides | New information or reproduction | Role |
|---|---|---|---|
| Gravity-aligned metric scans and meshes: ScanNet, ScanNet++, ARKitScenes, Matterport3D, HM3D, Replica | Support-height labels at sites; gravity; instances | **New** (world geometry, view-invariant) | Stage A/B |
| Synthetic houses and cities: Hypersim, 3D-FRONT renders, Structured3D, TartanAir, VKITTI2, procedural | Exact heights, sizes and gravity; **exact counterfactual renders** | New (but synthetic distribution) | Stage A; ℒ_inv |
| 3D object boxes: Omni3D (234k images, 3 M boxes, 6 sources); scan instance boxes | Instance dimensions, completeness | **New** | Stage A/B |
| Driving LiDAR: AV2, KITTI-360, Waymo, nuScenes | Ground/kerb/roof sites, vehicle and pedestrian sizes, gravity | New | Stage A/B (dataset-disjoint from evaluation) |
| Sourced physical standards table | Anchors for harmonisation; weak priors | **New** (external world knowledge) | §7.3; MRL priors (optional) |
| VLM size intervals for open-vocabulary objects | Weak size priors | New (language knowledge), noisy | ℒ_vlm (weight 0.1) |
| Harmonised metric depth from many sources | End-to-end calibration of the MRL and the implicit head | Mostly reproduction of existing supervision | Stage B |
| Frontier teacher relative geometry | Shape anchor | **Reproduction** (intended) | ℒ_rel |
| Unlabeled diverse images and video frames | Physics-verified pseudo-labels; ratio consistency | New only through the physics filter | Stage C (H2) |

### 7.2 Label construction (from 3D to view-invariant targets)

**Support heights.**
- For each GT 3D point, compute height above the floor/ground directly below, by gravity-direction ray casting into the mesh, or a local ground fit for LiDAR.
- Mark a pixel as a site if its GT normal is within 10° of up and its semantic class belongs to the site set.
- Heights are identical for every view of the surface, by construction.

**Instance dimensions.**
- Dimensions come from oriented 3D boxes: vertical extent and largest horizontal extent.
- Completeness is computed from visibility (projected box versus visible mask, truncation at image borders, occlusion by depth ordering).
- Endpoints are the projected highest and lowest *visible* points along gravity.

**Gravity.** IMU / scan alignment / synthetic.

**Audit.**
- For every source, verify planar-*z* depth and the sign of the gravity convention. GeoCalib's "up" convention was found inverted in S3 [M].
- Verify by GT reprojection, as in Session 5 Phase 1.

### 7.3 Standards-based label harmonisation (removing label-borne family offsets)

V6 could not tell whether the SUN sensors' +0.05…+0.12 log offsets were label bias or scene content [M]. Physical standards make this testable.

- **Measurement.** For dataset *D*, measure in its own GT the heights of standardised structures *k* (door leaves, kitchen counters, desks, stair risers, kerbs, lane widths, parking bays).
- **Estimator.**

  $$\hat\kappa_D=\operatorname{median}_k\big[\log(\text{standard}_k)-\log(\text{measured}_{D,k})\big]$$

  with robust per-structure weights.
- **Correction.** Apply e^{κ̂_D} to *D*'s metric labels **only if** ≥ 3 structure types agree within 0.02 log and |κ̂_D| ≥ 0.02. Otherwise leave *D* unchanged and record it.
- **Standards table.** Values must be **sourced** (building codes, product standards) with documented regional spreads before use. Examples whose exact values must be verified: interior door leaf height ≈ 2.0–2.1 m; kitchen counter ≈ 0.86–0.91 m; desk ≈ 0.72–0.76 m; stair riser ≈ 0.15–0.19 m; kerb ≈ 0.10–0.20 m; traffic lane ≈ 2.7–3.7 m.
- **Value beyond V7.** This audit is useful even if V7 is never built. It is experiment D0.

### 7.4 De-confounding protocol (against the V6 failure)

1. **Target invariance.** Physical labels never depend on camera or viewpoint.
2. **Capture-protocol audit.** For each training source, try to predict the source from labels alone, with no image. This should be near chance for physical labels; it is high for depth labels. Report both.
3. **Exact counterfactual pairs:**
   - crops and resizes with exact *K* updates (centred and off-centre, with the principal point tracked);
   - synthetic re-renders of the same scene at camera heights 0.3–3 m, pitch −60…+30°, focal 0.5–2×.
   - Never scale the scene; never alter object sizes.
4. **Family-balanced sampling and per-source loss normalisation.**
5. **Dataset-disjoint evaluation**, with V6's LOFO protocol plus a fresh captured cohort (strategic review B2).

### 7.5 Data volumes (pilot and full)

| Stage | Images | Notes |
|---|---|---|
| X1/X2 (MacBook) | ≈ 3k existing cohort views plus small annotation downloads (SUN 3D boxes/semantics and gravity; ARKitScenes 3D boxes) | Within the remaining ledger (9,142,905,975 B at review time, less whatever E0 uses) |
| X3 pilot | ≈ 0.6–1 M physically labelled frames from ≥ 8 source families; ≈ 0.3 M harmonised depth frames | GPU host; 1–3 TB transient |
| Full | 5–20 M frames, including Stage-C pseudo-labelled images | Comparable to the MetricAnything/FoundationGeo scale |

---

## 8. Establishing whether the mechanism works: falsifiable experiment sequence

**Common rules** (inherited from V6 and `AGENTS.md`):
- Pre-register every threshold before scoring.
- Rank on development data only; use confirmation once and never to rank.
- Exposed datasets are diagnostic only.
- Primary metric: **unseen-family composite raw U AbsRel**, the geometric mean over adequately sampled (≥ 20 scene groups) dataset-disjoint families of the per-family mean per-view AbsRel.
- Paired scene-cluster bootstrap (2,000 resamples). Report U and K, raw and aligned, failure rate (δ₁ < 0.5), coverage, and per-family results.
- Record code digest, data identities, seeds and device for every run.
- **V6 reservations are respected.** ARKitScenes `dev` stays reserved for V6's E2; V7 uses the ARKit `train` bucket only until V6 releases it.

### D0 — Label harmonisation audit (MacBook, zero training, informative for V6 too)

| Field | Specification |
|---|---|
| Question | Are the family-level offsets of the foundations (SUN sensors +0.05…+0.12 log [M]) label bias or scene content? |
| Method | §7.3 estimator per dataset/sensor, using GT depth and GT semantics. Standards table sourced *before* measuring |
| Success / interpretation | κ̂_D agrees across ≥ 3 structure types within 0.02. If κ̂_D ≈ the foundation offset, the offset is label bias and V6's "family offsets" were partly a GT artefact. If κ̂_D ≈ 0, the offsets are real scene/model effects |
| Cost | CPU hours; small annotation downloads (SUN semantics, ARKit boxes), within the ledger |

### X1 — Plane-level physical reconciliation without learning (MacBook CPU, zero training) — **first kill test**

| Field | Specification |
|---|---|
| Hypothesis | Plane-level physical quantities measured in the committee's *existing* dense geometry pin metric scale far better than endpoint-based object rulers did (X0) |
| Arms | (O) **Oracle-site:** GT support heights of segmented horizontal surfaces (≥ 2 distinct levels) → MRL (implicit prior off). (C) **Category-standard:** sourced standard heights for GT-labelled site classes (table, desk, counter, seat, bed, kerb, ceiling) → MRL. No image-conditional learning. (F) Fused: (C) + committee prior, with weights fixed from training families. Gravity arms: GeoCalib (existing outputs) and oracle gravity |
| Data | Committee dense maps for all 2,816 cohort views (exist: S3 `dense_*`); GeoCalib gravity (exists); SUN RGB-D semantics and gravity (`Rtilt`) and ARKitScenes 3D boxes (**small downloads, need authorisation**); ARKit `train` bucket only; AV2 ground from LiDAR in the ego frame (local) for the β test |
| Metrics | Per-view robust error of the implied correction versus *y\**; median \|e\|; Pearson and Spearman corr(*c*, *y\**) (information content, X0's failing quantity); coverage (views with evidence strength *G* ≥ 2); far-range residual after β fit (AV2, versus the R5 table) |
| **Success** | (O) robust error ≤ 0.5 × committee per-view robust error on covered views, in ≥ 2 dense-GT families. (C) Pearson corr(*c*, *y\**) ≥ 0.3 and robust error ≤ 1.0 × committee. (F) ≥ 10 % robust-error reduction on covered views. AV2: β fit from ground planarity alone halves the > 40 m residual |
| **Failure / stop** | (O) > 0.7 × committee: plane-level measurement in current relative geometry is too imprecise, **drop the explicit pathway** and switch to Concept B or a physically supervised amortised design. (C) corr < 0.15 on both ARKit and SUN: uninformative without image conditioning. Not fatal; X2 decides |
| Coverage gate | Report the fraction of views with *G* ≥ 2. If < 25 % on indoor families, V7's ceiling is too low to matter even if everything works |
| Statistics | ≥ 20 scene groups with evidence per family, else "inconclusive" |
| Cost | ≈ 1–2 days of engineering; CPU minutes to hours; ≤ 1 GB downloads (sizes to verify before fetching) |

### X2 — Target transferability under LOFO (MacBook, frozen features, small heads) — **the cheapest test of the central hypothesis**

| Field | Specification |
|---|---|
| Hypothesis H2a (central) | Heads predicting **view-invariant physical targets** do not learn family offsets: held-out-family mean residual \|bias\| ≤ 0.03 log in ≥ 4/5 families. **Identical** heads predicting the per-view scale *y\** reproduce the V6 pattern (\|bias\| up to 0.10–0.19 [M]) |
| Hypothesis H2b | Feeding predicted heights/sizes into the MRL, with the committee scale as the implicit prior, improves the LOFO composite raw U AbsRel by ≥ 5 % against the committee (CI excluding 0), beats the train-constant control, and no adequately sampled family is worse by > 5 % |
| Matched controls | Same frozen features, same head architecture and capacity (≤ 1 M parameters), same views, same optimiser and seeds. Arms: *y\**-head (V6 replicate); train constant; committee |
| Features | Per-pixel frozen features at 1/14–1/16 resolution from the FoundationGeo encoder (and SigLIP2 for ablation A2). Extraction ≈ 30–60 min MPS per encoder for ≈ 3k views, **in a future authorised session**. The existing 4×6 `enc_grid` caches are too coarse for site-level targets |
| Labels | Site heights from GT depth plus gravity; instance dimensions from SUN/ARKit boxes and AV2 cuboids; harmonised (D0) and raw variants |
| Partitions | V6 `v6split1`; LOFO over the 5 adequately sampled families; ARKit evaluated on its `train` bucket only; `confirm`/`final` never |
| Ablations | A1 harmonised vs raw labels; A2 geometry-only vs + semantic features; A3 heights-only vs sizes-only; A4 exact crop-invariance loss on/off |
| Seeds / statistics | 3 seeds; paired scene-cluster bootstrap; offset index = \|mean held-out error\| / held-out SD per family |
| **Success** | H2a **and** H2b, plus the mechanism signature: the gain concentrates in views with *G* ≥ 2, and views with *G* < 1.5 change by ≤ ±2 % |
| **Failure** | H2a fails (physical heads show family bias ≥ 0.06 in ≥ 2 families): **the invariance premise is false at this scale, so stop V7.** H2a passes but H2b fails: targets transfer but are not precise enough; proceed only if X1 (O) passed with a large margin (≤ 0.35 ×) |
| Why the small scale is a fair test here (unlike V6's small-data failures) | The central claim is *qualitative*: invariant targets remove the offset shortcut. Absence of family offsets should already be visible with ≈ 1.5k training views. Only the *magnitude* of the metric gain needs scale (X3) |
| Cost | ≈ 2–3 days of engineering; feature extraction ≈ 1–2 h MPS; head training minutes on CPU |

### X3 — Matched-control GPU pilot (Stages A + B, ViT-L) — the first paid experiment

| Field | Specification |
|---|---|
| Hypothesis | At matched backbone, images and compute, routing metric inference through view-invariant physical quantities (V7) beats (i) direct metric regression, (ii) the same with physical auxiliary heads, and (iii) amortised regression trained on scale labels *derived from the same physical evidence* (MAGE-style) |
| Arms | **D** direct (implicit head only, depth labels); **D+aux** (physical heads as auxiliary tasks, no MRL); **M** (MRL used offline to generate scale labels, implicit head trained on them, no MRL at inference); **V7** (full). Ablations: V7-explicit-only; V7-no-counterfactual |
| Data | ≥ 8 training source families (real plus synthetic), ≈ 0.6–1 M physically labelled frames, ≈ 0.3 M harmonised depth frames. Evaluation dataset-disjoint: SUN sensors, TUM, ARKit (if excluded from training), the fresh cohort; exposed benchmarks reported separately |
| Budget (assumptions; measure throughput in hour 1) | Stage A ≈ 60–100 GPU-h (shared). Stage B ≈ 40–80 GPU-h per arm-seed. 4 arms × 2 seeds. **Total ≈ 400–750 GPU-h** |
| Primary | Unseen-family composite raw U AbsRel |
| Secondary | K regime; failure rate; scalar-aligned AbsRel and boundary F1 (detail must not degrade); results stratified by evidence strength *G*; per-family *y\** bias and dispersion; within-scene error ICC |
| **Continuation threshold** (pre-specified; additional to gate G) | V7 − D ≤ −5 %, V7 − (D+aux) ≤ −3 % **and** V7 − M ≤ −3 % (aggregate, CI excluding 0, both seeds). No adequately sampled unseen family worse than D by > 5 %. Stratum *G* < 1.5 within ±2 % of D. Geometry within +2 % |
| Failure readings | V7 ≈ M: online reconciliation adds nothing beyond physics-derived labels; V7's mechanism is not justified (a MAGE-like data engine may still be useful). V7 ≈ D+aux ≈ D: physical supervision adds nothing. Stop |

### X4 — Physics-verified self-training (Stage C, H2 data engine)

| Field | Specification |
|---|---|
| Hypothesis | Stage-C pseudo-labels (§6.7 acceptance rule) on unlabeled diverse images improve unseen-family accuracy beyond a matched self-training arm that uses the *committee's* single-image scale on the same images and steps |
| Threshold | ≥ 3 % aggregate (CI excluding 0); acceptance rate and pseudo-label error (measured on held-out labelled images) reported |
| Budget | ≈ 300 GPU-h, plus unlabeled-data curation |

### X5 — Major-training gate

The **unchanged V6 gate G** applies:
1. ≥ 70 % of adequately sampled unseen families improve;
2. none regresses by > 5 %;
3. aggregate ≤ −10 % with CI excluding 0;
4. better than the constant-calibrated reference;
5. full-map geometry and catastrophic rates within 1 pp;
6. ≥ 3 seeds;
7. holds for two backbones (FoundationGeo-initialised and MoGe-2-ViT-L-initialised).

It is measured against the committee and against the strongest single frontier model available on the protocol, then confirmed once on the fresh cohort.

### When a larger pilot is scientifically necessary

**What the MacBook can and cannot answer.**
- X1 and X2 test *measurement precision* and *target invariance*. Both are properties that must already hold at small scale.
- If they fail, no GPU spend is justified, whatever the model size.

**Why the magnitude question needs X3.**
- The magnitude of the metric gain depends on how accurately physical quantities can be predicted for *unseen* object populations. That requires ≥ 10⁵ physically labelled frames from ≥ 8 source families.
- That exceeds the MacBook's 30 GB campaign cap (≈ 7–9 GB left) and its throughput (≈ 1 image/s for ViT-B training [M, S4]).
- End-to-end training through the MRL (Stage B) needs back-propagation through a ViT-L at scale.

**A larger pilot is therefore necessary only after X1 and X2 pass.** It is not a remedy for their failure.

---

## 9. Hostile review of V7

| Attack | Assessment | Residual risk |
|---|---|---|
| **Fundamental monocular ambiguity** | V7 cannot help views without measurable physical structure (posters, close-ups of blank surfaces, aerial views without objects). There it returns the implicit prior by design (*G* ≈ 1). Plausible-floor coverage is 46 % (ARKit) to 94 % (AV2) [M]; views with ≥ 2 distinct support levels are fewer (unmeasured; X1). DIMED's canonical failure (an empty table placed 1.3–5.1× too far) *is* addressable when floor and tabletop are both visible | **High.** If structure-rich views are < 25 %, V7 cannot move aggregate metrics much |
| **X0 is a direct negative** | On our data, explicit object rulers carry almost no linear information about the needed correction (Pearson 0.06–0.08 AV2, −0.02 SUN) and fusion does not help, even with oracle localisation and sizes [R7]. V7's response (plane-level sites, learned measurement, segment-level evidence) is plausible but **unproven** | **High.** X1 is the decisive check |
| **Dataset memorisation** | Physical heads can memorise furniture/vehicle populations of the training sources (office desks vs dining tables; regional cars). This is not a camera shortcut, but it is a population shortcut | Medium. X2 offset index; diverse sources; VLM priors for the long tail |
| **Camera-identity shortcuts** | Physical *targets* are invariant, but (i) the implicit prior is not, and V7 inherits its failures where physics is silent, and (ii) relative geometry and focal depend on the camera; focal errors propagate into relative heights | Medium. φ is solved jointly; K mode removes it; stratified reporting exposes it |
| **Synthetic-to-real gap** | Counterfactual renders and CAD sizes may follow unrealistic distributions | Medium. Synthetic only for ℒ_inv and as a minority of Stage-A data; real scans dominate |
| **Incorrect physical assumptions** | Single support plane (multi-level rooms, stairs, sloped terrain); horizontal surfaces actually tilted; regional standards (door, counter, ceiling heights differ by country); miniatures and toys; children's furniture | Medium. Per-site uncertainty, robust loss, sourced regional spreads; the dollhouse case is irreducible |
| **Label noise** | Heights derived from biased sensors inherit their bias. Box annotations differ by pipeline (FARO vs Kinect). Gravity labels have noise and sign conventions (GeoCalib inversion found in S3 [M]) | Medium. D0 harmonisation; convention audits; heteroscedastic NLL |
| **Teacher limitations** | Relative-geometry errors bias ŷ and ê. AV2: local geometry accounts for 59–83 % of cross-view residual [M, S5]. Range compression [R6] | Medium-high outdoors. β and segment fits mitigate; X1's AV2 β test checks |
| **Evaluation leakage** | Physical labels derived from evaluation datasets' GT must never train the model. Harmonisation κ̂_D is estimated only on training sources. The standards table comes from external sources only. MAGE/MetricAnything-style teachers may have seen evaluation sets | Low if enforced. Unit-tested partition guards, as in V6 |
| **"Just a combination of existing methods"** | Largely true at component level: GVDepth already fuses vertical-position and size cues probabilistically (driving); MAGE turns rulers into labels; Omni3D supplies sizes; FoundationGeo/UniDAC supply spatial scale. V7's claim rests entirely on the **matched-control result of X3** (V7 vs M vs D+aux vs D). If V7 ≈ M, the honest conclusion is that online reconciliation adds nothing over MAGE-style amortisation | **High until X3** |
| **Training pathologies** | Through the MRL, physical heads could learn to output whatever makes the MRL agree with the implicit prior (collapse to the prior) | Medium. Physical NLL (ℒ_A) is kept in Stage B; physical-head accuracy is monitored on held-out data; *G* distribution tracked |
| **Complexity without purpose** | Two encoders and an MRL. Each is justified by a measurable claim (A2 semantic encoder; MRL vs M) and removed if its ablation fails | Low if ablations are honoured |

**Experiment most likely to expose a fatal flaw.** **X1, oracle-site arm.**
- It asks: given the *true* heights of visible horizontal surfaces, can frontier relative geometry pin the scale at ≤ 0.5× the committee's error?
- If not, no learned height predictor can make the explicit pathway useful. V7 collapses to a physically supervised amortised model (MAGE-like), or to Concept B.
- **X2-H2a** is the second most likely: if physical heads also learn family offsets, the invariance premise fails.

**Is the design sufficiently convincing?** **No, not yet** [Judg].
- It is the most defensible contingency available: different target, different information, shortcut removed by construction, cheap kill tests.
- The project's only direct measurements of explicit physical cues are negative.
- Commit nothing beyond X1 and X2 (≈ $0, about a week of careful engineering) until they pass.

**Reviewer's prior** [Judg; not evidence]:

| Event | Probability |
|---|---|
| X1 (O) passes | ≈ 0.6 |
| X2-H2a passes, given X1 | ≈ 0.4 |
| X2-H2b passes, given H2a | ≈ 0.4 |
| X3 passes, given X2 | ≈ 0.35 |
| **Gate-G-passing V7 model, end to end** | **≈ 0.03–0.05** |

The decisive negatives cost ≈ $0. That asymmetry, not the prior, justifies running X1/X2.

---

## 10. Independence from V6, component by component

| V7 component | Depends on V6 consensus or pose supervision? | Would a V6 negative count as evidence against it? |
|---|---|---|
| FoundationGeo relative geometry (inherited) | No | No. V6 never questioned relative geometry |
| View-invariant physical targets (heights, sizes, gravity) | No | **No.** Different information (3D-world labels, standards). V6 says nothing about whether intrinsic quantities transfer |
| MRL explicit reconciliation | No | No. The independent X0 is the relevant (mildly negative) evidence |
| Implicit prior | No | **Partly.** V6 S1–S4 showed small-data scale heads learn offsets. V7 uses the implicit pathway only as a prior trained at scale on harmonised data, and stratified reporting isolates it |
| Exact counterfactual invariance (ℒ_inv) | No | **Partly.** V6's crop-consistency for *scale heads* failed (ITR-04b, S4 T4). V7 enforces invariance only on targets that are exactly invariant (physical quantities), not on depth scale |
| Standards harmonisation (D0) | No | No. It may *explain* V6 offsets |
| VLM size priors | No | No |
| Stage C physics-verified self-training | No | **Weakly.** If V6's E2 finds that better per-view scale labels do not make monocular students better on unseen families, that weakly suggests label improvements transfer poorly. Stage C's labels carry different information (world knowledge), and MAGE's reported gains point the other way [Lit] |

**Specific V6 failure modes and their implications for V7.**

| V6 outcome | Meaning for V7 |
|---|---|
| E0 fails (consensus labels noisy under realistic alignment) | Irrelevant to V7 |
| E2 fails with S2 ≈ S2s (shrinkage, not information) | Irrelevant |
| E2 fails because the view-level error behaves as **ambiguity** | **Relevant.** V7 then predicts gains *only* in structure-rich views. Its stratified analysis (*G*) tests exactly that |
| Metric-pose supervision fails (already observed in Session 5) | Irrelevant. V7 uses no poses |

---

## 11. GPU investment criteria

| Stage | Establishes | Compute / cost (assumption: $2–4 per GPU-h) | Entry | Exit to next | Abandon if |
|---|---|---|---|---|---|
| **0 — MacBook** | D0, X1, X2; data access requests; sourced standards table; partition guards | $0; ≈ 1 week of engineering; ≤ 2 GB downloads (authorisation needed) | Owner authorisation for small downloads and an MPS feature-extraction session | X1 (O) passes **and** X2-H2a passes; X2-H2b passes, or X1 (O) ≤ 0.35× | X1 (O) > 0.7× **or** X2-H2a fails |
| **1 — matched pilot (X3)** | Does the V7 mechanism beat D, D+aux and MAGE-style M at matched compute? | ≈ 400–750 GPU-h ≈ **$0.8k–3k**; 1–3 TB transient | Stage-0 exit; data access for ≥ 8 source families | X3 continuation threshold | V7 ≈ M or ≈ D+aux |
| **2 — data engine and scale (X4)** | Stage-C self-training value; data-scaling curve (½, 1, 2× data) | ≈ 1,000–3,000 GPU-h ≈ **$2k–12k** | Stage-1 exit | X4 threshold; curve still improving; gate G passed with 3 seeds and 2 backbones (X5) | Gate G fails, or the curve is flat across two doublings |
| **3 — frontier campaign** | 5–20 M frames, Stage-D detail, final evaluation | ≥ 10,000 GPU-h ≈ **$20k–80k+** | Stage-2 exit; one-shot confirmation on the fresh cohort agrees | — | — |

**Scientific versus engineering uncertainty.**

| Scientific (only experiments answer) | Engineering (solvable) |
|---|---|
| Is plane-level physical measurement precise in frontier relative geometry? (X1) | Gravity-aligned label construction from meshes/LiDAR; convention audits |
| Do invariant physical targets avoid family offsets? (X2-H2a) | Segment clustering and endpoint voting implementation |
| Does online reconciliation beat amortisation on the same evidence? (X3) | Differentiable MRL stability (damping, unrolling) |
| How large is the structure-rich fraction of real images? (X1 coverage) | Data access/licensing (ScanNet++, Waymo, nuScenes, Omni3D sources, SigLIP2/VLM licences) |
| Does physics-verified self-training scale? (X4) | Throughput, storage, CUDA-only modules |

**What is enough evidence to spend more:**
- Stage 1 requires X1 + X2 as specified.
- Stages 2–3 require X3's continuation threshold, then the unchanged gate G with a one-shot fresh-cohort confirmation.
- In-distribution gains, source-family gains and exposed-benchmark gains never count.

---

## 12. Conclusion

### 1. What fundamentally differentiates V7 from V6

| Dimension | V6 | V7 |
|---|---|---|
| Quantity learned | The *view-dependent* quantity itself (per-view metric scale, inside the foundation's implicit pathway) | **View-invariant physical quantities** (support heights, object dimensions, gravity) |
| How metric depth is obtained | Regressed | **Computed** by an explicit, differentiable reconciliation with projective geometry and a depth-warp term, fused with an implicit prior |
| Supervision | Better per-view scale labels from multi-view consensus or metric poses | 3D-world annotations, sourced physical standards and language world knowledge. No multi-view data, no poses, no consensus |
| Status of the training signal | Its cross-view signal has already failed in its metric-pose form (Session 5) | Independent of that outcome |

### 2. Why V7 could succeed even if V6 fails

- V6's failure modes concern the *quality of per-view scale labels* derived from multiple views: alignment noise, weak translation sensitivity, students not learning from consensus. V7 does not use them.
- V7 attacks the failure mechanism V4–V6 *measured*: learned scale absorbs capture-protocol and dataset offsets, with dataset identity decodable at 0.98 and ARKit regressions of +18…+118 %. It does so by choosing targets in which those offsets do not exist (§3.3).
- That route is supported in fixed-camera domains (BEVHeight, GVDepth, CHARM3R).
- Physical rulers used as *labels* have recently produced large reported gains (MAGE, −24 % vs MoGe-2).
- **Limit:** if V6 fails because the view-level error is intrinsic ambiguity, V7 can only help views with measurable physical structure. Its stratified analysis makes that limit visible instead of hiding it.

### 3. The strongest scientific objection to V7

- On this project's own data, explicit physical rulers measured in frontier geometry are **less precise and almost uninformative** about the needed scale correction, even with oracle localisation and oracle sizes:
  - AV2: Pearson corr 0.06–0.08; per-view robust error 0.097–0.127 vs the committee's 0.050;
  - SUN: corr −0.02.
- The best recent use of physical rulers (MAGE) succeeded by using them **offline as labels and amortising**, not by reasoning online.
- V7 may therefore reduce to "multi-task learning plus more physically derived labels", with no advantage from its explicit pathway.
- Only the matched X3 comparison (V7 vs M vs D+aux vs D) can refute this. X1 and X2 can kill V7 earlier.

### 4. The cheapest experiment that tests its central hypothesis

**X2: frozen-feature LOFO target-transferability.**
- Identical small heads on identical frozen per-pixel features, under V6's five-family LOFO protocol, predict either (a) the per-view scale *y\** (V6 replicate) or (b) support heights and object sizes.
- The central hypothesis predicts:
  - (b) shows no family offset (\|held-out bias\| ≤ 0.03 log in ≥ 4/5 families) where (a) shows the V6 offsets;
  - feeding (b) into the MRL improves the LOFO composite by ≥ 5 % over the committee.
- MacBook only: ≈ 1–2 h of MPS feature extraction plus minutes of CPU head training, after small annotation downloads.
- It is preceded by the even cheaper, zero-training **X1** (plane-level oracle and category-standard reconciliation on existing dense committee maps), which can kill the explicit pathway first.

### 5. The exact evidence required before implementing V7

All of the following, pre-registered, on development data with `confirm`/`final` untouched and V6's ARKit `dev` reservation respected:

1. **X1 (O):** oracle-site MRL robust scale error ≤ 0.5× the committee's on covered views in ≥ 2 dense-GT families.
2. **X1 coverage:** views with evidence strength *G* ≥ 2 make up ≥ 25 % of indoor families.
3. **X2-H2a:** physical-target heads have \|held-out bias\| ≤ 0.03 log in ≥ 4/5 LOFO families, while the matched *y\**-heads reproduce V6's offsets.
4. **X2-H2b:** the MRL with predicted targets improves the LOFO composite raw U AbsRel by ≥ 5 % vs the committee (CI excluding 0), beats the train constant, no adequately sampled family is worse by > 5 %, and the gain concentrates where *G* ≥ 2.
5. **Alternative to H2b:** if H2b fails while H2a passes, implementation may proceed only if X1 (O) ≤ 0.35×.

### 6. The evidence required before funding large-scale training

- **X3 (≈ 400–750 GPU-h):**
  - V7 beats direct regression by ≥ 5 %;
  - it beats both physical-auxiliary multi-task and MAGE-style amortised regression on the same physical evidence by ≥ 3 %;
  - aggregate unseen-family raw U AbsRel, CI excluding 0, both seeds;
  - no adequately sampled unseen family worse than direct regression by > 5 %;
  - structure-poor views within ±2 %;
  - geometry and boundary quality within +2 %.
- **Then the unchanged V6 gate G** at Stage-2 scale (3 seeds, two backbones), against the committee and the strongest available frontier model.
- **Then one confirmation** on a freshly captured, dataset-disjoint cohort.
- Nothing less, and in particular no in-distribution, source-family or exposed-benchmark gain, justifies a frontier-scale campaign.

---

## 13. Sources and evidence provenance

### 13.1 Project evidence read (read-only)

- `AGENTS.md`.
- `DepthModelMax_Research/campaigns/v6_development_20261216/`:
  - `V6_INDEPENDENT_STRATEGIC_REVIEW.md` (R1–R6, design of E0/E2);
  - `V6_MULTIVIEW_SUPERVISION_REPORT.md` (Session 5: Phase 1 pass, Phase 2 fail, relative-scale finding);
  - `session5/e0/E0_PREREGISTRATION.md` (E0 running at review time);
  - `V6_DEVELOPMENT_REPORT.md`, `V6_GENERALIZATION_REPORT.md`, `V6_PHYSICAL_EVIDENCE_REPORT.md`, `V6_REPRESENTATION_LEARNING_REPORT.md`;
  - `CURRENT_STATE.md`, `NEXT_EXPERIMENTS.md`, `RESEARCH_JOURNAL.md`;
  - `independent_theory_review/`, `metric_evidence_review/` (read in the preceding review session).
- V5/V4: `V5_RECONNAISSANCE.md`, `paper/analysis/FINDINGS.md`, `reports/v5_recovery/FINDINGS.md`, `benchmarks/consolidated/accuracy.csv`.
- **No Deep Research report exists in the repository.** The only mention is the prompt summary quoted in the strategic review §5.2.
- Source code: `depthModelMax/v6/{cachedata,s2cohort}.py`, `mv/geometry.py`, `rep/` (structure).
- New analyses used read-only:
  - `metric_evidence_review/pilots/runs/{pb_tier1_diag/detections_scored.jsonl, pb_audit_bal24/audit_instances.jsonl, pa_eval_ensemble/per_view.jsonl, pa_gravity/gravity.jsonl, dense_A.vitl/dense/, dense_foundationgeo/dense/}`;
  - `report_tables/session3/{gravity_vs_gt_floor.csv, tier1_*}`;
  - `session5/data/av2_meta/<log>/{annotations,egovehicle_SE3_sensor,intrinsics}.feather` (train/dev logs only).

### 13.2 New analyses in this session [R7]

| ID | Inputs | Result |
|---|---|---|
| X0-a | S3 detections with GT- and prediction-valid extents (SUN/TUM, 37 views, 97 instances; ViT-L, K) | Ruler robust error 0.083 vs foundation 0.067; corr(*c*, *y\**) −0.02 (Spearman 0.39); fusion helps the median, not the RMS |
| X0-b | AV2 cuboids (train/dev logs), committee dense maps, true extrinsics; leave-one-log-out category priors | 884 views / 2,635 objects; oracle-size per-object bias +0.13, robust 0.125 (0.06 for ≥ 1,000 px); per-view robust 0.097 (oracle) and 0.127 (prior) vs committee 0.050; corr(*c*, *y\**) 0.06–0.08; no fusion gain, even after debiasing |
| Coverage facts | S3 tables | Plausible floor 74 % pooled (ARKit 46 %, AV2 94 %); prediction-side valid object instances in 38/134 balanced views |

One attempted analysis, camera height and pitch versus *y\**, is **not reported**. My crude floor estimate from 2,048 sampled GT pixels was unreliable: ARKit camera heights came out at 0.5 m, implausible for handheld capture.

### 13.3 Literature verified on 2026-12-18 (web search of primary pages or abstracts)

| Work | Facts used |
|---|---|
| MAGE, arXiv 2612.17342 (2026-12) | Accidental rulers, VLM agent, web size distributions, MAP scale, RulerDepth-100K from 2.3 M clips, acceptance 7.1 %/18 %, global scale branch on MoGe-3, −24.2 % avg AbsRel vs MoGe-2 (reported) |
| GVDepth, arXiv 2412.06080 / ICCV 2025 | Vertical canonical representation; probabilistic fusion with object size; 18/25 and 24/25 cross-dataset comparisons |
| BEVHeight (CVPR 2023); CoBEV (IEEE 2024); CHARM3R (ICCV 2025) | Height-to-ground robustness under extrinsic change; height and depth complementary; opposite extrapolation trends of regressed vs ground-based depth |
| Omni3D / Cube R-CNN (CVPR 2023) | 234k images, 3 M boxes, 98 categories, 6 sources; virtual depth |
| DepthLM, arXiv 2509.25413 / ICLR 2026 | VLM metric depth via visual prompting, focal unification, sparse text SFT |
| MD2E (CVPR 2026); UniDAC (CVPR 2026); MQ-Depth (ACM MM 2026); UniDepthV2 (arXiv 2502.20110) | Edge-spectrum scale proxy; spatially varying scale; MLLM priors; camera-depth disentanglement |
| From the preceding review (verified the same day) | MetricAnything (2601.22054), FoundationGeo (2607.11588), Depth Anything 3 (2511.10647), Depth Pro 2 (2611.26603), DIMED (2611.20518), Scale4D, StableDepth |
| Relied on the V6 theory review's verification (2026-12-17) | Hoiem et al. 2006; Single View Metrology in the Wild (2020); Metric3D; RSA; TR2M; UniMetric; Kinoshita & Nishino |

### 13.4 Unknown or not measured

- Every V7 learned result.
- Plane-level measurement precision (X1).
- The structure-rich fraction of views with ≥ 2 support levels.
- VLM size-prior accuracy.
- Licences of SigLIP2-class encoders and VLMs for this use.
- GPU throughput and prices (assumptions).
- Whether MAGE weights are released.
- The outcome of V6 E0/E2.

---

## Appendix A. Code for the new analyses (CPU, read-only inputs)

```python
# X0-b (AV2 explicit rulers). Run from the V6 campaign directory with the shared environment.
# Inputs: pa_eval_ensemble/per_view.jsonl (y*), dense_{A.vitl,foundationgeo}/dense/<view>.npz ('solver' = U metric depth,
# half resolution), session5/data/av2_meta/<log>/{annotations,egovehicle_SE3_sensor,intrinsics}.feather (train/dev logs only).
def qR(qw, qx, qy, qz): ...                                    # quaternion -> 3x3 rotation
for view in av2_views:
    ann = annotations[(ts == lidar_ts) & category.isin(CATS) & (num_interior_pts >= 20)]
    R, t = ego_SE3_cam(cam); K_dense = scale(intrinsics(cam), dense.shape)
    D = sqrt(D_vitl * D_fg)                                    # committee depth (geometric mean)
    for cuboid in ann:
        corners_cam = (corners_ego(cuboid) - t) @ R            # cam = R^T (X - t)
        skip if any corner z < 1 m, hull touches border, or hull height < 12 px
        mask = convex_hull(project(corners_cam)); d_mode = median(D[central 50% of hull box])
        keep = mask & (|log D - log d_mode| < 0.2)             # >= 30 px
        heights = (backproject(keep, D, K_dense) @ R.T + t)[:, 2]   # ego z (true gravity)
        extent = p98(heights) - p2(heights)
        c_oracle = log(cuboid.height_m / extent); c_prior = log(median_height(category, other_logs) / extent)
# per view: c = median over objects; compare with y*_E0 (ensemble, U):
#   robust SD = 1.4826 * MAD(c - y*); Pearson/Spearman corr(c, y*); fused = w*c (w in {0.25, 0.5}), optional LOLO debias.
```

```python
# X0-a (SUN/TUM explicit rulers). Input: pb_tier1_diag/detections_scored.jsonl (S3; ViT-L, known-focal arm).
# Keep rows with gt_valid and pred_valid; de-duplicate (view, entry, log_gt). Per instance c = log_gt - log_pred_raw;
# per view c_v = median_i c; compare with the stored ystar: robust SD of (c_v - y*), median |.|, RMS, corr(c_v, y*).
```

