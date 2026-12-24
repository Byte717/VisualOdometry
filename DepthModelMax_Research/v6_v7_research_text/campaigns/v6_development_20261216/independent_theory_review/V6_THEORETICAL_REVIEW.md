# DepthModelMax V6 — Independent Theoretical Review

Written 2026-12-17 by an independent reviewer, in parallel with the active experimental session (session 2, `V6S2-xx`). Everything in this directory is new. I did not edit or execute any existing V6 source, checkpoint, cache, manifest or shared state file. I did not train or initialise a neural network, launch an MPS workload, download data or weights, or touch the `confirm` or locked `final` partitions.

**What kinds of evidence this review uses.** Each claim below carries one of these labels:

| Label | Meaning |
|---|---|
| **[measured-V6]** | A number taken from the session-1 report or its CSV/NPZ records. |
| **[re-analysis]** | A new CPU computation in this directory on *existing saved per-view outputs*: oracle log scales, head predictions and solver focals of the 581 dev views (plus train views where stated). Session-1 manifests (view metadata, intrinsics) were read. No caches, GT pixels, features or models were read. Scripts are `src/r01`–`r06`. |
| **[simulation]** | A synthetic NumPy/SciPy demonstration (`src/s1`–`s4`). It shows a mathematical mechanism. **It is not evidence about neural-network performance.** |
| **[literature]** | A paper whose identity I checked through arXiv, the publisher or the official repository on 2026-12-17. |
| **[hypothesis]** | Not established. |

Environment: Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4, CPU only. Each script runs in under 20 s. The reproduction commands are in Appendix B.

---

## Notation (used throughout; natural logarithms)

| Symbol | Meaning | Units |
|---|---|---|
| v, u | a view (image) and a pixel | — |
| g_v(u) | ground-truth planar depth z | m |
| P(u) = (P_x, P_y, P_z) | affine-invariant point map of a MoGe-type model (unknown scale and z-shift) | — |
| f | focal length. MoGe convention: f normalised by the half-diagonal. f_px is the pixel focal | — / px |
| f_true, f_u, f̂ | true focal; the foundation solver's focal (unknown camera); another estimate | |
| t | z-shift solved together with, or for a given, focal | — |
| s_m | the foundation's metric scale. FoundationGeo uses a per-pixel field S(u) | m |
| D0_v(u) = s_m (P_z(u) + t) | base metric depth of the foundation | m |
| y | applied log correction: D = D0 · e^y | log |
| A_v(y) = (1/N_v) Σ_u \|D0_v(u) e^y − g_v(u)\| / g_v(u) | per-view pixel AbsRel at the N_v sampled GT pixels | — |
| y*_v = argmin_y A_v(y) | oracle log scale: the log of the weighted median of g/D0 with weights D0/g (§2.1) | log |
| y*_U, y*_K | y* for the unknown-camera (solver focal) and known-camera (f_true) base depths | log |
| δ_f = log f_u − log f_true | solver log-focal error | log |
| e_cam = y*_U − y*_K | the part of the scale error caused by the camera solve | log |
| ε | elasticity of the image-level depth scale to a focal change through the shift re-solve: e_cam ≈ −ε δ_f | — |
| ŷ_v | V6 head prediction (deployable inputs only) | log |
| d, c | domain (dataset × sensor) and camera unit (an Argoverse camera slot, or one SUN sensor) | — |
| ρ | correlation; ρ_depth = relative depth spread of a scene | — |

---

## 1. Executive verdict

1. **The V6 head is a well-built in-distribution calibrator. For the MoGe-2 foundations, most of its gain is recognition.** Re-analysing the saved dev predictions [re-analysis, R05] splits the head's reduction in mean-squared log-scale error into three levels:

   | Foundation | Removing domain offsets | Removing camera-unit offsets (8 Argoverse slots) | Image-level prediction |
   |---|---|---|---|
   | MoGe-2 ViT-B / ViT-L | 25–43 % | 33–47 % | 24–36 % |

   For FoundationGeo, almost all of the gain is image-level: its unit offsets are already small, and the head adds a little offset error. Inside Argoverse, 47–57 % of MoGe's y* variance lies *between camera slots of the same rig* [re-analysis, R04], and the head learned those slot offsets.

2. **The out-of-domain failure is mainly a miscalibrated intercept and amplitude, not a total loss of information.** In all 30 leave-one-domain-out units (3 foundations × 2 regimes × 5 units), the head's prediction is *positively* correlated with the oracle on the held-out unit (r = 0.02–0.77; mean 0.42 unknown camera, 0.34 known camera) [measured-V6, V613]. Yet the head beats a trivial training constant in only 14/30 units and the baseline in only 11/30 [re-analysis, R01-6].

   A positive within-unit correlation that coexists with a net regression is the signature of an **offset/amplitude problem**. This makes one cheap test decisive: ITR-01/02 in `PROPOSED_EXPERIMENTS.md`.

   Some offsets may not even be physical. SUN RGB-D's Xtion focal (570.3 px) matches TUM's published Xtion *IR* focal (567.6), not its *RGB* focal (535.4). The Xtion solver errors deviate by roughly the predicted −0.063 [re-analysis R06; hypothesis]. ITR-08 tests this.

3. **The final no-augmentation head is anti-equivariant to zoom.** On 581 dev orig/crop pairs (ViT-B, unknown camera) [re-analysis, R01-5]:
   - The oracle requires the correction to *rise* by +0.066 (mean) on the zoomed crop.
   - The head *lowers* it by −0.138, with correlation 0.22.
   - Its equivariance violation (RMSE 0.246) is **worse than a head that ignored the zoom** (0.150).
   - The crop-augmented head, rejected because it lost in-domain accuracy, has correlation 0.76 and violation 0.090.

   The recipe selected on in-domain dev therefore traded robustness for in-domain accuracy.

   Kinect v2, whose hold-out produced the headline +35.4 % regression, is the **widest-FOV camera in the cohort (HFOV 69.2°; every other camera ≤ 63°)** [re-analysis of the manifests]. Holding it out is a focal *extrapolation*, which FoundationGeo's authors identify as a key metric-generalisation bottleneck [literature].

   The known-camera regression (+20.8 %) therefore does **not** show that camera information is irrelevant. With true K, `log f_true` is still a head input, and for Kinect v2 it lies outside the training range. I call this the *camera-as-identifier* hypothesis. It is testable (ITR-03).

4. **Fundamental limits.**
   - Absolute scale is **not identifiable** from projective geometry: S1 shows the image of any λ-scaled scene equals the original to machine precision.
   - Focal length is identifiable from perspective only in proportion to the relative depth spread.
   - Every common monocular metric cue (object size, camera height, standard structures) measures Z/f, not Z. In unknown-camera mode such cues inherit focal error with elasticity 1, while the MoGe-type pipeline inherits it with elasticity ε ≈ 0.45–0.60 [re-analysis R01-3; simulation S1-D].
   - Consequently, physical-size priors **barely help without a better focal estimate**. Joint focal/scale inference with an independent focal cue is the mathematically correct combination [simulation S2-C].

5. **Why the other negative results happened** (mathematical explanations, each tied to evidence):
   - **Capacity** is irrelevant once the feature/target mutual information is exhausted.
   - **Regional attention** adds little because regional evidence from one encoder is highly correlated. For example, 24 cells at ρ = 0.5 give n_eff ≈ 1.9 [simulation S2-D].
   - **Distributional heads** cannot beat an AbsRel-trained deterministic head except through per-image variance tilts. In S4 those tilts are worth 0.5–2 % [simulation].
   - **Uncertainty gating** cannot beat "always correct" under a calibrated posterior. It can help out of domain only if the uncertainty detects the shift, and aleatoric σ does not [simulation S4-B; decision theory, §2.6].
   - **Stronger foundations leave less transferable residual** (the orthogonality principle, §2.7). In S3-B, as the simulated foundation gets stronger, in-domain residual-head gains shrink and new-domain gains become losses. This matches the observed ordering ViT-B > ViT-L > FoundationGeo [simulation; consistency with measured-V6, not proof].

6. **More cameras alone will not fix this.**
   - When each dataset has one camera, camera effects are confounded with label and protocol offsets.
   - In the calibrated simulation (S3, between-domain variance share ≈ 0.13 as measured), a flexible ERM head is still well behind at 20 one-camera domains: new-domain −9.3 %, versus −15 % to −17.5 % for a within-domain (fixed-effects) estimator at 3–5 domains. It only catches up near 40 domains (−16 %).
   - Label or sensor offsets are never learnable, whatever the number of domains.

   What the data should provide is **de-confounded** variation: several cameras on the same scenes, and the same camera across sensors and scenes. Label-free multi-camera images can enforce the equivariance constraint.

7. **Recommendation.** Keep the V6 head and its D = D0 e^ŷ parameterisation. Change *how it is trained and deployed*. Ranked in §8:
   - **(1) Offset-absorbing hierarchical training with a transfer-calibrated amplitude.** Training-only nuisance offsets per domain or camera unit, the deployment intercept set to the population mean, and the amplitude α chosen by leave-one-unit-out.
   - **(2) A camera-explicit, zoom-equivariant parameterisation.** Remove camera-identity shortcut channels, recompose depth at an estimated focal through physics, and add a label-free crop-consistency loss.
   - **(3) Multi-foundation focal consensus and log-depth fusion.** Raw ViT-L + FoundationGeo is already −9.5 % in-domain [measured-V6] with no learned parameters. Their solver focal errors are nearly uncorrelated (r = 0.04 on dev) [re-analysis R02].

   Physical size and camera-height priors (formulation F) have the highest long-run ceiling because they bring *external* information. They are partly established in recent literature (MAGE, UniMetric, GVDepth, Metric-from-Human, RSA). They need new models and data, so they should follow only after cheap diagnostics (ITR-06).

**No new performance claim is made.** Each recommendation comes with a pre-registrable falsification test.

---

## 2. Critical review of the current V6 mathematics

### 2.1 Target and loss (correct as implemented)

A_v(y) = Σ_u (D0/g)\|e^y − g/D0\| / N_v is a weighted L1 in e^y. Its minimiser is the weighted median of g/D0 with weights D0/g. This matches `cachedata.oracle_log_scale` and `oracle.best_scale` (unit-tested in V6).

The training loss `scale.pixel_loss` + 0.1\|ŷ − y*\| optimises the deployment metric directly, which is sound.

Two consequences matter for transfer:

- **(a) The optimum is tilted toward under-prediction.** If the pixel log-residual X = log(g/D0) is N(μ, v), then E\|e^{a−X} − 1\| is minimised at a* = μ − v (the tilted median; V5 verified the −σ² shift). The AbsRel-optimal correction therefore depends on the *within-image residual variance v*, which differs between dense structured-light GT and sparse lidar GT. Part of the "domain offset" in y* is a property of the GT support and noise, not of the scene's scale [hypothesis; ITR-07 tests it].
- **(b) y* depends on which pixels carry GT.** The scalar is fitted to GT-covered pixels: ≈ 2 % lidar pixels concentrated on the ground and on near objects (Argoverse), versus dense coverage up to 10 m (SUN RGB-D). If the foundation has a spatially varying residual — which the oracle ladder shows it has (4×4 field: 0.0455 → 0.0374 on held-out blocks, FoundationGeo) — then two sensors observing the *same* prediction produce different y*.

### 2.2 Inputs: deployable, but not invariant

The 16-d geometry vector (`scale.geometry_features`) is free of ground truth, and the code agrees with the session-1 leakage statement. Session 2 is auditing this further. The problem is identifiability, not leakage. Several channels are near-perfect identifiers of the camera family or dataset:

- `log f` and `log f − log f_u`. With one camera per SUN sensor, `log f_true` is a categorical label in the K regime.
- `log(W/H)`. Argoverse ring-front-center is portrait; Kinect v2 is 1.38; the others are 1.31–1.33.
- Absolute log-depth quantiles. Argoverse median ≈ 20 m vs SUN ≈ 2 m.
- 1,536–2,048 standardised pooled-token dimensions.

An ERM head has no incentive to prefer physically causal channels over identifying ones. Nothing in the objective or parameterisation encodes which transformations should leave the output invariant (flip), which should change it in a known way (zoom), and which carry information (true focal).

### 2.3 Training and selection protocol

- Early stopping uses held-out *groups of the same domains*, and the recipe (no crop augmentation) was chosen on in-domain dev (this is disclosed). Both select for in-domain calibration. The re-analysis shows that the rejected crop-augmented head was far better at zoom equivariance (§1, point 3).
- **"seedmean" is a 3-member ensemble of log predictions.** In `src/v604_scale.py` (lines 128–134), the three seeds' ŷ are averaged and the AbsRel of the averaged prediction is evaluated. It is not an average of the three seeds' metrics. That is why the seedmean gain (−23.9 %) is larger than every individual seed (−22.0 / −23.3 / −23.2 %, ViT-B). Both are legitimate, but the reported number is an ensemble. Session 2 is reconciling this; I record the code fact only.
- **Clipping ŷ to the 0.5–99.5 % range of the training y* bounds the damage on new domains.** It also means the head can never correct a new domain whose needed correction lies outside the training range.

### 2.4 The camera pathway

In MoGe-type models, the focal affects metric depth *only through the shift*. A forced focal f′ = f e^δ is compensated by the shift Δt that minimises Σ_i x_i²(Δt/z_i − δ)², giving

  Δt = δ · z̄_w,  z̄_w = Σ_i (x_i²/z_i) / Σ_i (x_i²/z_i²),  so  Δlog z_i ≈ δ z̄_w / z_i.   (2.4.1)

The pixel elasticity z̄_w/z_i is **non-uniform**: near pixels move more than far ones. A focal error is therefore partly a shape distortion and not a pure scale error. In S1-D, at ρ_depth = 0.5 and δ = 0.15 the pixel log-depth change has a standard deviation of 0.043 [simulation].

The image-level elasticity falls from ≈ 1.0 (small depth spread) to 0.45–0.85 (large spread) [simulation S1-D]. On real dev data the measured slope of e_cam on δ_f is −0.45 (ViT-L), −0.53 (ViT-B) and −0.60 (FoundationGeo), with correlation −0.73 to −0.90 [re-analysis R01-3]. The camera solve accounts for 23–30 % of var(y*_U), measured as the covariance share cov(e_cam, y*_U)/var(y*_U). The remaining 70–77 % is metric-scale error that would persist even at the true focal.

### 2.5 What the head can and cannot know about the camera

In-domain, f_true is constant per camera unit. log f_u − (unit constant) = δ_f, so a head that recognises the unit can remove e_cam. That explains why G2's learned camera estimator adds only 0.3–2.9 pp after the scale head: the head already does the same recognition.

Out of domain, recognition is impossible, and the camera information has to come from perspective (the solver) or from an independent estimator. The leave-one-dataset-out (LODO) focal RMSE of 0.14–0.59 for the token ridge models confirms that recognition does not transfer [measured-V6].

### 2.6 Decision theory of the distributional and gating experiments

For a posterior y ~ N(μ, σ²) and pixel residual variance s², the AbsRel decision is a* = μ − (σ² + s²) (§2.1). A deterministic head trained with pixel AbsRel already learns E[a* | x]. The only extra value of a distribution is the per-image variation of σ² + s².

In S4-A, with realistic magnitudes, that variation is worth −0.56 % to −2.0 % AbsRel [simulation]. This is consistent with V605: more information, the same decisions.

**Gating.** Under a calibrated posterior, the Bayes decision a* minimises posterior expected loss among *all* decisions, including a = 0. Applying the correction is therefore never worse *in expectation for any image*, and the risk–coverage curve is monotone. This is a theorem, not an empirical accident. It holds even though ≈ 30 % of individual images get worse (S4-B: 30.3 % in the simulation; V6 measured 21–42 % of images worse in-domain, from `frac_images_improved` 0.58–0.79 in G1).

Gating can help only when the posterior is miscalibrated (an unseen domain) *and* the gating score detects the miscalibration. Aleatoric σ does not: in S4-B, under a +0.10 offset on half the images, σ-gating matched random gating, while an oracle shift detector would help (0.1281 vs 0.1313 AbsRel at 50 % coverage) [simulation]. A useful gate must be a *domain-shift detector* (feature density or ensemble disagreement), not predictive σ.

### 2.7 The orthogonality principle (why stronger foundations leave less transferable headroom)

Suppose the foundation's metric head approximates ŝ_P(φ) ≈ E_P[log s | φ] under its pretraining distribution P with features φ. Then the residual y* = log s − ŝ_P satisfies E_P[y* | φ] = 0. On a target mixture Q, a residual head on the same features learns

  E_Q[y* | φ] = E_Q[log s | φ] − E_P[log s | φ] =: Δ_Q(φ),   (2.7.1)

which is the *difference between two conditional expectations*: a property of the (P, Q) pair, not of the physics. On a new domain Q′ the head helps (in L2) iff 2⟨Δ_{Q′}, Δ̂_Q⟩ > ‖Δ̂_Q‖², i.e. only if the Q′ shift resembles the Q shift.

The V6 head also sees ψ ⊃ φ: the solver focal and shift, and statistics of the *recomposed* depth, which the foundation's scale head never sees. E_P[y* | ψ] ≠ 0 is therefore possible, and that "structural" part *can* transfer.

**Prediction.** A weaker foundation has a larger structural (common) residual, so its residual head transfers better. A stronger, better-calibrated foundation leaves mostly Δ_Q, so its head transfers worse.

In S3-B, the residual head's new-domain RMSE goes from −34 % (weak foundation, k = 3 of 20 features) to +9 % (strong, k = 20), and the fraction of new domains improved from 100 % to 22 % [simulation]. The measured V6 pattern has the same ordering: in-domain oracle fraction 0.41 / 0.36 / 0.20, and LODO units improved 4/6 (ViT-B), 1/6 (ViT-L), 2/6 (FoundationGeo) [measured-V6]. This is consistency, not proof.

### 2.8 Summary of the mathematical critique

| Item | Status |
|---|---|
| Target / loss / oracle | Correct; optimises the deployment metric |
| Leakage (GT in features) | None found in the code I read; session 2 audits further |
| Invariance or equivariance structure | **Absent**; the head is measured to be anti-equivariant to zoom |
| Camera pathway | Implicit (log f as a feature); physically meaningful only in-domain |
| Separation of nuisance offsets | **Absent**; the head is incentivised to learn dataset, camera-unit and label offsets |
| Selection protocol | In-domain-optimal; rejected the more robust crop recipe |
| Reporting | "seedmean" = prediction ensemble (correct but under-labelled); LODO table lacks CIs |

---

## 3. Fundamental scale-identifiability analysis

### 3.1 Projective geometry

A pinhole camera maps a camera-frame point (X, Y, Z) to x = f X/Z + c_x and y = f Y/Z + c_y.

1. **Global similarity.** (X, Y, Z) → λ(X, Y, Z) leaves every pixel unchanged. S1-A: maximum difference 1.1 × 10⁻¹³ px for λ from 0.1 to 1000 [simulation]. *Absolute scale is unobservable from geometry, whatever the scene, the camera or the resolution.*

2. **Focal–distance coupling (dolly zoom).** Map (f, Z) → (k f, Z + (k − 1) Z̄). The pixel change is approximately |k − 1| · |x − c| · |1 − Z̄/Z|, i.e. first order in the relative depth spread ρ_depth. It is exactly zero for a fronto-parallel scene (S1-B: 3 × 10⁻¹⁴ px at ρ_depth = 0) [simulation].
   - **Without a 3-D shape prior**, the focal is not identifiable at all, because depth along every ray is free.
   - **With a shape prior** — an affine-invariant point map, Manhattan structure, or known right angles — the focal becomes identifiable with precision that grows with depth spread.

3. **Focal from a predicted affine-invariant point map** (the MoGe solver). With iid pixel noise σ, the Cramér–Rao bound gives sd(log f) ∝ σ / (ρ_depth √N). In S1-C, sd(log f) is 0.0093 at ρ_depth = 0.05 and 9 × 10⁻⁴ at ρ_depth = 0.5 (σ = 2 px, N = 1,000; 0.023 at ρ_depth = 0.05 with σ = 5 px), and corr(log f, t) → 0.9999 as ρ_depth → 0 [simulation].

   The measured solver RMSE (0.06–0.11) is **orders of magnitude above the iid bound** except for near-flat scenes. Real focal error is therefore dominated by *systematic shape error of the point map*, not noise. Better geometry, not more pixels, improves the focal.

### 3.2 What needs the intrinsics

Given the true intrinsics and a correct relative shape, every remaining ambiguity is the global λ. Depth then follows from any single physical length (Z = f H/h), the camera height (Z = f h_c/(y − y_h) for ground points, with y_h the horizon row), or any metric prior.

Without the intrinsics, apparent-size cues determine **Z/f**, not Z. The canonical-camera idea in Metric3D (CSTM) [literature] is exactly this observation.

### 3.3 Learned physical-size priors and environment assumptions

| Source of metric information | Determines | Needs f? | Typical prior width (log sd) | Fails when |
|---|---|---|---|---|
| Familiar object size (person height, door, car) | λ via Z = fH/h | yes (elasticity 1) | person ≈ 0.04–0.06; doors ≈ 0.05; cars ≈ 0.1–0.15; furniture ≈ 0.1–0.2 [order-of-magnitude assumptions, not measured here] | toys, models, children vs adults, atypical objects |
| Camera height above a ground plane | λ via h_c | through the horizon and ground geometry | Generic photos ≈ 0.3+. A fixed platform (one car rig) can be ≪ 0.05 [assumption] | indoor without visible floor, drones, unusual mounting |
| Standardised structures (stairs, lanes, ceiling height, tiles) | λ | yes | ≈ 0.05–0.1, region-dependent [assumption] | regional standards differ |
| Global scene statistics ("gist"; Torralba & Oliva 2002) | E[log Z̄ \| scene type] | weakly | broad (scene-type mixture) | atypical scenes |
| Repeated structures, texture gradients | relative depth or orientation only | — | no metric content unless the period is standardised | — |
| Surface orientation, vanishing points | f, the horizon, relative shape | — (they *provide* f) | — | weak perspective |
| Defocus blur, atmospheric attenuation | metric depth only with aperture/focus distance or extinction β | aperture etc. | — | unknown camera or atmosphere |

The "learned" priors in a foundation already include all of these implicitly: MoGe-2's scale head reads the class token.

**Information is "new" only if it is conditionally informative given the foundation's features**, i.e. I(cue; y* | φ) > 0. The measurable proxy is the partial correlation of a cue with y* after conditioning on the head prediction (ITR-06).

### 3.4 Can V6's current features distinguish the factors?

| Change in the world | Effect on the image | What V6's inputs can see | Distinguishable? |
|---|---|---|---|
| Focal length (same position) | Zoom about the principal point. Perspective is unchanged for the visible content | solver f_u (via the point map's perspective); tokens (FOV "look") | **Partly**, through perspective with sd 0.06–0.11 on dev; in-domain mainly by camera-family recognition |
| Camera-to-object distance | Apparent size ∝ 1/Z; perspective changes | relative depths (point map); D0 via s_m | Relative changes yes; absolute only via the s_m prior |
| Physical object size (same angular size) | None, if the scene scales with it | semantics in tokens | **Only via learned size priors** (no geometric signal) |
| Global scene scale | None (§3.1-1) | — | **No** (prior only) |
| Image crop + resize (centred) | Exactly equivalent to a longer focal from the same centre of projection | f_u ↑, quantiles change, tokens change | **The right answer is known** (true depth unchanged on the overlap), but the head is **anti-equivariant** [re-analysis R01-5] |
| Off-centre crop | Principal-point shift | MoGe assumes a centred principal point → solver misspecification | Not modelled. It contaminates the cached crop experiments (random offsets) |
| Image resize (whole image) | Pixel focal × r, FOV unchanged | fixed feed short side 384 → absorbed | Invariant by construction |
| Perspective distortion (wide angle) | Stronger depth-dependent magnification | point map + solver | Yes for relative geometry; extrapolation risk outside the training FOV range (47–63° plus Kinect v2 at 69°) |

### 3.5 Physically different scenes with indistinguishable images

1. **Any λ-scaled copy**: a dollhouse vs a real room, a model railway vs a real railway.
2. **A dolly-zoom pair for a low-depth-spread scene**: telephoto of a distant facade vs a normal lens closer to a smaller facade.
3. **Crop of a wide-angle image vs a telephoto image** from the same centre of projection. These are *identical* photographs apart from resolution, blur and noise. This is not an ambiguity but an equivalence, and it is what makes the zoom-equivariance constraint exact (formulation D).
4. **Photographs of photographs, screens and mirrors.**
5. **Scenes whose objects are atypically sized** (giant furniture installations, miniature cars), where semantic priors mislead with confidence.

No method can recover λ exactly in cases 1, 2 (without f), 4 and 5. The best possible output is a calibrated *prior* over λ.

### 3.6 Consequence for unknown-camera metric cues (key derivation)

Write the target t = y*_U = ℓ − ε δ_f, where ℓ = y*_K is the error at the true focal. A size or ground-plane cue evaluated with the assumed focal f_u gives

  m_S = log(D_cue / D0_U) = t + δ_f + e_S = ℓ + (1 − ε) δ_f + e_S.   (3.6.1)

The cue's focal coefficient (1 − ε ≈ +0.5) and the target's (−ε ≈ −0.5) differ. A plug-in fusion that treats m_S as an unbiased measurement of t is therefore biased by δ_f.

S2-C uses the measured magnitudes (sd δ_f = sd ℓ = 0.07, ε = 0.5). The prior-only sd of t is 0.078 [simulation]. A size cue with τ = 0.05 gives:

| Method | sd of t |
|---|---|
| plug-in | 0.073 |
| joint Gaussian inference, no focal cue | 0.068 |
| joint, with an independent focal cue of sd 0.07 | 0.057 |
| joint, with a focal cue of sd 0.03 | 0.047 |
| known camera + the same size cue | 0.041 |

A cue whose focal elasticity *equals* the target's (−0.5) would give 0.042 without any focal cue (S2-C elasticity sweep).

**Conclusion.** In unknown-camera mode, physical priors and focal estimation are complements, not substitutes. Physical-prior work without a cross-domain focal estimate has low expected value.

---

## 4. Potential causes of cross-domain failure

| # | Explanation | Status | Evidence |
|---|---|---|---|
| 1 | **Domain and camera-unit offset learning** (dataset recognition) | **Supported** | R05: 64–76 % of MoGe in-domain MSE reduction is domain and unit offsets. R04: Argoverse slot η² 0.47–0.57 for MoGe; head slot η² 0.62–0.72. LODO: the head beats the constant in only 14/30 units. In-domain the FoundationGeo head *adds* offset error (0.0004 → 0.0005 U; 0.0006 → 0.0007 K) |
| 2 | **Camera channels used as family identifiers; FOV extrapolation** | **Supported circumstantially; causal test pending** | Kinect v2 HFOV 69.2° vs ≤ 63° elsewhere. Kinect v2 hold-out is worst for ViT-L (U +35 %, K +21 %), FoundationGeo U (+28 %) and ViT-B K (+30 %), but improved for ViT-B U (−12.7 %). The no-aug head is anti-equivariant (R01-5). FoundationGeo paper: performance drops when test intrinsics fall outside training coverage [literature] |
| 3 | **Sensor supervision / label / metadata offsets** | **Partly supported; a specific metadata hypothesis for Xtion** | Domain means of y*_K agree across four very different foundations (correlation of domain means 0.70–0.92, 5 points) [re-analysis R01-2]. Xtion: all four over-predict with known K by 8–18 % (−0.082 to −0.179), but there are only 3 dev groups. **R06:** SUN's Xtion intrinsics (fx = 570.3 px at 591×441, identical for all views) match TUM's published Xtion *IR* focal (567.6, log ratio 0.005) and are 6.5 % above TUM's Xtion *RGB* focal (535.4, log ratio 0.063). If the SUN "true" focal overstates the RGB focal by ≈ 0.063, every solver's δ_f on Xtion should sit ≈ −0.063 below its dev-wide bias. Observed: −0.080 (ViT-B), −0.044 (ViT-L), −0.082 (FoundationGeo) [re-analysis; different physical Xtion units, so a hypothesis only]. That would make part of the Xtion "domain offset" a *metadata* error, learnable only as a nuisance. Kinect v2 shows no large shared offset (+0.015…+0.033 MoGe/FoundationGeo; −0.041 Depth Pro 2). Structured-light vs ToF Kinects have different systematic errors [literature: Sarbolandi et al. 2015] |
| 4 | **Sparse vs dense GT support** | **Hypothesis** (mechanism in §2.1) | Not measured. ITR-07 measures the shift of y* when dense GT is subsampled to a lidar-like support |
| 5 | **Different depth distributions** | **Plausible, untested causally** | Absolute log-depth quantiles are inputs and identify the dataset (Argoverse ≈ 20 m vs SUN ≈ 2 m). Session-2 ablations A/E/F address this |
| 6 | **Feature distribution shift** | Expected; not by itself a cause | Pooled tokens trivially identify the dataset (session 2 measures decodability). Shift matters only through #1, #2 and #7 |
| 7 | **Changed feature→target relationship** (slope heterogeneity) | **Partly supported** | Held-out within-unit correlations of 0.02–0.77 are below in-domain values (0.53–0.77). In-domain FoundationGeo-K calibration slope is 0.66 (over-confident). With correlation ρ the optimal amplitude is ρσ_y/σ_ŷ. If the deployed amplitude stays at the in-domain value while ρ halves, the image-level part becomes neutral at best (§4.1) |
| 8 | **Irreducible uncertainty** | Real; size unknown | Within-scene-group sd of y* is 0.047–0.093 on dev [re-analysis R01-1]; the in-domain head residual RMSE is 0.057–0.072 |
| 9 | **Training objective / selection mismatch** | **Supported as a contributor** | ERM with in-domain early stopping. The recipe chosen on in-domain dev rejected the crop-robust head (R01-5) |

### 4.1 A quantitative bound for the current features

Let r = ŷ − y* on a new unit. Then

  E[r²] = (m_ŷ − m_y)² + σ_ŷ² + σ_y² − 2ρ σ_ŷ σ_y.

With the intercept fixed to the population mean (residual offset variance σ_a²) and the optimal amplitude ρσ_y/σ_ŷ, the best achievable value is E[r²] = σ_a² + (1 − ρ²) σ_y².

At the measured held-out within-unit correlations (mean 0.42 U, 0.34 K), the image-level component can lower within-unit MSE by at most 1 − (1 − ρ²) ≈ 18 % (U) or 12 % (K). That is about 9 % / 6 % in log-RMSE, before any offset error [derivation; linear-Gaussian approximation].

This is the realistic ceiling for the current features out of domain. It is positive but modest, and a mis-set intercept or amplitude can easily turn it negative, which is what LODO shows. Formulation E is designed to realise this ceiling instead of losing it.

### 4.2 Will acquiring more cameras solve the problem?

**Not by itself.** Four reasons:

1. **The domain-scaling curve was measured in-domain.** V610's dev domains are the training domains, so the curve says nothing about unseen domains.
2. **Confounding.** With one camera per dataset, the between-domain regression of offsets on log f estimates the camera effect γ with standard error ≈ σ_a / (√D · sd(log f)), and label offsets a_d are never learnable. In S3 [simulation]:
   - In the label-offset-dominated scenario, no learned method gets below the oracle-transferable floor (≈ −10 % to −14 %).
   - Flexible ERM is *still worse than identity at D = 40* (+3.2 %).
   - In the scenario calibrated to V6 (between-domain variance share 0.13), flexible ERM needs ≈ 13–20 domains to give a gain clearly beyond noise (−4.9 % at 13, −9.3 % at 20, still +4.0 % with FOV extrapolation at D = 5). A within-domain (fixed-effects) estimator reaches −15 % to −17.5 % at D = 3–5.
3. **The FOV range must be covered**, or the camera term must be supplied by physics rather than learned.
4. **De-confounded data is worth more per byte than more datasets:**
   - **Same scenes, several cameras.** Argoverse 2 includes front stereo cameras in addition to the ring cameras, with different intrinsics [to verify before use].
   - **Same camera, several sensors/scenes.** Kinect v1 in SUN and in TUM; Xtion in SUN and in TUM fr3, as session 2 plans.
   - **Unlabeled images from many cameras**, used only for the label-free equivariance constraint.

### 4.3 Can invariance constraints help without losing metric information?

It depends on whether the transformation's effect on true depth is known.

- **Exact equivariance (no information loss):** centred crop and zoom (true depth unchanged on the overlap) and horizontal flip.
- **Do *not* demand invariance to the focal or camera identity.** The true focal is metric information. Route camera information through an explicit physical channel (recomposition at an estimated focal), and forbid the *learned* channel from encoding camera or dataset identity.
- **Invariance to dataset identity** is appropriate for label offsets, which are nuisance. It removes genuine *between-dataset* scene-scale effects only if those effects are purely between datasets.
  - The fixed-effects estimator keeps within-dataset relationships and drops between-dataset offsets.
  - A hierarchical estimator reinstates between-dataset effects only through explicit physical covariates, with shrinkage.

---

## 5. Literature and novelty audit

All identities were checked on 2026-12-17 via the arXiv API, arXiv abstract pages, CVF/NeurIPS/ECVA pages or official repositories. Earlier-era items not re-verified on the web are marked "(classic)".

### 5.1 Relevant work

| Work (identity, date) | Actual contribution relevant here | Relation to the proposals |
|---|---|---|
| MoGe-2, arXiv 2507.02546 (2025-07) | Metric point map = affine-invariant geometry + metric scale | The base pipeline; the shift-mediated focal path (§2.4) |
| FoundationGeo, arXiv 2607.11588 (ECCV 2026) | Pixel-wise scale field + ray-direction correction; **identifies focal-distribution mismatch as a key zero-shot bottleneck**; synthesises focal-diverse data | Supports cause #2; motivates the physics camera channel |
| MoGe-3, arXiv 2607.17967 (2026-07) | Sparse volumetric refinement of fine detail | Not scale-related |
| Depth Pro 2, arXiv 2611.26603 (2026-11) | Native-resolution metric depth; separate focal estimator | An independent focal cue (formulation B/G) |
| "What the Averages Hide", arXiv 2611.20518 (2026-11/12) | 12 models: ≈ 79 % of failures are scale, not structure; failures are shared across models; GT intrinsics reduce but do not remove failures | Independent support for "scale is the open problem" and for shared-failure (label or ambiguity) effects |
| Metric3D, ICCV 2023 | Canonical camera space transformation (depth ∝ f) | Formulation A (normalisation) |
| DMD, arXiv 2312.13252 | FOV conditioning + FOV augmentation, log-depth | A, D |
| UniDepth (CVPR 2024), UniDepthV2 (arXiv 2502.20110, TPAMI 2026) | Self-promptable camera module; pseudo-spherical output disentangling camera and depth | B, E (explicit camera separation) |
| ZeroDepth, arXiv 2306.17253 (ICCV 2023) | Input-level geometric (ray) embeddings for scale-aware zero-shot depth | A |
| CAM-Convs, arXiv 1904.02028 (CVPR 2019) | Camera-aware convolutions for multi-camera generalisation | A |
| Depth Any Camera, arXiv 2501.02464 (CVPR 2025) | Zero-shot metric depth for arbitrary camera models | A, D |
| GeoCalib, arXiv 2409.06704 (ECCV 2024); Perspective Fields, arXiv 2212.03239 (CVPR 2023); WildCamera, arXiv 2306.10988 | Single-image calibration from geometry, with uncertainty (GeoCalib) | Independent focal cues for B |
| IntriAdapt, arXiv 2610.24607 (2026-10) | Uses known intrinsics as a test-time geometric verifier for LoRA adaptation of a frozen geometry model | Known-K regime; a cousin of D (self-consistency without depth labels) |
| Hoiem, Efros, Hebert, "Putting Objects in Perspective" (CVPR 2006 / IJCV 2008; classic, pages verified) | Joint probabilistic inference of camera height, horizon and object sizes with priors | **F and B are established in classical form** |
| Single View Metrology in the Wild, arXiv 2007.09529 (ECCV 2020) | Learned single-view metrology using object priors | F |
| Torralba & Oliva, "Depth estimation from image structure" (TPAMI 2002) | Absolute mean depth from global image statistics | The "scene-scale prior" that foundations already encode |
| van Dijk & de Croon, arXiv 1905.07005 (ICCV 2019) | Networks use vertical image position (a camera-pose prior) rather than apparent object size | Mechanism for camera-specific shortcuts (cause #2) |
| Kinoshita & Nishino, arXiv 2312.04530 (ECCV 2024) | Camera-height invariance within a sequence as metric supervision | F (camera-height cue) |
| GVDepth, arXiv 2412.06080 (ICCV 2025) | **Probabilistic fusion of object-size and vertical-position cues**; canonical representation decoupling camera setup | **Closest prior art to B + F** (ground vehicles) |
| Metric from Human, NeurIPS 2024 | Human-body priors via generative painting for test-time metric scale | F |
| RSA (NeurIPS 2024, arXiv 2410.02924); TR2M (arXiv 2506.13387, CVPR 2026); "Language as Prior, Vision as Calibration" (arXiv 2601.01457, 2026-01) | Global scale (and shift) of frozen relative depth from language and vision, trained across datasets with zero-shot transfer tests | **Closest prior art to "frozen backbone + small scale head"**; G, F |
| UniMetric, arXiv 2610.16945 (2026-10) | VLM object-height intervals → convex reconciliation of a shared scale | F (interval/robust aggregation) |
| MAGE, arXiv 2612.17342 (2026-12-10) | "Accidental rulers": per-object log-size distributions, conditionally independent given log-scale; a 100 k-frame metric dataset | **F in essentially the proposed probabilistic form** |
| ScaleDepth, arXiv 2407.08187 | Decomposes metric depth into semantic-aware scene scale + relative depth | A, E |
| MiDaS, arXiv 1907.01341 | Scale-shift-invariant losses to mix datasets with incompatible annotations | E (dataset offsets as nuisance) — established |
| Anchor regression (Rothenhäusler et al., JRSSB 2021, arXiv 1801.06229); IRM, arXiv 1907.02893; V-REx, arXiv 2003.00688; GroupDRO, arXiv 1911.08731; DomainBed, arXiv 2007.01434; Shortcut learning, arXiv 2004.07780 | Invariance and robustness objectives; ERM is hard to beat on DomainBed | H |
| RA-Depth (ECCV 2022) | Cross-scale depth-consistency loss (self-supervised) | D (consistency under scale change) |
| Sarbolandi et al., arXiv 1505.05459 (CVIU 2015) | Kinect v1 (structured light) vs v2 (ToF) systematic errors | Cause #3 |
| FounRef, arXiv 2609.29224 | Refines a frozen prior with sparse metric anchors | Out of scope (needs metric anchors at test time) |

### 5.2 Novelty classification of this review's proposals

I make no claim of novelty because a phrase is absent from search results; these are judgements from a limited audit.

| Proposal | Classification | Reason |
|---|---|---|
| Domain/unit/image decomposition of residual-head gains (R05) | **Established technique** (nested ANOVA) applied as a diagnostic | Standard statistics |
| E: nuisance-offset (fixed/random-effects) residual head + leave-one-unit-out amplitude | **Established technique applied in a different setting** | Mixed models; dataset-specific scale in MiDaS; domain-specific biases in DG |
| D: label-free zoom-consistency for a post-hoc metric-scale head | **Established technique applied in a different setting** | Consistency regularisation; FOV augmentation (DMD); cross-scale consistency (RA-Depth); intrinsics-as-verifier (IntriAdapt) |
| D: the paired-difference target Δ_T computable without GT (§6-D) | **Insufficient evidence to establish novelty** | Simple and likely used implicitly elsewhere |
| G/B: focal consensus across independent point-map foundations, then recomposition, then log-depth fusion | **Potentially novel combination** (insufficient evidence) | Ensembling and focal estimation are each established; I found no prior combination, but the search was limited |
| B: joint focal/scale posterior exploiting *different focal elasticities* of cues (ε ≈ 0.5 for MoGe-type depth vs 1 for size and ground cues) | **Potentially novel mathematical formulation; insufficient evidence** | Closely related to Hoiem 2006, GVDepth and MAGE, which do not, as far as I found, model the shift-mediated elasticity of affine-invariant pipelines |
| F: robust object/camera-height prior optimisation on a frozen foundation | **Established** (MAGE, UniMetric, MfH, GVDepth, Hoiem) | Value would come from the combination with B/E, not from F itself |
| Orthogonality-principle explanation of transfer vs foundation strength (§2.7) | **Insufficient evidence to establish novelty** (standard estimation theory) | Offered as explanation, not contribution |

---

## 6. Candidate mathematical formulations

Each formulation below gives its variables, derivation, diagram, supervision, inference procedure, advantages, limitations, failure modes, complexity and a minimal falsification test. Section §2's notation applies throughout.

### A. Physically normalised residual scale prediction

- **Variables.** f̂ is a fused focal estimate. D0(f̂) is the base depth recomposed at f̂ (1-D shift re-solve; no network pass). Learned features are x̃ = [log D0(f̂)_q − log f̂ (q ∈ quantiles), dimensionless shape statistics (quantile spreads), log s_m − log f̂, semantics].
- **Derivation.** For a size-based cue, log Z − log f = log H − log h. The foundation's implied belief is log D0 − log f_u = log H₀ − log h. Hence
  y*_U = [log f_true − log f_u] + [log H − log H₀] = (camera part) + (physical part),
  and the physical part is a function of *focal-normalised* depth. A learned head on x̃ should see a domain-stable relationship for the physical part. The camera part is handled by recomposition (D0(f̂) instead of D0(f_u)).

  This idealised size-based model has camera elasticity 1. For the MoGe-type pipeline the camera part is −ε δ_f with ε ≈ 0.45–0.60 (§2.4). Recomposing at f̂ handles either case, because it re-runs the actual shift solve.
- **Diagram.**
  ```mermaid
  flowchart LR
    I[image] --> F[frozen foundation: P, s_m, tokens]
    F --> S[solver f_u] --> C[focal fusion f̂]
    F --> R[recompose D0 at f̂]
    C --> R
    R --> N["normalise: log D0 − log f̂, shape stats"]
    F --> N
    N --> H[small head p̂] --> O["D = D0(f̂)·exp(p̂)"]
    R --> O
  ```
- **Supervision.** y* of the *recomposed* base depth: y*(f̂) on training data, with f̂ cross-fitted (out-of-fold).
- **Inference.** As in the diagram; no ground truth.
- **Expected advantages.** Removes the raw log f identifier from the learned channel. Physically grounded camera handling. Compatible with the V6 head.
- **Fundamental limitations.** It only helps if f̂ generalises. Normalised depth still encodes scene type (indoor/outdoor). The H₀ belief error is not observable.
- **Failure modes.** A biased f̂ shifts everything. The interpolation grid (±0.3 log) limits evaluation from the cache.
- **Complexity.** Low; it overlaps session-2 ablation F (`robust.feature_sets('F')`), which normalises by log f but does *not* recompose at a fused focal.
- **Minimal falsification.** LODO on Kinect v2 and Xtion with A-features vs raw features, all else equal (ITR-03). **Reject** if the held-out regression is not reduced by ≥ 10 pp on Kinect v2 (the FOV-extrapolation unit), or if in-domain dev loses more than 3 pp.

### B. Joint probabilistic inference over focal and metric scale

- **Variables.** θ = (δ_f, ℓ) with prior N(μ, Σ). Cues: m_k = a_kᵀ θ + e_k, with e_k ~ N(0, r_k²) (Student-t for robustness). Each cue's focal elasticity sits in a_k: foundation/target (−ε, 1); size/ground cue (1 − ε, 1) via (3.6.1); focal cue (1, 0); a second foundation's solver focal (1, 0) with its own bias.
- **Derivation.** The posterior is Gaussian: Σ_post = (Σ⁻¹ + Σ_k a_k a_kᵀ / r_k²)⁻¹. The target is t = cᵀθ with c = (−ε, 1). The AbsRel decision is a* = E[t] − (Var[t] + s²) (§2.6). Identifiability of δ_f requires a cue with a nonzero δ_f coefficient that is not collinear with the others.
- **Diagram.**
  ```mermaid
  flowchart LR
    F1[foundation 1: f_u1, D0] --> L[likelihoods with elasticities a_k]
    F2[foundation 2: f_u2] --> L
    FC[focal net / GeoCalib] --> L
    SZ[size / ground cues] --> L
    PR["prior N(μ, Σ) per population"] --> P["Gaussian / Student-t posterior over δ_f, ℓ"]
    L --> P --> D["decision a* = E t − Var t − s²"] --> O[D = D0 e^a*]
  ```
- **Supervision.** Cue biases and variances (r_k, the elasticities ε) are estimated on training views with known K, *per cue, not per domain*. The prior over ℓ comes from the head (E).
- **Inference.** Closed form, microseconds.
- **Expected advantages.**
  - Principled fusion of independent focal estimates. Measured: ViT-L and FoundationGeo solver focal errors correlate at r = 0.04; the consensus RMS is 0.053 vs 0.062/0.098 for the individual solvers [re-analysis R02].
  - Correct use of physical cues in unknown-camera mode.
  - Calibrated uncertainty.
- **Fundamental limitations.** Linear-Gaussian approximation. Elasticities vary per image with depth spread (S1-D: 0.45–1.0); ε(x) can be computed per image from the point map using (2.4.1). It cannot fix global similarity ambiguity.
- **Failure modes.**
  - Correlated cue errors treated as independent (over-confidence).
  - Biased cues on a new domain (the bias was estimated on training domains).
  - Size cues on toys and models (use heavy tails).
- **Complexity.** Low for focal-cue fusion (no new models). High if size cues are included (needs detection and priors; F).
- **Minimal falsification.** ITR-05. On dev, per held-out unit:
  - The bias-corrected inverse-variance focal consensus of ViT-L + FoundationGeo (+ Depth Pro 2 if available) must give a lower focal RMSE than the best single solver in ≥ 4/5 units.
  - The recomposed raw AbsRel must improve for ViT-L.
  - **Reject** if the consensus does not beat FoundationGeo's own solver on held-out units.
  - Model-based expectation from R02: ViT-L y*_U RMS 0.097 → ≈ 0.081 (true K: 0.076); FoundationGeo ≈ neutral. These are estimates from a linear elasticity model, not measurements.

### C. Scale evidence from relationships between image regions

- **Variables.** Region or object estimates m_j = θ + e_j with common-factor errors e_j = τ(√ρ c + √(1 − ρ) u_j). Pairwise relations r_ij = log(h_i/h_j) − log(H_i/H_j).
- **Derivation.**
  - With equicorrelation ρ, n regions have n_eff = n / (1 + (n − 1)ρ). For the 4×6 grid at ρ = 0.5, n_eff = 1.92 [simulation S2-D], so regional evidence from *one encoder* is worth little more than one global estimate. That is exactly V6's null result for attention and reliability pooling.
  - Pairwise relations are scale-free (θ cancels). They carry **no metric information**. Their value is consistency checking: detecting outlier objects (toys, children, mislabels) and disambiguating categories, which feeds robust weighting in F.
- **Diagram.** regional tokens → per-region (value, reliability) → *correlation-aware* aggregation, Σ⁻¹-weighted rather than a softmax average → θ. Pairwise consistency graph → outlier down-weighting.
- **Supervision.** Per-image y* plus an estimate of the cross-region error correlation.
- **Inference.** Generalised least squares, or a Student-t M-estimate (S2-B: Student-t + prior is the most robust: 0.037 vs mean 0.103 at 20 % outliers).
- **Expected advantages.** Only when regions carry *independent* physical evidence (different object classes with independent size priors).
- **Limitations.** Learned regional features from a shared backbone are strongly correlated, so the gain is small. V6 measured this.
- **Failure modes.** Over-counting correlated evidence gives over-confidence.
- **Complexity.** Medium.
- **Minimal falsification.** Estimate the inter-cell residual correlation of the existing reliability head (`ReliabilityHead.cells`) on dev. **If ρ̂ > 0.5, do not pursue learned regional pooling.** Pursue C only as part of F.
- **Recommendation.** Do not pursue as a standalone learned architecture (negative evidence plus theory).

### D. Metric correction that is equivariant under valid camera transformations

- **Variables.** T_{k,o} is a crop with offset o and zoom k (resize back to the feed size): f → k f, principal point c → k(c − o), true depth unchanged on the overlap Ω_T.
- **Derivation.** The final depth must satisfy D̂(Tx)(Tu) = D̂(x)(u) for u ∈ Ω_T. With D̂ = D0 e^ŷ:

  ŷ(Tx) − ŷ(x) = Δ_T(x) := −median_{u ∈ Ω_T} [log D0(Tx)(Tu) − log D0(x)(u)].   (6.D.1)

  Δ_T requires **no ground truth**: only two foundation passes and the known pixel correspondence. Loss:

  L_eq = Σ_{(x,T)} | ŷ(Tx) − ŷ(x) − Δ_T(x) |.

  It can be applied to **any unlabeled image from any camera**, so it adds FOV and content diversity without GT. A flip is the special case k = 1 with Δ_T = 0.

  **Use centred crops** (o = (1 − 1/k) c), or model the principal-point shift. MoGe assumes a centred principal point, and the cached V6 crops have random offsets.
- **Diagram.**
  ```mermaid
  flowchart LR
    X[unlabeled image x] --> T[centred crop-zoom Tx]
    X --> F1[foundation] --> H1["head ŷ(x)"]
    T --> F2[foundation] --> H2["head ŷ(Tx)"]
    F1 --> DT[Δ_T: median log-depth ratio on overlap]
    F2 --> DT
    H1 --> L["L_eq = |ŷ(Tx) − ŷ(x) − Δ_T|"]
    H2 --> L
    DT --> L
  ```
- **Supervision.** The labelled pixel loss on originals only, plus L_eq with weight λ on labelled *and* unlabeled images.
- **Inference.** Unchanged (single pass).
- **Expected advantages.**
  - Removes the measured anti-equivariance (violation 0.246 vs 0.150 for no head).
  - Makes the head's camera response physically consistent.
  - Directly attacks FOV extrapolation (cause #2) without the in-domain cost of GT-supervised crop augmentation, which oversampled crops 2:1 and changed the target distribution.
- **Fundamental limitations.**
  - Constrains only *relative* corrections within an orbit; it cannot fix the absolute offset of a new domain.
  - Crops lose context, so foundation outputs on crops are themselves noisier.
  - Zoom only simulates focal change, not a different lens, ISP or sensor.
- **Failure modes.**
  - A trivial solution if Δ_T ≈ 0 (the foundation is already consistent); then the loss only enforces invariance, which is harmless.
  - Too large a λ can reduce in-domain accuracy.
  - Off-centre crops inject misspecification.
- **Complexity.** Medium: one extra foundation pass per crop. ViT-B crop caches exist, but their D0 is stored only at GT-sampled pixels; a GT-independent fixed grid is needed for the label-free version.
- **Minimal falsification.** ITR-04.
  - (i) Measure the equivariance violation of the current heads on dev centred crops for all three foundations.
  - (ii) Train with L_eq using the *oracle* paired target Δy* first (an upper bound). **If even that does not improve held-out Kinect v2 by ≥ 10 pp at ≤ 3 pp in-domain cost, reject D.**
  - (iii) Then the label-free Δ_T version.

### E. Explicit separation of camera-, scene- and foundation-related errors (hierarchical nuisance model)

- **Variables.** The view-level target decomposes as

  y*_v = c_v + p(x_v) + b_{d(v)} + β_{c(v)} + ν_v,

  where c_v = −ε_v δ_f,v is camera-induced (§2.4), p is the transferable physical correction, b_d is a domain/label/support offset (nuisance), β_c is a camera-unit offset (nuisance or viewpoint bias; to be tested), and ν_v is irreducible.
- **Derivation.** Mixed-model objective:

  min_{h, b, β} Σ_v L_pix(v; ĉ_v + h(x_v) + b_{d(v)} + β_{c(v)}) + λ_b Σ_d b_d² + λ_β Σ_c β_c² + λ_dm Σ_d (mean_{v∈d} h(x_v) − mean_v h(x_v))².

  - The free offsets b and β *explain away* the between-unit variation, so the shared network h has no gradient incentive to encode dataset identity for offsets.
  - The demeaning penalty λ_dm → ∞ forces h to carry only within-domain variation. That is the fixed-effects estimator, and anchor-regression-like for intermediate values.
  - At deployment, b = β = 0 (the population mean). Set the amplitude α by leave-one-unit-out on the *training* units: α* = argmin_α Σ_{held-out unit} L_pix(ĉ + α h).
  - Expected out-of-domain error: σ_a² + (1 − ρ²)σ_y² (§4.1), versus ERM, which adds an extrapolated offset error of unbounded sign.
- **Diagram.**
  ```mermaid
  flowchart LR
    X[deployable features minus identity channels] --> H[shared head h]
    C[physics camera term ĉ from f̂] --> SUM
    H --> A[α from leave-one-unit-out] --> SUM["ŷ = ĉ + α h"]
    DID["domain / unit id (TRAINING ONLY)"] -.-> B[free offsets b_d, β_c] -.-> TRL[training loss]
    SUM --> TRL
    SUM --> O[D = D0 e^ŷ]
  ```
- **Supervision.** As V6, plus the domain/unit ids (training only, never at deployment).
- **Inference.** Identical to V6 (one forward pass of the head).
- **Expected advantages.** Directly targets the measured dominant mechanism (R05, R04). In the V6-calibrated simulation, the new-domain RMSE change at D = 5 was −17.5 % (fixed effects) vs −3.0 % (flexible ERM), at an in-domain cost of −22 % vs −33 % [simulation S3, not a prediction of the real magnitude].
- **Fundamental limitations.**
  - Discards genuine between-domain effects unless they are encoded through explicit physical covariates (the hierarchical variant).
  - With one camera per domain, the camera effect cannot be learned within a domain; it must come from physics (ĉ).
  - Accepts an in-domain loss by design.
- **Failure modes.**
  - If the relationship p differs across domains (slope heterogeneity), the shared h is mis-specified. The leave-one-unit-out α mitigates this.
  - Argoverse slot effects may be *genuine viewpoint biases* (MoGe in forward-looking road views); treating them as nuisance would throw away transferable information. Test both unit definitions.
- **Complexity.** Low: a bias branch, one penalty and a 1-D α search; CPU minutes on the existing cache.
- **Minimal falsification.** ITR-01 (diagnostic) and ITR-02. **Reject E** if, on the pre-registered leave-one-family-out (LOFO) units:
  - the aggregate change versus ERM is not better by ≥ 5 pp; or
  - fewer than 60 % of adequately sampled units improve versus the baseline.

### F. Optimisation-based metric recovery with learned physical constraints

- **Variables.** θ is the log global scale correction. ĥ_j is object j's extent along gravity in the current metric reconstruction. (μ_j, τ_j) is a log-size prior for its category, possibly a mixture with a "toy/atypical" component. ĥ_c is the camera height above a fitted support plane, with prior (μ_c, τ_c). ŷ and σ_ŷ are the head's estimate and its uncertainty.
- **Derivation.**

  θ* = argmin_θ Σ_j ρ_ν((log ĥ_j + θ − μ_j)/τ_j) + ρ_ν((log ĥ_c + θ − μ_c)/τ_c) + (θ − ŷ)²/σ_ŷ²,

  with ρ_ν the Student-t negative log-likelihood. Joint with focal per B: ĥ depends on f̂ through the back-projection.
  - **Break-even** (S2-A): to reduce the in-domain V6 residual sd (0.057) by 25 % with cue correlation ρ = 0.3 and correlation κ = 0.3 between the cue's common error and the head's error, one needs about 3 cues at τ ≲ 0.067 or about 10 cues at τ ≲ 0.076. A single cue needs τ ≲ 0.051 [simulation]. Out of domain (larger σ0 ≈ 0.08) the thresholds loosen to τ ≲ 0.08–0.11.
  - Robust aggregation is essential: S2-B, Student-t + prior RMSE 0.037 vs mean 0.103 at 20 % outliers.
- **Diagram.** image → [frozen foundation: point map] + [open-vocabulary detection/segmentation] + [size-prior source: table/VLM] + [gravity: plane fit / Perspective Fields] → robust 1-D optimisation (jointly with B) → θ*.
- **Supervision.** None for θ (external priors). The τ's are calibrated on training views; the head prior comes from E.
- **Inference.** A 1-D robust optimisation, milliseconds, plus detector cost.
- **Expected advantages.** The **only formulation that injects information external to the target datasets**: world knowledge of sizes. It is the most plausible route to genuine cross-domain scale accuracy, and recent literature (MAGE −24.2 % AbsRel on standard benchmarks, authors' claim) suggests the cue is strong.
- **Fundamental limitations.**
  - Needs f (§3.6).
  - Needs visible, recognisable, typical-size objects.
  - Indoor close-ups and textureless scenes have few cues.
  - Similarity ambiguity remains for miniature scenes.
- **Failure modes.** Detector errors, category-size heavy tails, gravity mis-estimation, correlated priors (all furniture biased by the same regional style).
- **Complexity.** High: detector and VLM weights (downloads; needs authorisation and budget), engineering, priors.
- **Minimal falsification.** ITR-06 first, with no new models: the camera-height cue from a ground-plane fit to the foundation's own point map. **Reject F-camera-height** if its partial correlation with y* given ŷ is < 0.15 in ≥ 3/5 units. The object-size pilot (ITR-10) follows only if authorised.

### G. Complementary geometry and metric predictions from multiple foundations

- **Variables.** For models m = 1..M: solver focal log f_m with bias b_m and error variance σ_m²; base depth D0_m(f) as a function of the focal used.
- **Derivation.**
  - **Focal consensus:** log f̂ = Σ_m w_m (log f_m − b̂_m), with w ∝ Σ⁻¹1 using the cross-model error covariance. Measured correlations: ViT-L/FoundationGeo r = 0.04; ViT-B/ViT-L 0.74 [re-analysis R02].
  - **Recompose** each D0_m(f̂).
  - **Log-depth fusion:** log D̂ = Σ_m π_m(u) log D0_m(f̂)(u), with π constant or driven by per-pixel agreement.
  - For two estimators with error sds σ1, σ2 and correlation ρ, equal weights give var = (σ1² + σ2² + 2ρσ1σ2)/4. With the dev values for y*_U (0.083, 0.074; ρ = 0.48) the averaged y* has sd 0.068 and RMS 0.071 vs 0.074 for FoundationGeo [re-analysis R02, approximate]. The measured raw-ensemble AbsRel gain (−9.5 %) also includes pixel-level shape averaging (pixel-residual correlation 0.78).
- **Diagram.**
  ```mermaid
  flowchart LR
    I[image] --> A[ViT-L: P_A, s_A, f_A]
    I --> B[FoundationGeo: P_B, S_B, f_B]
    A --> FC[bias-corrected focal consensus f̂]
    B --> FC
    FC --> RA["recompose D_A(f̂)"]
    FC --> RB["recompose D_B(f̂)"]
    RA --> FU[log-depth fusion]
    RB --> FU
    FU --> E[optional head per E/D] --> O[D]
  ```
- **Supervision.** Only a few scalars: per-model focal bias and variance, and fusion weights, estimated with known K on training views. Optionally the E head on top.
- **Inference.** Two foundation passes, roughly doubling latency.
- **Expected advantages.** **Transfer-safe**: few learned parameters, no target-domain mapping to memorise. Partially independent errors in both the camera and the physical-scale parts (e_cam correlation 0.40; y*_K correlation 0.57).
- **Fundamental limitations.** The gain is bounded by error correlation ((1 + ρ)/2 variance factor). Shared failures across models ("What the Averages Hide") are not averaged away. Twice the cost.
- **Failure modes.** One model failing catastrophically (Depth Pro 2's non-finite depths); use robust fusion (median of three, or agreement weighting).
- **Complexity.** Low to medium. Re-solving needs the stored point maps, or the cache's `logD_grid` interpolation for a first test.
- **Minimal falsification.** ITR-05 on held-out units. **Reject G** if the unlearned ensemble's gain over the better member is not consistently negative (better) across ≥ 4/5 units, or averages less than 3 %.

### H. Training objectives that encourage transferable relationships

| Objective | Mathematics | Prediction for V6 (from §2.7, §4 and S3) |
|---|---|---|
| ERM (V6) | min E_Q̄ L | Learns Δ_Q and offsets; fails out of domain unless the shift is shared |
| Fixed effects / nuisance offsets (E) | free b_d, β_c; demeaning λ_dm | **Best expected out-of-domain value per unit of complexity** (S3) |
| Anchor regression | min ‖(I − Π_A)(y − Xb)‖² + γ‖Π_A(y − Xb)‖² | γ < 1 is close to fixed effects; γ > 1 *up-weights* fitting domain means and **hurt** in the label-offset scenario (S3) |
| GroupDRO / worst-group (session-2 R4) | min max_d L_d | Lowers the worst *training* domain; cannot fix an unseen offset. Expect a small out-of-domain change |
| V-REx | min Σ L_d + λ Var_d(L_d) | Equalises training risks; can suppress offset learning partially |
| Episodic leave-one-out (session-2 R5) | meta-train/test splits across units | Approximates selecting for transfer; most useful **for choosing α and early stopping**, not for the weights |
| Consistency (D) | L_eq on unlabeled orbits | Fixes the camera response; orthogonal to offsets |
| Domain-adversarial (DANN) | min_h max_disc … | Not recommended first: unstable at ~1 k views, and it removes genuine scene-type information |

Gulrajani & Lopez-Paz (DomainBed) [literature] found well-tuned ERM hard to beat with generic DG objectives. The structural fixes (E, D) target the *identified* mechanism and are therefore expected to do better than generic DRO here [hypothesis].

The remaining items for H, as a recommended composite objective:

- **Variables.**
  - L_pix: the V6 pixel AbsRel loss.
  - L_d: the mean loss on training unit d.
  - b, β: nuisance offsets (E).
  - L_eq: the consistency loss (D).
  - α: the deployment amplitude.
- **Composite objective.**

  min_{h, b, β} Σ_v L_pix(v; ĉ_v + h + b_d + β_c) + λ_b‖b‖² + λ_β‖β‖² + λ_dm·demean(h) + λ_eq L_eq + λ_rex Var_d(L_d).

  Then α is chosen by leave-one-unit-out on the training units.
- **Diagram.** E's diagram plus the L_eq branch of D. The deployment path is unchanged from V6.
- **Supervision.** As V6, plus training-only unit ids and unlabeled crop pairs.
- **Inference.** A single head evaluation; ids and offsets are not used.
- **Expected advantages.** Each term addresses one measured failure:
  - the offsets → R05/R04;
  - L_eq → R01-5;
  - α → the out-of-domain amplitude (§4.1).
- **Fundamental limitations.** None of these terms creates new information. The out-of-domain ceiling stays at σ_a² + (1 − ρ²)σ_y² (§4.1).
- **Failure modes.**
  - Over-regularisation, which removes the in-domain gain.
  - Unit definitions that absorb genuine viewpoint effects.
- **Complexity.** Low to medium.
- **Minimal falsification.** Ablate one term at a time on leave-one-family-out (LOFO) folds: ITR-02 (offsets), ITR-04 (L_eq), ITR-09 (α), and V6S2 R5/R4 (episodic/DRO). Drop any term whose removal does not worsen the held-out aggregate by ≥ 2 pp.

---

## 7. Lightweight simulation and re-analysis results

### 7.1 Re-analysis of existing V6 outputs (real data; no new model runs)

| ID | Result | File |
|---|---|---|
| R01-1 | y* variance between domains: η² = 0.02–0.09 (U), 0.13–0.16 (K). Between scene groups (nested): 0.31–0.45. Within-group sd 0.047–0.093 | `data/r01_ystar_variance_decomposition_dev.csv` |
| R01-2 | Domain means of y*_K correlate 0.70–0.92 across four foundations. Within-domain y*_K correlation: ViT-B/L 0.76, ViT-L/FoundationGeo 0.54, ~0 with Depth Pro 2. Xtion: −0.08…−0.18 for all | `data/r01_cross_foundation_ystar_known.csv` |
| R01-3 | e_cam vs δ_f slope: −0.53 / −0.45 / −0.60 (ViT-B / ViT-L / FoundationGeo); corr −0.79 / −0.73 / −0.90; camera share of var(y*_U) 0.30 / 0.23 / 0.28. Xtion solver focal bias −0.14 (ViT-B) | `data/r01_focal_elasticity.csv` |
| R01-4 / R05 | Three-level decomposition of the head's MSE gain (table below) | `data/r05_gain_decomposition.csv` |
| R04 | Argoverse camera slots: y* η² 0.47–0.57 (MoGe), 0.03–0.06 (FoundationGeo); the head's predictions have slot η² 0.62–0.72 (MoGe), 0.21–0.25 (FoundationGeo) | `data/r04_av2_camera_slot.csv` |
| R01-5 | Zoom equivariance (table below) | `data/r01_crop_equivariance_vitb.csv`, `figures/r01_existing_evidence.png` |
| R01-6 | Held-out units: the head beats the constant 14/30, the baseline 11/30; the constant beats the baseline 13/30. All 30 within-unit correlations with the oracle are positive (0.02–0.77) | `data/r01_lodo_head_vs_constant.csv` |
| R02 | Solver focal error correlations: ViT-B/L 0.74, ViT-B/FoundationGeo 0.18, ViT-L/FoundationGeo 0.04. Consensus ViT-L+FoundationGeo RMS 0.053 (vs 0.062 / 0.098). Approximate averaged-y*_U RMS 0.071 | `data/r02_summary.json` |
| R06 | SUN Xtion fx = 570.3 px ≈ TUM fr3 Xtion IR fx 567.6 (log ratio 0.005), vs TUM RGB fx 535.4 (log ratio 0.063). Xtion solver δ_f minus dev-wide bias: −0.080 / −0.044 / −0.082 (predicted −0.063 if SUN K is the IR focal) | `data/r06_xtion_intrinsics.json` |

**R05: gain decomposition (dev, mean-squared log-scale error; identity → V6 head).** "Image-level change" is the head's change in image-level MSE. The three share columns sum to 1. FoundationGeo has negative offset shares because the head *increased* offset error there.

| Foundation / regime | Identity MSE | Head MSE | Share: domain offset | Share: camera-unit offset | Share: image level | Image-level change |
|---|---|---|---|---|---|---|
| ViT-B / U | 0.0135 | 0.0052 | 0.25 | 0.39 | 0.36 | −37 % |
| ViT-B / K | 0.0084 | 0.0046 | 0.25 | 0.47 | 0.28 | −20 % |
| ViT-L / U | 0.0095 | 0.0033 | 0.43 | 0.33 | 0.24 | −32 % |
| ViT-L / K | 0.0057 | 0.0030 | 0.27 | 0.42 | 0.31 | −24 % |
| FoundationGeo / U | 0.0055 | 0.0042 | −0.08 | −0.04 | 1.11 | −29 % |
| FoundationGeo / K | 0.0041 | 0.0038 | −0.33 | −0.40 | 1.73 | −14 % |

**R01-5: zoom equivariance (ViT-B, dev, 581 orig/crop pairs; crop fraction 0.55–0.80, random offsets).**

| Head | Regime | Required change: mean (sd) | Head change: mean | Correlation | Violation RMSE | RMSE if the head ignored the zoom |
|---|---|---|---|---|---|---|
| no-aug (final) | U | +0.066 (0.134) | −0.138 | 0.22 | **0.246** | 0.150 |
| crop-aug | U | +0.066 (0.134) | +0.049 | 0.76 | 0.090 | 0.150 |
| no-aug (final) | K | +0.013 (0.087) | −0.047 | −0.00 | **0.119** | 0.088 |
| crop-aug | K | +0.013 (0.087) | +0.013 | 0.66 | 0.065 | 0.088 |

### 7.2 Synthetic demonstrations (mathematical mechanisms only)

| ID | Demonstration | Key output | File |
|---|---|---|---|
| S1-A | Similarity invariance of the image | max \|Δpx\| = 1.1e-13 | `data/s1a_similarity.csv` |
| S1-B | Dolly zoom detectable only through depth spread | 0 px at ρ_depth = 0; grows ∝ \|k − 1\|ρ_depth | `data/s1b_dolly_zoom.csv` |
| S1-C | CRLB of log f from an affine-invariant point map | 0.0093 at ρ_depth = 0.05 (σ = 2 px, iid); corr(log f, t) = 0.9999 at ρ_depth = 0.02 | `data/s1c_crlb_logf.csv` |
| S1-D | Depth elasticity to a forced focal | image elasticity 0.45–1.0 (falls with depth spread); measured real 0.45–0.60 falls inside | `data/s1d_elasticity.csv` |
| S2-A | Break-even prior width for physical cues | see §6-F | `data/s2a_break_even_tau.csv` |
| S2-B | Robust aggregation | Student-t + prior best: 0.037 vs mean 0.103 at 20 % outliers | `data/s2b_robust_aggregation.csv` |
| S2-C | Joint focal/scale | see §3.6 | `data/s2c_joint_focal_scale.csv` |
| S2-D | Correlated regional evidence | 24 cells at ρ = 0.5 → n_eff 1.92 | `data/s2d_regional_neff.csv` |
| S3-A | Cross-domain behaviour of residual heads under offsets, camera effects, slope shifts and FOV extrapolation | V6-calibrated, D = 5: flexible ERM in-domain −33 % / new-domain −3 %; fixed effects −22 % / −17.5 %; with FOV extrapolation, flexible ERM +4 % vs fixed effects −12.7 % | `data/s3a_domain_shift.csv` |
| S3-B | Orthogonality principle | head's new-domain RMSE change: −34 % (weak foundation) → +9 % (strong); fraction of domains improved 100 % → 22 % | `data/s3b_orthogonality.csv` |
| S4-A | Value of a predictive distribution | −0.56 % to −2.0 % AbsRel from per-image tilts | `data/s4a_distribution_value.csv` |
| S4-B | Gating | monotone risk–coverage when calibrated; σ-gating useless under an unseen offset; only a shift detector helps | `data/s4b_gating.csv` |

Figures: `figures/s1_identifiability.png`, `figures/s2_evidence_fusion.png`, `figures/s3_domain_shift.png`, `figures/s4_decision_theory.png`, `figures/r01_existing_evidence.png`.

**Caveats.**
- S3 parameter values were chosen by me. I calibrated one scenario to the measured between-domain variance share, but its effect sizes are illustrations, not predictions.
- The S3 hierarchical estimator is unstable at D = 3: only three points are available for the intercept regression.
- R02 consensus and ensemble numbers are approximations (linear elasticity; the average of y* in place of the y* of the averaged depth).

---

## 8. Ranked research recommendations

Scores are from 1 (poor) to 5 (strong), my judgement. For "Training data" and "Compute", 5 means *little needed*.

| Criterion | 1: E — offset-absorbing hierarchical head + transfer-calibrated amplitude | 2: D + A — camera-explicit, zoom-equivariant head | 3: G + B — multi-foundation focal consensus + log-depth fusion | 4: F — physical priors (camera height → objects) |
|---|---|---|---|---|
| Potential frontier accuracy gain | 3: realises the positive held-out correlations (≤ ~9 % log-RMSE image-level ceiling, §4.1) and stops offset regressions | 3: fixes the FOV-extrapolation failure; no gain on offsets | 4: −9.5 % measured in-domain with no learning; focal fusion adds an estimated camera-part gain | 5 if the cues are strong (literature suggests large gains) |
| Expected cross-domain generalisation | 4 | 4 | 5 (few parameters) | 4–5 (external knowledge) but cue availability varies |
| Mathematical justification | 5 (§2.7, §4.1; R05) | 5 (exact equivariance; R01-5) | 4 (variance reduction; R02) | 4 (§3, S2) |
| Scientific novelty | 2 (established in a new setting) | 2–3 | 3 (potentially novel combination) | 2 (MAGE / UniMetric / GVDepth) |
| Compatibility with V6 | 5 (same head and features; training-only change) | 4 (feature changes + crop passes) | 4 (second foundation; the head stays) | 3 (new modules) |
| Required training data | 5 (existing cache) | 4 (unlabeled crops / images) | 5 (K-labelled views only, for a few scalars) | 3 (prior calibration; detector) |
| Compute | 5 (CPU minutes) | 3 (extra passes) | 3 (2× inference) | 2 (detector/VLM) |
| Falsifiability (cheap test exists) | 5 (ITR-01/02) | 4 (ITR-03/04) | 5 (ITR-05) | 4 (ITR-06 first) |

**Ranking: 1 → E, 2 → D + A, 3 → G + B.** F is fourth: highest ceiling, but its value depends on solving the focal problem first (§3.6), it needs new models, and it is largely established in recent work.

**Preserve the existing V6 head.** Every top-3 proposal keeps `GlobalHead` and D = D0 e^ŷ. They change the training objective, the input channels, the deployment intercept and amplitude, and the base depth fed to the head. No alternative is supported strongly enough to replace it.

**Do not start V7.**

---

## 9. Proposed experimental tests (summary; implementation detail in `PROPOSED_EXPERIMENTS.md`)

| ID | Question | Cost | Decision it informs |
|---|---|---|---|
| ITR-01 | Is held-out failure dominated by offset/amplitude, with image-level relations transferring? (per-view LODO/LOFO predictions + decomposition) | CPU minutes | Go/no-go for E |
| ITR-02 | Does the offset-absorbing head (unit = dataset vs camera unit) + leave-one-unit-out α beat ERM on held-out units? | CPU minutes | Rank 1 |
| ITR-03 | Camera-as-identifier: remove log f / aspect / absolute-depth channels and add physics recomposition at a fused focal; does Kinect v2 stop regressing? | CPU minutes | Rank 2 (A part) |
| ITR-04 | Equivariance of all heads on centred crops; then consistency training (oracle Δy* first, then label-free Δ_T) | MPS passes for crops (primary session) | Rank 2 (D part) |
| ITR-05 | Focal consensus + recomposition + log-depth fusion per held-out unit | CPU (cache grid) | Rank 3 |
| ITR-06 | Camera-height cue: partial correlation with y* given ŷ | CPU (cached samples; diagnostic) | F go/no-go |
| ITR-07 | GT-support bias: y* shift when dense GT is subsampled to a lidar-like support | CPU | Cause #4; target definition |
| ITR-08 | Xtion shared-offset audit (decoding, intrinsics, registration; compare TUM fr3) | CPU / data checks | Cause #3 |
| ITR-09 | The transfer-calibrated amplitude α alone, applied to the existing heads | CPU seconds | Cheapest possible improvement |
| ITR-10 | Object-size prior pilot (only if authorised) | downloads | F |

---

## 10. Recommended final V6 architecture (conditional on experimental evidence)

```mermaid
flowchart TB
  I[RGB image, optional K] --> A[FoundationGeo-1.1 frozen]
  I --> B[MoGe-2 ViT-L frozen]
  A --> C{K known?}
  B --> C
  C -- yes --> FK[f = f_K]
  C -- no --> FC[bias-corrected inverse-variance focal consensus — ITR-05]
  FK --> R[recompose D_A, D_B at f]
  FC --> R
  R --> FU[log-depth fusion; robust to one-model failure]
  FU --> X["features: shape statistics, focal-normalised depth, pooled tokens;\nNO raw log f, aspect or absolute-depth identifiers — ITR-03"]
  X --> H["V6 GlobalHead h, trained with nuisance offsets (training only) — ITR-02\n+ crop-consistency L_eq — ITR-04"]
  H --> AL["amplitude α from leave-one-unit-out — ITR-09"]
  AL --> O["D = D_fused · exp(α · h)"]
  FU -.fallback.-> O2[D_fused: raw ensemble]
  A -.fallback.-> O3[FoundationGeo unmodified]
```

**Conditions for including each block:**
- **Consensus/fusion:** ITR-05 passes.
- **Channel removal:** ITR-03 shows that Kinect v2 / FOV extrapolation improves without more than a 3 pp in-domain loss.
- **Nuisance-offset training:** ITR-01 shows an offset-dominated failure *and* ITR-02 beats ERM on held-out units.
- **L_eq:** ITR-04 passes.
- **α:** always estimated by leave-one-unit-out. If α* ≈ 0, ship the fused depth without a head.

**If none pass,** the recommended deployable system is the unlearned ViT-L + FoundationGeo log-mean ensemble, which needs no target-domain learning. If a single model is required, use unmodified FoundationGeo.

**Gating of the final GPU campaign:** use session 2's pre-registered LOFO gate unchanged. The campaign should scale *data diversity for E/D/G*, especially unlabeled multi-camera images for L_eq and K-labelled views for focal-error calibration, rather than head size.

---

## 11. Limitations and unresolved questions

1. **Scope of the re-analysis.** Only saved per-view outputs were used. It covers 581 dev views from 2 datasets and 5 domains; Xtion and RealSense have 3–5 dev groups. Correlations and η² are point estimates without confidence intervals; cluster-bootstrap intervals are left to ITR-01. MSE in log units is a proxy for AbsRel.
2. **"Camera unit" for SUN equals the domain.** The domain/unit split is therefore meaningful mainly for Argoverse. I cannot tell from these data whether the Argoverse slot effects are genuine viewpoint-dependent foundation biases, which would be transferable to other rigs, or spurious.
3. **Simulations are illustrative.** S3's generative model encodes my hypotheses (offsets, slope heterogeneity, style features). Its numbers show what *can* happen under those assumptions, not what will happen with neural heads on real data.
4. **R02 numbers are model-based estimates.** The focal-consensus and ensemble numbers use a linear elasticity model and the average-of-y* approximation, and are not measurements.
5. **Pre-existing crop offsets.** The cached crops are off-centre, so the equivariance analysis mixes zoom and principal-point misspecification. ITR-04 should use centred crops.
6. **Literature audit.** It was limited to targeted web and arXiv searches; I read abstracts, not full papers. Classifications are provisional.
7. **Unresolved.**
   - Is Xtion's shared offset a label/decoding issue, an intrinsics/metadata issue (R06 suggests the SUN K may be the IR-camera focal), or a property of its 3 scene groups? If it is metadata, the V603 camera targets and every known-K Xtion number inherit it.
   - How large is the GT-support effect (ITR-07)?
   - Do the positive held-out correlations survive cluster resampling?
   - How much of FoundationGeo's in-domain image-level gain is structural (transferable) vs Δ_Q?
   - Can the Argoverse stereo cameras supply a same-scene, different-camera contrast (availability to be verified)?
   - What prior widths do real detectors and VLM size priors achieve on these domains (F)?

---

## Appendix A. Artifact index (all under `independent_theory_review/`)

- `src/r01_existing_evidence.py` — y* variance decomposition, cross-foundation offsets, focal elasticity, offset-vs-within decomposition, crop equivariance, LODO head vs constant.
- `src/r02_ensemble_focal.py` — focal-error correlations, consensus, approximate ensemble.
- `src/r03_figures.py` — `figures/r01_existing_evidence.png`.
- `src/r04_camera_slot_check.py` — Argoverse camera-slot decomposition.
- `src/r05_gain_decomposition.py` — three-level gain decomposition.
- `src/r06_xtion_intrinsics.py` — SUN Xtion focal vs TUM fr3 published RGB/IR intrinsics (external reference read from the TUM page on 2026-12-17).
- `src/s1_identifiability.py`, `src/s2_evidence_fusion.py`, `src/s3_domain_shift.py`, `src/s4_decision_theory.py` — synthetic demonstrations.
- `data/*.csv|json` — every number in this review, plus stdout logs (`r01_stdout.txt`, `s3_stdout.txt`).
- `figures/*.png` — figures, each with its data in `data/`.

## Appendix B. Reproduction

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
cd DepthModelMax_Research/campaigns/v6_development_20261216/independent_theory_review
python src/r01_existing_evidence.py && python src/r02_ensemble_focal.py && python src/r03_figures.py \
  && python src/r04_camera_slot_check.py && python src/r05_gain_decomposition.py && python src/r06_xtion_intrinsics.py \
  && python src/s1_identifiability.py && python src/s2_evidence_fusion.py && python src/s3_domain_shift.py && python src/s4_decision_theory.py
```

All scripts are seeded, read only session-1 records (`experiments/V603*`, `V604*`, `V607*`, `V613*`; `manifests/cache_*.jsonl`) and write only into this directory. NumPy on macOS Accelerate printed spurious matmul overflow warnings in S3 (known NumPy 2.0/Accelerate behaviour); outputs were checked to contain no NaN.
