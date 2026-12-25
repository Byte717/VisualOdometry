# DepthModelMax V6 — Independent Strategic Review

**File:** `DepthModelMax_Research/campaigns/v6_development_20261216/V6_INDEPENDENT_STRATEGIC_REVIEW.md`
**Date:** 2026-12-18
**Role:** independent principal research review. Read-only diagnosis and experimental design.

**Restrictions honoured.**
- No model inference, no MPS, no training, no installs, and no dataset or weight downloads.
- No edits to `AGENTS.md`, `CURRENT_STATE.md`, `NEXT_EXPERIMENTS.md`, ledgers, caches or any other shared state.
- Nothing was committed or pushed.
- The Session 5 process running at review time (`session5/src/fetch_eth3d.py`) was not touched.
- No `confirm` or `final` partition was read. Every per-view file used here was checked to contain only `train` and `dev` buckets.

**New numbers in this review** come from CPU re-analysis of outputs that already exist:
- `metric_evidence_review/pilots/runs/pa_eval_ensemble/per_view.jsonl`: 2,816 train/dev views, with per-view oracle log-scales for MoGe-2 ViT-L, FoundationGeo and their ensemble, under unknown (U) and known (K) intrinsics.
- The session-2 pixel caches (`.scratch/v6_development_20261216/cache/{A.vitl,foundationgeo}/*.npz`): the same 2,048 GT pixels per view.
- `independent_theory_review/data/r01_crop_pairs_*`.

The code is reproduced in Appendix A. No permanent script, table or figure was created.

## Evidence labels used throughout

| Label | Meaning |
|---|---|
| **[M]** | Measured project result, with the file cited |
| **[R]** | New re-analysis in this review of existing outputs (method in Appendix A) |
| **[Math]** | Mathematical consequence (derivation given) |
| **[Lit]** | Literature claim. The source and its verification status are listed in §13 |
| **[Inf]** | Plausible inference from evidence, not directly tested |
| **[Hyp]** | Untested hypothesis |
| **[Judg]** | Reviewer judgement, for example a subjective probability. It is not evidence |

**Protocol conventions.**
- **U** = unknown intrinsics: the foundation's own focal/shift solver.
- **K** = true intrinsics supplied.
- **raw** = no alignment.
- Unless stated otherwise, AbsRel is computed at the 2,048 cached GT pixels per view, at short side 384 (common protocol). The ViT-L+FoundationGeo **ensemble** is the per-pixel geometric mean.
- *y\** is the AbsRel-optimal log correction of a view, an oracle quantity. Positive *y\** means the prediction is too near.
- *Composite* = geometric mean over adequately sampled families (≥ 20 scene groups) of per-family mean AbsRel.
- MacBook and historical Lambda numbers are never compared as a controlled experiment.

---

## 1. Executive verdict

1. **Every learned metric correction tried in V4–V6 behaved the same way, and the pattern is robust.** The trials span:
   - V4-A1;
   - 17 trained V5 entries;
   - V6 sessions 1, 2 and 4: global, regional, attention, distributional and spatial heads; robust/DRO objectives; nuisance-offset heads; identifier removal; nested shrinkage; dense decoders; neck adapters; LoRA; partial unfreezing; camera-aware point-map, crop and focal losses.

   This is at least 9 mechanism classes on 3 foundations.
   - Every V6 mechanism improved **in distribution**.
   - V4-A1 improved only its near domain (KITTI, whose synthetic clone VKITTI2 was in training).
   - The V5 winner did not even improve raw error on its own training domains (NYU + DIODE +12.1 %).
   - **None demonstrated a gain on held-out camera families or domains**: no V6 mechanism beat a training-set constant, and V4/V5 regressed against their own initialisations.
   - Several regressed badly: ARKitScenes +18 % to +118 % (S4), ETH3D +115 % (V4-A1), KITTI +30.5 % (V5 follow-up), and +58.2 % on reserved iBims-1 + ETH3D (V5). [M]

   This settles one question: *corrections or adaptations learned from 1k–30k labelled images of 2–9 domains do not generalise across camera families.* It does **not** show that large-scale representation learning fails. That was never tested.

2. **The setting was the error, not the individual mechanisms.** A foundation trained on roughly 10⁷ images already approximates the conditional scale given the image. A correction learned on a cohort Q narrower than its pretraining distribution P can only learn E_Q[·|x] − E_P[·|x]. With dataset identity decodable at 0.98 from pooled tokens [M], that difference is mostly dataset/camera calibration (§4.4). [Math + M]

   V5 and V6 repeatedly posed a domain-adaptation problem and judged it as a generalisation problem.

3. **The remaining metric error sits mainly between views of the same scene.** My re-analysis of 2,523 views (542 scene groups, 5 adequately sampled families) splits the variance of the ensemble's per-image log-scale error as follows: [R]

   | Component | Unknown intrinsics (U) | Known intrinsics (K) |
   |---|---|---|
   | Between camera families | 8 % | 3 % |
   | Between scenes within a family | 23 % | 23 % |
   | **Between views of the same scene** | **70 %** | **75 %** |

   - The within-scene intraclass correlation (ICC) of the error is low: **0.13–0.26 on ARKitScenes** (same room, three frames of one video spanning a median 33 s) and **0.05–0.07 on Argoverse 2**.
   - The error correlation **between two different foundations on the same view** is high: **0.42–0.79**.
   - Views are therefore nearly independent error samples, and current foundations are not.

   This explains three earlier findings:
   - Small-data heads could only learn the small, non-transferable family component.
   - Foundation ensembles saturate quickly. The floor is about 0.8 × the single-model scale error.
   - The dominant residual is view-level and content-dependent, and both foundations share it.

4. **The strongest remaining opportunity is supervision that targets view-level scale error at scale: cross-view consistency of metric scale from posed image sequences.** I emulated perfect cross-view alignment on existing outputs, replacing each ARKitScenes view's scale with the consensus of the three views of its visit. [R]

   | Setting | Raw AbsRel before | After consensus | Change |
   |---|---|---|---|
   | Ensemble, U | 0.0867 | 0.0680 | −21.7 % |
   | Ensemble, U, view excluded from its own label | 0.0867 | 0.0738 | −14.9 % |
   | Ensemble, K | 0.0728 | 0.0555 | −23.7 % |
   | Argoverse 2, ensemble, U | 0.1169 | 0.1004 | −14.1 % |

   ViT-L and FoundationGeo individually move the same way.
   - The consensus needs **no depth sensor and no metric translation**. Poses known only up to scale (structure from motion) suffice.
   - Metric poses would also remove the remaining scene-level part.
   - **This is a ceiling on label quality, not a model result.**

5. **The decisive unknown is whether a monocular student trained on such labels becomes better on single images from unseen camera families.**
   - Two foundations share the view-level error (within-scene correlation of view deviations 0.42–0.78). [R]
   - Simple view statistics do not explain it (|corr| ≤ 0.10 with predicted median depth on ARKitScenes and Argoverse 2). [R]
   - It may be shared, learnable bias, which corrected labels can fix. Or it may be genuine ambiguity of the view, which labels cannot fix. No existing measurement separates the two.

6. **Select a learning signal now; do not select a final architecture yet.**
   - **Primary strategy:** *cross-view scale distillation*. A student initialised from FoundationGeo is trained on a posed-sequence corpus. Geometry labels come from a frontier committee; scale labels come from multi-view consensus (scale-free poses) or from metric poses (§9.1).
   - **Backup:** the untrained frontier committee plus plain per-image distillation. It is already the best measured deployable system: LOFO composite 0.0959 versus 0.1009 for the best single member. [M]

7. **The single most decisive experiment** is a matched-exposure pilot.
   - Manipulated variable: only the *source of the scale label* (single-view committee, multi-view consensus, shuffled-scene consensus, metric pose, sensor ground truth).
   - Held fixed: frames, steps and student.
   - Evaluation: dataset-disjoint, unseen camera families.

   **Fund anything beyond a bounded pilot only if** consensus labels beat matched single-view distillation by ≥ 5 % (aggregate unseen-family raw AbsRel, 95 % CI excluding 0) and also beat the shuffled-scene control by ≥ 3 % (§10, E2).

8. **Stop:**
   - training corrections or adapters on the current cohort;
   - further GeoCalib and hand-sourced object-size pilots;
   - treating focal estimation as a primary lever (perfect intrinsics are worth −15.2 % to the ensemble [M], and a realistic focal cue only a fraction of that);
   - selecting on confirmation data;
   - using sparse Argoverse 2 LiDAR as a primary family for evaluating scale.

9. **Preserve:**
   - the evaluation discipline (LOFO, scene-cluster bootstrap, pre-registration, locked partitions, ledgers);
   - the untrained committee as the deployable baseline;
   - the Session 5 multi-view geometry code;
   - the resumable trainer;
   - every negative result.

10. **No promise of frontier performance is made.** On this cohort the untrained committee is about 5 % better than the strongest single member. It is not uniformly better (on ARKitScenes it is worse than ViT-L alone). Exceeding the frontier requires the decisive experiment to succeed and then scale.

**Bottom line.**
- V5 and V6 kept asking a small labelled dataset to teach a large pretrained model something general about absolute scale. That dataset contained almost nothing general, and every learner found the dataset offsets instead.
- The general error that remains is a view-to-view inconsistency of scale. Current foundations share it, and multi-view data exposes it without any depth sensor.
- The next step is to test, cheaply and with strict matched controls, whether a monocular student can learn to remove it. Do not build another architecture first.

---

## 2. Evidence reconstruction

### 2.1 What was built and what happened (cross-generation table)

| Generation / session | Mechanism (trainable parameters) | Supervision data | In-distribution result | Held-out family / domain result | Source |
|---|---|---|---|---|---|
| V4-A1 | Frozen MoGe-2 ViT-B + bounded global log-scale head (106k) | V4 mix (incl. VKITTI2) | KITTI −32.7 % vs ViT-B | ETH3D **+115.1 %**; DDAD +5.7 % | `paper/analysis/FINDINGS.md` [M, Lambda] |
| V5 original | Decomposed GPSD, centred local corrections, anchor, LoRA (ViT-L) | NYU 686, DIODE 22,157, Hypersim 2,000, VKITTI2 2,590, TartanAir 3,224 | Winner on historical NYU + DIODE: raw +12.1 % (worse), median-aligned −5.3 % | Reserved iBims-1 + ETH3D **+58.2 %**; **17/17** trained entries worse than their initialisation | `reports/v5_recovery/FINDINGS.md` [M, Lambda] |
| V5 follow-up | Decoder adaptation (12.9 M weights; 80.4 GPU-h) | NYU + DIODE | Confirmation −4.39 % (2 groups per domain) | KITTI **+30.5 %**; scale underestimation deepened, 0.908 → 0.864 | `paper/analysis/FINDINGS.md` [M, Lambda] |
| V6 S1 | Frozen foundation + MLP scale head (235k–302k) on geometry statistics + pooled tokens | 1,129 fit views (AV2 + SUN RGB-D) | −22.8 / −18.6 / −10.1 % (ViT-B/L/FG, metric-averaged seeds; the reported −23.9 / −19.5 / −11.1 % is a 3-seed prediction ensemble) | LODO: 4/6, 1/6, 2/6 units improve | `V6_DEVELOPMENT_REPORT.md` §G; `V6_GENERALIZATION_REPORT.md` §B [M] |
| V6 S2 | ERM head; R1–R5 robust/DRO; nuisance offsets; identifier removal; nested α; crop consistency; focal consensus | + ARKitScenes (iPad, FARO), TUM | Camera-numbers-only head −15.4 % (of −19.4 %) | Zero-shot ARKit **+55 / +64 / +41 %**; LOFO ERM **+11.2 / +17.2 / +19.1 %**; best (nested α) −4.2 / +1.0 / +4.9 % = train constant −3.8 / −5.3 / +5.7 % | `V6_GENERALIZATION_REPORT.md` [M] |
| V6 S3 | GeoCalib focal, external object sizes, Depth Pro 2 cue | — | — | GeoCalib consensus −6.3 % = matched constant control −6.0 %; object-size coverage 3.7 % (5/134 views); DP2 cue non-deployable | `V6_PHYSICAL_EVIDENCE_REPORT.md` [M] |
| V6 S4 | Dense metric decoder, neck adapters, LoRA (last 4 blocks), unfreezing (last 2), camera-aware losses, family-centred supervision | 841–1,548 fit views; 150–600 steps × 8 images | −13.2 % U (mostly offsets) | LOFO-5: T3 **+8.3 %** [+4.3, +12.5]; T3o −3.9 % = constant −3.8 %; every variant worse on ARKit (+18…+118 %) | `V6_REPRESENTATION_LEARNING_REPORT.md` [M] |
| V6 S5 | Calibrated metric cross-view supervision (AV2 poses, ETH3D) | — | **In progress.** Phase 1 geometry validated (true AV2 poses beat perturbed poses on 96–98 % of 988 pairs, `session5/tables/av2_geometry_validation.json`). No Phase-2 diagnostic or training result exists | — | `session5/` [M, partial] |

**Untrained systems on the same five adequately sampled LOFO families (U, raw composite AbsRel)** [M, S2/S4]:

| System | Composite AbsRel |
|---|---|
| MoGe-2 ViT-B | 0.1292 |
| MoGe-2 ViT-L | 0.1009 |
| FoundationGeo-1.1 | 0.1088 |
| **ViT-L + FoundationGeo geometric-mean ensemble** | **0.0959** (−4.9 % vs ViT-L; −25.7 % vs ViT-B) |
| Ensemble, scalar oracle (not deployable) | 0.0389 |
| Ensemble with true intrinsics (K) | 0.0814 (−15.2 %) |

### 2.2 Anatomy of the error before this review

| Quantity | Value | Source |
|---|---|---|
| Dev cohort (581 views), raw U: FoundationGeo / ViT-L / ViT-B | 0.1004 / 0.1027 / 0.1337 | [M] S1 table B2 |
| Best global scalar (oracle) | 0.0453 / 0.0471 / 0.0550 (55–59 % of raw error removed) | [M] |
| Scale + z-shift (oracle) | 0.0401 / 0.0408 / 0.0454 | [M] |
| 4×4 spatial log-field on held-out blocks vs matched global control | 0.0374 vs 0.0455 (FG); 0.0390 vs 0.0473 (ViT-L) | [M] |
| ARKitScenes: share of raw error removed by the scalar oracle | 71 % (ViT-L), 74 % (ViT-B), 80 % (FG) | [M] `metric_evidence_review` §2.1 |
| Camera share of var(*y\**_U) (covariance share of *e_cam*) | 0.23–0.30 (dev); ARKit 14–31 % | [M] theory review R01-3; metric review §2.2 |
| Per-family mean *y\** (ViT-B, U) | ARKit +0.006, AV2 +0.004, SUN kv1 +0.049, kv2 +0.099, RealSense +0.122, Xtion +0.052, TUM fr1 +0.130, fr2 +0.045, fr3 +0.487 | [M] S2 §E1 |
| Dataset identity decodable from pooled tokens | balanced accuracy 0.98 | [M] S2 §E1 |
| Linear probe of *y\**, random-group CV vs leave-family-out R² | ≤ 0.26 vs −2.2 … −5.6 (pooled tokens) | [M] S2 §E1 |

### 2.3 New re-analysis R1: where the scale-error variance lives [R]

Nested decomposition of *y\** over the five adequately sampled families (ARKit 669 views / 223 visits, AV2 1,275 / 66 logs, SUN kv1 137 / 137, kv2 278 / 94, RealSense 164 / 22). Shares of total variance:

| Model, regime | sd(*y\**) | Between families | Between scenes within family | **Within scene (view level)** |
|---|---|---|---|---|
| ViT-L, U | 0.132 | 0.03 | 0.19 | **0.78** |
| FoundationGeo, U | 0.133 | 0.12 | 0.27 | **0.62** |
| Ensemble, U | 0.120 | 0.08 | 0.23 | **0.70** |
| ViT-L, K | 0.120 | 0.01 | 0.19 | **0.80** |
| FoundationGeo, K | 0.122 | 0.04 | 0.28 | **0.68** |
| Ensemble, K | 0.112 | 0.03 | 0.23 | **0.75** |

Caveats:
- SUN "scene groups" are proxies (capture session by date and hour; kv1 groups are single images). This biases the within-scene share *down* for SUN.
- AV2 view-level variance includes some GT pixel-support effect (see R2).
- The theory review's dev-only estimates (between-domain η² 0.02–0.09 U; within-group sd 0.047–0.093) are consistent.

**Reading.**
- The family-level component that every V6 learner absorbed is 1–12 % of the variance.
- The view-level component is 62–80 %.
- Camera intrinsics reduce total sd only from 0.120 to 0.112 (ensemble). [R]

### 2.4 New re-analysis R2: views are independent error samples; foundations are not [R]

One-way ANOVA ICC(1) of *y\** within scene groups, and correlations between ViT-L and FoundationGeo errors on the same views:

| Family (scene unit) | ICC within scene: ViT-L / FG / Ens U / Ens K | sd scene-level / view-level (Ens U) | corr(*y\**_ViT-L, *y\**_FG), U / K | corr of within-scene *deviations*, ViT-L vs FG (U), 95 % scene-cluster CI |
|---|---|---|---|---|
| ARKitScenes (visit; 3 frames, median span 33 s, one video) | 0.13 / 0.26 / 0.21 / 0.21 | 0.048 / 0.093 | 0.58 / 0.63 | 0.58 [0.48, 0.66] |
| Argoverse 2 (log; ~19 views, 6–8 cameras) | 0.05 / 0.07 / 0.06 / 0.06 | 0.032 / 0.129 | 0.74 / 0.79 | 0.73 [0.23, 0.89] |
| SUN Kinect v2 (proxy session) | 0.18 / 0.09 / 0.15 / 0.27 | 0.023 / 0.056 | 0.50 / 0.48 | 0.48 [0.24, 0.67] |
| SUN RealSense (proxy session) | 0.14 / 0.30 / 0.24 / 0.30 | 0.043 / 0.076 | 0.60 / 0.62 | 0.57 [0.47, 0.67] |

Pooled over the five families, the ViT-L–FG correlation is 0.68 (U) and 0.72 (K), and it is the same within families and within scenes. [R]

**Consequences** [Math]:
- An average of *K* models with pairwise error correlation ρ has error variance σ²(ρ + (1 − ρ)/*K*). With ρ ≈ 0.68 the floor is √0.68 ≈ **0.82 σ**. The two-model ensemble already reaches 0.905 σ (measured 0.120 vs 0.132/0.133).
- An average over *n* views of a scene with ICC *r* has error variance σ²(*r* + (1 − *r*)/*n*). On ARKitScenes (*r* = 0.21) this gives 0.69 σ at *n* = 3, 0.54 σ at *n* = 10 and 0.46 σ as *n* → ∞.
- **Views of a scene are a roughly 2–4× "more independent" ensemble than current foundations.** The independent share of the error is 1 − *r* ≈ 0.79–0.95 for views, against 1 − ρ ≈ 0.21–0.52 for foundations. ARKit: 0.79 vs 0.42; AV2: 0.94 vs 0.26.

**Label-noise checks.**
- ARKitScenes FARO-mesh GT agrees with the independent Apple LiDAR to median ratio 1.016 (p10–p90 1.010–1.024) [M, S2]. Frame-level GT scale noise is therefore ≲ 0.01 log, about 10× smaller than the view-level model error (0.084–0.093).
- On AV2, *y\** shifts with the GT pixel support (sd 0.07–0.13 under re-weighting; ITR-07 [M]). Part of AV2's view-level variance is evaluation-support noise, so ARKitScenes is the trustworthy family for this argument.

### 2.5 New re-analysis R3: ceiling of cross-view scale consensus as a label [R]

Exact AbsRel at the cached pixels when each view's global scale is replaced by the consensus (mean *y\**) of the views of its scene. This emulates *perfect* cross-view alignment with poses known only up to scale: the family and scene means of the model's own error are preserved, and nothing metric is added. "LOO" excludes the view itself from its consensus.

| Family | Regime | Model | Raw | Consensus | LOO consensus | Per-view oracle (not deployable) |
|---|---|---|---|---|---|---|
| ARKitScenes (669 / 223) | U | ViT-L | 0.0725 | 0.0532 (−26.7 %) | 0.0596 (−17.8 %) | 0.0211 |
| | U | FoundationGeo | 0.1309 | 0.1087 (−16.9 %) | 0.1147 (−12.3 %) | 0.0265 |
| | U | **Ensemble** | **0.0867** | **0.0680 (−21.7 %)** | **0.0738 (−14.9 %)** | 0.0216 |
| | K | ViT-L | 0.0594 | 0.0442 (−25.6 %) | 0.0495 (−16.5 %) | 0.0209 |
| | K | FoundationGeo | 0.1023 | 0.0783 (−23.4 %) | 0.0856 (−16.3 %) | 0.0278 |
| | K | **Ensemble** | **0.0728** | **0.0555 (−23.7 %)** | **0.0612 (−15.9 %)** | 0.0219 |
| Argoverse 2 (1,275 / 66) | U | ViT-L | 0.1482 | 0.1236 (−16.6 %) | 0.1240 (−16.3 %) | 0.1038 |
| | U | FoundationGeo | 0.1220 | 0.1081 (−11.4 %) | 0.1085 (−11.0 %) | 0.0952 |
| | U | Ensemble | 0.1169 | 0.1004 (−14.1 %) | 0.1008 (−13.7 %) | 0.0926 |
| | K | Ensemble | 0.1130 | 0.1000 (−11.5 %) | 0.1005 (−11.1 %) | 0.0929 |

**What this is and is not.**
- It is an *upper bound on label quality* for a GT-free, scale-free cross-view label at only 3 frames per ARKit visit.
- More frames per scene would raise the bound. Realistic alignment noise, occlusion, dynamics and the difference between alignment scale and AbsRel-optimal scale will lower it. Session 5's Phase 2 and E0 (§10) measure the realistic value.
- **It is not a model improvement**, because deployment is monocular.
- The first-order linear model AbsRel ≈ *a* + *b*|*y\**| gives the same ARKit result (*b* = 0.93–1.11, R² ≈ 0.87; `metric_evidence_review/data/a01_absrel_vs_abslogerr.csv` [M]).

### 2.6 New re-analysis R4: the view-level error is shared, content-dependent and not trivially predictable [R]

| Check | ARKitScenes | Argoverse 2 | SUN (proxy groups) |
|---|---|---|---|
| corr(within-scene deviation of *y\**_Ens, within-scene deviation of predicted log median depth), U [95 % CI] | +0.10 [+0.01, +0.18] | −0.03 [−0.12, +0.13] | −0.42 [−0.50, −0.34] |
| Same, K | +0.05 | +0.01 | −0.30 |
| corr with within-scene deviation of predicted log-depth sd | +0.08 | −0.02 | −0.08 |

**Reading.**
- On the two families with true scene identity, the view-level error is **not** a function of how near or deep the view is predicted to be. A simple shrinkage head would not fix it. This agrees with V6's failure to predict it from frozen features.
- SUN's negative correlation arises across different rooms within a proxy session. It shows over-dispersion between rooms, not within a room.
- Together with R2 (ViT-L and FG share view deviations at ρ ≈ 0.6), the view-level error is a **property of the view's content that current foundations misjudge in the same way**.
- This matches the independent finding that failures are mostly scale, shared across 12 models, and content-dependent. For example, every model places one empty table 1.3–5.1× too far, and TUM poster scenes are underestimated 1.8–2.3× [Lit: DIMED, arXiv 2611.20518]. The project's own TUM fr3 offset (+0.45 log ≈ 1.57×) is the same phenomenon [M].

### 2.7 New re-analysis R5: outdoor error is largely not global scale [R]

Argoverse 2, ensemble U, residual log(*g*/*p*) after the per-view median, binned by GT depth (median over views):

| GT depth bin (m) | 0–5 | 5–10 | 10–20 | 20–40 | 40–80 | 80–200 |
|---|---|---|---|---|---|---|
| Median residual (log) | +0.001 | −0.007 | −0.004 | +0.006 | **+0.037** | **+0.091** |

- Far range is compressed: depths beyond 40 m are predicted 4–10 % too near.
- On AV2 the per-view scalar oracle removes only **21 %** of the raw error (0.1169 → 0.0926), against 75 % on ARKitScenes.
- Outdoor metric accuracy therefore needs depth-dependent / spatial correction, not only a global scale. This is consistent with FoundationGeo's per-pixel scale field and MetricAnything's distance-balanced log loss [Lit].
- Sparse-LiDAR pixel support remains a confound.

### 2.8 New re-analysis R6: crop self-ensembling (test-time) is not a reliable gain [R]

ITR-04 pairs (ViT-B, U; centred crops 0.55–0.80 with random offsets). Averaging the original's log-scale with the crop's, after removing the label-free mean crop bias:

| Split | Pairs | RMS log-scale error change |
|---|---|---|
| Dev | 581 | **+10.5 %** (worse) |
| Train | 2,690 | −9.5 % |

Crop-to-original error correlation is 0.56–0.59, and crops are noisier (sd 0.166 vs 0.112 on dev). Naive multi-crop test-time augmentation is not a candidate.

### 2.9 Historical frontier comparisons (Lambda, exposed benchmarks, diagnostic only)

Raw AbsRel, common protocol (`benchmarks/consolidated/accuracy.csv` [M, Lambda]). The best value in each row is in bold.

| Dataset, regime | MoGe-2 L | MoGe-3 L | MoGe-3 G | UniDepthV2 L | DA3 Metric L | Metric3D v2 L |
|---|---|---|---|---|---|---|
| KITTI, U | 0.113 | 0.119 | 0.116 | **0.098** | n/a (needs K) | n/a |
| KITTI, K | 0.095 | 0.108 | 0.073 | 0.063 | 0.098 | **0.052** |
| ETH3D, K | 0.097 | **0.095** | 0.110 | 0.157 | 0.138 | 0.117 |
| iBims-1, K | 0.095 | 0.089 | 0.081 | 0.075 | **0.073** | 0.127 |
| DIODE outdoor, K | 0.439 | 0.431 | 0.435 | 1.087 | 0.586 | **0.220** |
| HAMMER, K | 0.259 | 0.244 | 0.322 | 0.378 | **0.199** | 0.327 |

**No frontier model dominates.** On HAMMER (K), even the smaller MoGe-2 ViT-B (0.187) beats every model in the table. The per-dataset winner changes, and the best-to-worst ratio exceeds 2× on several datasets. Every model has a domain where it fails. This supports a committee and is a warning against equating "frontier" with any single model. These datasets are on the exposed list (`AGENTS.md` §10) and are diagnostic only.

### 2.10 Discrepancies between summaries and evidence

| Item | Summary / earlier statement | Evidence | Resolution |
|---|---|---|---|
| S1 headline gains | −23.9 / −19.5 / −11.1 % "3-seed mean" | Seed *prediction ensemble*. Metric-averaged seeds give −22.8 / −18.6 / −10.1 % | Already corrected in S2 §B. The prompt quotes the ensemble figures |
| Theory review | "all 30 held-out correlations positive" | Negative on ARKit under K for all three foundations (−0.15…−0.32 slope) | S2 §E2; holds only for the original 30 LODO units |
| AV2 camera-slot effect | η² 0.47–0.57 between slots (theory review R04, dev) | Train bucket: η² 0.09 (ViT-L), 0.01 (FG), 0.04 (ensemble). Dev value driven by `stereo_front_left` (−0.09 vs +0.03…+0.10 for ring cameras, ViT-L) | [R] The slot effect is one optically different camera, and MoGe-specific |
| AV2 as an "adequate" family | Treated as equal to the others in every gate | *y\** support-sensitivity sd 0.07–0.13 (ITR-07); scalar oracle removes only 21 % of its error | [R + M] Down-weight AV2 for scale conclusions |
| S1 fit-set size | "1,174 train views" | 1,129 fit + 216 early-stopping views | Corrected in S2 |
| Prompt §3: "Every tested variant worsened held-out ARKitScenes" | — | Confirmed: +18 % to +118 %, lower CI > 0 for every arm | Consistent |
| Prompt §3: ensemble 0.0959, ViT-L 0.1009, FG 0.1088, oracle 0.0389 | — | Reproduced exactly in S2, S3 and S4 controls | Consistent |

No discrepancy found changes a verdict of an earlier report.

---

## 3. Experimental limitations and unresolved questions

### 3.1 Which negative results were adequately powered?

| Negative result | Effect vs uncertainty | Verdict |
|---|---|---|
| Zero-shot S1 heads on ARKitScenes (+41 … +64 %, 223 visits) | CIs far from 0; consistent across 3 foundations | **Powered; robust** |
| LOFO ERM heads (+11 … +19 %; 3 seeds × 3 foundations) | Seed SD ≈ 2–5 pp | **Powered** |
| S4 ARKit regressions (+18 … +118 %; lower CI > 0 in every arm; seed SD 3.5 pp) | Large | **Powered** |
| Nested α / T3o ≈ constant (−4 %) | CI vs constant spans 0 | **Powered to reject "≥ 10 % better"; not powered for a true 2–4 % gain** |
| GeoCalib raw focal (+32 … +45 %) | Large | **Powered** |
| Object-size coverage 3.7 % (Wilson upper 8.4 %) | Below a 25 % gate | **Powered for coverage**; says nothing about accuracy where present |
| V5 KITTI +30.5 % [+25.4, +35.7]; reserved +58.2 % [+31.5, +91.2] | Large | **Powered** |
| LODO units with 3–6 groups (RealSense in S1, Xtion, TUM) | CIs ±10–35 pp | **Underpowered.** Treat only as direction |
| Within-SUN sensor holdouts (S4) | CIs ±12 pp | **Underpowered** |
| DP2 complementary cue (2 adequate families) | — | **Underpowered, non-deployable** |
| Label-modality offset (FARO vs LiDAR, derived 0.013) | Derived, not re-measured | **Weak evidence** |

### 3.2 Negative results that may reflect too little data, training or capacity

| Mechanism | What was actually tested | What was not tested |
|---|---|---|
| "Representation learning" (S4) | Decoder (152k) + LoRA (393k) or last-2-block unfreezing. Encoder update ratio about 2 × 10⁻⁵ per step. 1,200–4,800 images seen. Distillation anchor | End-to-end training of the full network on ≥ 10⁵–10⁶ diverse labelled images |
| Camera-aware point-map / crop / focal losses (S4 T4/T5) | 150 steps on GT whose labels carry family offsets; constant distillation weight | The same losses on large, offset-free (consensus or metric-pose) supervision |
| Crop/zoom equivariance (S1, ITR-04b) | Head-level only. Rejected because in-domain dev accuracy fell, although equivariance improved (corr 0.22 → 0.76) | Equivariance inside a representation trained on diverse data |
| Spatial scale fields (V609) | ±1–3 % from a small offset head | Dense pixel-wise fields trained at scale (FoundationGeo reports gains [Lit]) |
| Distributional heads (V605) | In-domain decisions only | Out-of-domain shift detection |

### 3.3 Design issues that may have caused false rejections

1. **Data-scale mismatch** (the most important).
   - Every learned test used a training distribution 10³–10⁴ times smaller and narrower than the foundation's pretraining.
   - Under that design a mechanism needing diverse data cannot succeed, so its failure is uninformative about the mechanism. [Math, §4.4]
2. **Supervision carried family offsets.**
   - Every learner saw GT whose family means differ by up to 0.12 log (0.49 for TUM fr3) relative to the foundation.
   - That made "learn the offset" the dominant gradient direction.
   - Family-centring (T3o) removed this and immediately moved LOFO-5 from +8.3 % to −3.9 %. That shows the confound was real. [M]
3. **Selection criteria optimised in-distribution accuracy.** The crop-augmented S1 head (better equivariance) was rejected because it lost in-domain dev accuracy. [M, theory review R01-5]
4. **AV2 is a noisy family for scale.**
   - *y\** depends on the sparse-LiDAR pixel support (sd 0.07–0.13).
   - The scalar oracle removes only 21 % of its error. [R + M]
   - Yet AV2 has full weight in every gate.
5. **Only 5 adequately sampled families** (RealSense at 22 groups; SUN groups are proxies). Gate criterion 1 (≥ 70 % of families improve) is therefore effectively "4 of 5", and one fragile family can decide it.
6. **No genuinely unseen evaluation cohort.** Every V6 dataset was examined repeatedly. The project has no fresh, pre-registered held-out camera family left. The ARKit/TUM `confirm` buckets are the only untouched units.

None of these issues rescues any tested mechanism in its tested form. Issues 1–3 mean that **"representation learning", "camera-aware supervision" and "equivariance" have not been tested in a form that could have succeeded.**

### 3.4 Strongest alternative explanations for the failures (ranked)

| Rank | Explanation | Evidence for | Evidence against | Status |
|---|---|---|---|---|
| 1 | **Information content.** Small cohorts contain mostly family-calibration information relative to the foundation (E_Q − E_P) | Camera-numbers-only head gets 80 % of the in-dist gain; dataset decodable 0.98; family share of *y\** variance 1–12 % [R]; every architecture fails identically | — | **Supported (primary)** |
| 2 | **Target choice.** Global per-image scale correction attacks the smallest learnable component; the dominant view-level component is not predictable from frozen features | R1–R4 [R]; probes R² ≤ 0.26 in-family [M] | — | **Supported** |
| 3 | **Shared ambiguity / shared bias.** Content-dependent errors common to all current models | R2/R4 [R]; DIMED shared failures [Lit] | Cannot yet separate bias (fixable) from ambiguity (not fixable) | **Supported; nature unresolved** |
| 4 | Label/sensor offsets (SUN sensors, Xtion metadata, TUM posters) | SUN offsets +0.05…+0.12; TUM fr3 +0.45 | FARO/LiDAR offset only 0.013; offsets agree across 4 foundations (could be scene content) | Contributor |
| 5 | Camera / FOV extrapolation | Kinect v2 widest FOV; FoundationGeo focal-coverage finding [Lit] | Known K removes only 15 %; the view-level component persists under K (75 % of variance) | Minor contributor |
| 6 | Optimisation / regularisation choices | — | Identical failure across 40 S4 runs and all architectures | Not the cause |
| 7 | Evaluation noise | AV2 support noise; small families | Large regressions far exceed noise | Explains small effects only |

### 3.5 Which conclusions hold across foundations, and which are specific

- **Across foundations:**
  - in-distribution gains are mostly offsets (ViT-B, ViT-L; FG is image-level in-domain but fails out of domain);
  - learned heads regress on ARKitScenes;
  - the ensemble helps;
  - known K helps;
  - the view-level variance share and the consensus ceiling (R1–R3) hold for ViT-L, FG and the ensemble.
- **Specific:**
  - ARKit is calibrated for ViT-L (mean *y\** +0.008) but not for FG (−0.075). [R]
  - The AV2 slot effect is MoGe-specific and comes from one camera.
  - The TUM fr3 poster ambiguity is scene-specific.
  - The Kinect v2 FOV hypothesis is untested.
  - Depth Pro 2 behaves differently: heavy-tailed scale outliers on the matched protocol, with only Spearman 0.38 correlation to the ensemble.

### 3.6 Unresolved questions (ordered by decision value)

1. Is the view-level error mostly *teacher excess* (learnable) or *Bayes residual* (ambiguity)? §4.7 shows why this decides everything.
2. What fraction of the R3 consensus ceiling survives realistic alignment (estimated poses, occlusion, dynamics)?
3. Do labels that are free of family offsets (consensus) avoid the V6 family-lookup failure when used to train a full student?
4. Does metric-pose scale add value beyond scale-free consensus without reintroducing family offsets?
5. Where do the newest open frontier models sit on fresh camera families? (MetricAnything student, DA3-metric, MoGe-3, UniDepthV2/UniK3D on the project's protocol.)

---

## 4. Fundamental mathematical analysis

### 4.1 Notation

| Symbol | Meaning | Units |
|---|---|---|
| *v*, *s*, *F* | View (one image), scene (group of views of one static environment), camera family | — |
| *I_v* | RGB image of view *v* | — |
| *g_v(u)*, *D_v(u)* | Ground-truth and predicted planar depth at pixel *u* | m |
| *σ_v* = log *λ_v* | True log scene scale for view *v*; the depth map is the scale times a scale-free shape | log m |
| *σ̂_v* | Model's log scale | log m |
| *e_v* = *y\*_v* ≈ *σ_v* − *σ̂_v* | Log-scale error. AbsRel-optimal scalar correction in the implementation (weighted median of *g/D* with weights *D/g*) | log |
| *μ_F*, *a_s*, *b_v* | Family, scene and view components of *e_v* (zero-mean within their level) | log |
| *r* = σ_a²/(σ_a² + σ_b²) | Within-scene intraclass correlation of the error | — |
| ρ | Correlation of two models' errors on the same view | — |
| *f*, δ_f | Focal (MoGe normalised); log-focal error of an estimate | —, log |
| ε | Elasticity of the image-level scale error to δ_f | — |
| *T_BA* = (*R*, *t*) | Relative pose from view A to view B; *t* metric or known only up to scale | m |
| *d_v(u)* | Predicted scale-free depth (shape); *D_v* = e^{σ̂_v} *d_v* | — |

### 4.2 Identifiability: what a single image can and cannot determine

**Similarity invariance** [Math].
- For a pinhole camera, *x* = *f X/Z* + *c*. The image of the scene scaled by λ, (λX, λY, λZ), is identical.
- So *p(I | scene, λ)* is constant in λ for the geometric part of image formation.
- All absolute-scale information in a single image therefore comes from a *learned joint prior* over content and size, *p(λ | content)*: object sizes, scene types, camera-height regularities, texture statistics.
- Knowing *K* removes the focal–distance (dolly-zoom) coupling. It does not remove λ.

**Bayes decomposition** [Math]. Under squared log loss, the best monocular estimator is *σ̂\*(I)* = E[σ | I]. Any estimator *σ̂* has risk

$$R(\hat\sigma)=\underbrace{\mathbb E[\operatorname{Var}(\sigma\mid I)]}_{R^*\ \text{(ambiguity; irreducible)}}+\underbrace{\mathbb E[(\hat\sigma(I)-\mathbb E[\sigma\mid I])^2]}_{\text{excess risk (reducible by data/learning)}}.$$

- Data and learning reduce only the excess term.
- The scientific question for any proposal is therefore: *which training signal reduces excess risk on distributions not seen in training?*
- Under AbsRel, the optimal scalar decision is the tilted median *a\** ≈ μ − (σ²_post + *s*²) for log-normal residuals (theory review §2.1). This shifts the target but leaves the decomposition intact.

### 4.3 An additive error model and what each information source removes

Write, for view *v* of scene *s* in family *F*,

$$e_v=\mu_F+a_s+b_v+c_v,\qquad c_v\approx-\varepsilon\,\delta_{f,v}\ \ (\text{U regime only}).$$

Measured shares of var(*e*) for the ensemble (R1):

| Regime | *μ_F* | *a_s* | *b_v* |
|---|---|---|---|
| U | 0.08 | 0.23 | 0.70 |
| K | 0.03 | 0.23 | 0.75 |

The camera term *c_v* takes 13–30 % of var(*e*_U) and overlaps the others.

| Information source | Removes | Leaves | Measured / estimated effect |
|---|---|---|---|
| Train-set constant | Pooled mean | *μ_F* deviations, *a*, *b* | −3.8 % LOFO (ViT-B) [M] |
| Learned head on a small cohort | *μ_F* **in-family only** | Everything out of family; adds error ≥ σ_F² on new families | +8 … +19 % LOFO [M] |
| Known *K* | *c_v* | *μ*, *a*, *b* | −15.2 % (ensemble) [M] |
| *K*-model ensemble | Model-specific parts (1 − ρ ≈ 0.2–0.5) | Shared parts | Floor ≈ 0.82 σ [Math, R2] |
| **Scale-free multi-view consensus label** | (1 − 1/*n*) of *b_v* | *μ_F*, *a_s*, *b̄/n*, alignment noise | Label ceiling −15 … −24 % AbsRel on ARKit (R3) |
| **Metric-pose label** | *μ_F* + *a_s* + *b_v* | Pose-scale and alignment noise | Unknown. Session 5 C1–C3 and E0 measure it |
| Sensor GT | All | Sensor offsets, label noise | — |

### 4.4 Why small labelled cohorts teach offsets, not scale [Math, consistent with M]

Let the training data contain *D* families, and let the features *x* identify the family (decodability 0.98 [M]). Write *e_v* = *μ_F* + *w_v*, where *w* is the within-family part. ERM learns *ĥ(x)* ≈ *μ̂_F(x)* + *ŵ(x)*. On a new family *F'*:

$$\mathbb E[(e-\hat h)^2]=\underbrace{(\mu_{F'}-\hat\mu(x_{F'}))^2}_{\text{extrapolated lookup}}+\mathbb E[(w-\hat w)^2].$$

1. **The first term.**
   - The lookup assigns *F'* the offset of whichever training family it resembles.
   - Its expected value is σ_F² + Var(*μ̂*). This exceeds the constant's σ_F² unless the lookup happens to be right.
   - ARKit is the visible case: heads applied +0.10…+0.19 where the truth was +0.006…+0.008. [M]
2. **The second term.**
   - It improves only if *ŵ* captures a relation of *w* to content that transfers.
   - In-family R² ≤ 0.26 [M], and held-out within-unit correlations average 0.42 (U).
   - The ceiling is therefore 1 − (1 − ρ²) ≈ 18 % of the within-family MSE, about 9 % in log-RMSE (theory review §4.1). Any intercept error wipes it out.
3. **The orthogonality principle** (theory review §2.7).
   - A residual learned on Q estimates E_Q[*e*|*x*] − E_P[*e*|*x*], which is a property of the pair (P, Q).
   - Stronger foundations leave less shared residual, so their residual heads transfer worse. The observed ordering is ViT-B > ViT-L > FG.

**Corollary.** To learn the transferable within-family relation, the learner needs labels without family offsets relative to the teacher, covering a very large variety of content. Getting more cameras of the same kind does not provide this. It needs either many more labelled sources or a label that does not depend on depth sensors.

### 4.5 Correlated ensembles [Math, R2]

For *K* predictors with equal error variance σ² and pairwise correlation ρ, the averaged log-scale error has variance σ²(ρ + (1 − ρ)/*K*).
- With ViT-L/FG at ρ ≈ 0.68 (0.58 on ARKit), two members give 0.905 σ (measured 0.120 vs 0.132).
- Any number of equally correlated members cannot go below 0.82 σ.
- This is why the committee is a solid, modest backup and not a route past the frontier by itself.
- A geometric mean is also fragile when one member fails catastrophically (UniDepthV2 on DIODE outdoor, §2.9). A larger committee should use a robust location estimate (median or trimmed mean in log space).

### 4.6 Multi-view metric observability during training

Two calibrated views A, B with relative pose *T_BA* = (*R*, *t*). Each model output factorises as *D* = e^{σ̂} *d*. For a co-visible point (pixel rays *r_A(u)*, *r_B(u')*):

$$e^{\hat\sigma_B}d_B(u')\,r_B(u')=R\,e^{\hat\sigma_A}d_A(u)\,r_A(u)+t.$$

**Metric translation known** [Math].
- σ_A and σ_B are both identifiable whenever *t* ≠ 0 and the geometry is not degenerate.
- To first order, for *N* points at depth *z* with baseline *b* perpendicular to the rays and pixel noise σ_px:

$$\operatorname{sd}(\log s)\approx \frac{\sigma_{px}\,z}{f\,b\,\sqrt N}.$$

- Indoor example (*z* = 2 m, *b* = 0.2 m, *f* = 500 px, σ_px = 1, *N* = 1,000): ≈ 6 × 10⁻⁴.
- Driving example (*z* = 20 m, *b* = 4 m): ≈ 3 × 10⁻⁴.
- Random noise is negligible. Label accuracy is set by systematics: pose-scale error of VIO/INS/SLAM (dataset-specific; must be measured), the shape error of *d*, dynamic objects, occlusion and rolling shutter.
- For pure rotation (*t* = 0) only σ_B − σ_A is identifiable.

**Translation known only up to scale** (structure from motion, *t* = λ*t̂*) [Math].
- The equations are invariant under (e^{σ_A}, e^{σ_B}, λ) → *c*·(e^{σ_A}, e^{σ_B}, λ).
- Only **relative** scales σ_B − σ_A (and λ/e^{σ_A}) are identifiable. Absolute scale is not.
- **A geometrically consistent scale-free control** must estimate λ per scene jointly, for example min over λ of the residual. Its labels must then be exactly invariant to multiplying every translation of a scene by any *c* > 0. This is a unit-testable property.
- The control the owner warned about is invalid: normalising ‖*t*‖ while keeping metric depths or metric labels. It asserts a wrong baseline and injects inconsistent geometry.
- Session 5's `mv/geometry.py::scale_ambiguity_residual` already demonstrates where metric information enters. The same functions support the consistent control.

**Consensus label** [Math].
- Let Δ_vw = σ_w − σ_v be the geometrically measured relative true scale.
- For each view *v* of a scene with *n* views, define

$$\tilde\sigma_v=\frac1n\sum_{w}\big(\hat\sigma_w-\Delta_{vw}\big)=\sigma_v-\bar e_s,\qquad \bar e_s=\frac1n\sum_w e_w .$$

- Its error is the scene mean of the teacher's errors, plus alignment noise η. The variance is σ_F² + σ_a² + σ_b²/*n* + var(η), with *μ_F* preserved.
- Excluding *v* (LOO) gives a label that cannot copy the view's own error. Its variance is σ_F² + σ_a² + σ_b²/(*n* − 1) + var(η).
- With LOO labels, the student-limit error in §4.7 becomes β_v + E[*e_w* | *I_v*]: τ_v is removed entirely.
- R3 evaluates exactly this with η = 0. The metric variant replaces ē_s by pose and alignment noise only.

### 4.7 What a monocular student learns from these labels, and when it can beat its teacher

Split the teacher's error on view *v* into

$$e_v=\underbrace{\big(\sigma_v-\mathbb E[\sigma_v\mid I_v]\big)}_{\beta_v:\ \text{Bayes residual}}+\underbrace{\big(\mathbb E[\sigma_v\mid I_v]-\hat\sigma_v\big)}_{\tau_v:\ \text{teacher excess (deterministic in } I_v)}.$$

A student minimising squared error against a label *L_v* converges, in the population and capacity limit, to *f\*(I)* = E[*L_v* | *I_v* = *I*]. [Math]

| Label *L_v* | Student limit *f\*(I_v)* | Student error σ_v − *f\** | Compared with teacher error β_v + τ_v |
|---|---|---|---|
| Single-view teacher *σ̂_v* | *σ̂_v* (τ_v is deterministic in *I_v*) | β_v + τ_v | **Equal.** Plain distillation cannot beat a deterministic teacher except through regularisation side effects |
| Scale-free consensus σ_v − ē_s | E[σ_v \| *I_v*] − E[ē_s \| *I_v*] | β_v + τ_v/*n* + ((*n*−1)/*n*) E[*e_w* \| *I_v*] | Removes (1 − 1/*n*) of the **view-specific teacher excess**. Keeps β_v and the teacher's scene-level error that is predictable from the view |
| Metric pose σ_v + η_v | E[σ_v \| *I_v*] | β_v | Removes all teacher excess, but **learns whatever offset the metric sources have relative to unseen families** (the V6 failure mode) unless the sources are diverse |

**Consequences.**
1. The consensus mechanism can only help to the extent that the view-level error is **teacher excess τ** rather than **ambiguity β**.
2. The sharing across foundations (ρ ≈ 0.6) is compatible with both: shared training biases, or genuinely ambiguous views. DIMED's observation that the same empty table is placed 1.3–5.1× too far by every model with confident structure [Lit] looks like shared bias. A blank poster wall may be genuine ambiguity.
3. Only a student experiment separates them.
4. The consensus label preserves the teacher's family and scene means. It **cannot introduce a family offset**. This directly removes the confound that defeated V6 (§3.3, item 2).
5. The expected gain is largest for "low-context" views, whose consensus label comes from richer views of the same scene. This is a pre-registrable secondary prediction (E2, §10).

### 4.8 Camera geometry and ray representations

- **Shift-mediated focal coupling** in MoGe-type models: *D(u)* = *s*(*z(u)* + *t(f)*). A forced focal error δ_f is absorbed by the shift as Δlog *z_i* ≈ δ_f · z̄_w / *z_i*. This is partly a shape distortion and partly a scale error (theory review §2.4).
- Measured image-level elasticity of the scale error to δ_f [M]: 0.45–0.60 pooled, 0.29–0.35 on AV2, 0.87–1.01 on the SUN sensors.
- A focal estimate with RMSE 0.05–0.09 therefore contributes about 0.02–0.09 to the log-scale error, in quadrature with the ≈ 0.11 that remains even under *K*.
- **Ray representations** (UniDepthV2/UniK3D spherical rays; DA3 depth+ray; FoundationGeo ray-direction field) separate camera from distance along the ray. They fix direction bias and support arbitrary cameras. They do not remove λ. [Lit, Math]
- **Focal coverage** matters for extrapolation. FoundationGeo reports sharp drops outside the training focal range and recovers with 23,700 focal-diverse Blender renders (7-benchmark AbsRel 15.0 → 14.8; a fixed-focal control 15.3). [Lit] A student should inherit focal-diverse training, but focal work cannot touch the 75 % of variance that persists under *K*.
- **K-mode deployment**: supply *K* as rays and solve the shift at the true focal, as V6 already does. EXIF focal is approximate *K* and is an engineering lever, not research.

### 4.9 Spatially varying metric error

- Indoors (dev), a 4×4 log-field removes a further ≈ 17 % of the error left after the scalar oracle (0.0453 → 0.0374, FG). [M]
- Outdoors (AV2), the global scalar removes only 21 % of the raw error, and far range (> 40 m) is compressed by 4–10 %. [R]
- Spatial correction therefore matters most where depth range is large. Pixel-wise scale fields trained at scale (FoundationGeo) and distance-balanced log losses (MetricAnything) are the established tools. [Lit]
- V6's spatial offsets (±1–3 %) were learned from small data. They are not evidence against dense fields.

### 4.10 Semantic and physical size priors

- A size cue gives *Z* = *f H*/*h*. Without *K* it measures *Z/f* with elasticity 1, whereas MoGe-type depth has ε < 1. Plug-in fusion is therefore biased by δ_f. Joint focal–scale inference is the correct form (theory review §3.6). [Math]
- Measured on this cohort [M]:
  - sourced-category coverage 3.7 %;
  - in-the-wild extents of common furniture have broad log-SDs (chair 0.64, table 0.32);
  - objects in one view share error (ICC 0.37);
  - extents are reconstructed accurately once scale is known (robust SD 0.02–0.10).
- Size priors are a narrow-coverage cue for specific failures (the "empty table" class). Foundations already exploit semantics implicitly.

### 4.11 Distributional outputs and uncertainty

- Under AbsRel, a calibrated posterior changes the point decision only through per-image variance tilts, worth −0.5 … −2 % (theory review S4-A) [Math].
- Abstention or gating helps only if the score detects distribution shift. Aleatoric σ does not. [Math]
- Measured: distributions carry information (NLL 2.51 vs 3.04), but their decisions are no better. [M]
- **Keep** a per-pixel uncertainty output for downstream users and for confidence-weighting pseudo-labels. Do not expect it to lower AbsRel.
- Keep the distinction clear: a *probability* is normalised over hypotheses; a *compatibility score* (V2's S(q, x)) is not.

### 4.12 Training-distribution diversity

- For family-level effects, transferable learning needs many families. The theory review's calibrated simulation needed about 13–20 one-camera domains before flexible ERM gave a modest gain [simulation, not evidence].
- MetricAnything reports the first clear metric-depth scaling trend (2 M → 20 M pairs, more than 10,000 camera models) [Lit]. This is external support that *data diversity at scale* moves metric accuracy.
- The consensus route changes the economics: the number of correctly scale-structured training examples is no longer limited by the number of depth sensors, but by the number of posed sequences.

---

## 5. Evaluation of previous research recommendations

### 5.1 Earlier independent reviews (theory review, metric-evidence review)

| Proposal | What was tested | Outcome | Status now |
|---|---|---|---|
| E: offset-absorbing hierarchical head + transfer-calibrated amplitude | ITR-02, ITR-09 (3 foundations, 3 seeds) | Equals the constant (−4.2 / +1.0 / +4.9 %) | **Closed.** Do not repeat |
| D + A: camera-explicit, zoom-equivariant head; identifier removal | ITR-03, ITR-04b | Identifier removal worsened LOFO; paired crop violation ratio 0.88 (target < 0.7); ARKit worse | **Closed for heads.** Equivariance is only re-opened as a property of a representation trained at scale |
| G + B: multi-foundation focal consensus + fusion | ITR-05; S3 GeoCalib arms | Focal gains equal a constant focal-bias control; ensemble not improved | **Closed for focal.** The untrained ensemble is retained |
| F: physical priors (objects, camera height) | S3 Tier-1 | 3.7 % coverage → pre-registered STOP | **Closed for hand-sourced categories.** World-knowledge priors untested (C5 below) |
| "Data first: ≥ 5–10 more adequately sampled families" (S2–S4) | Not executed (access) | — | **Correct but insufficient.** More depth-sensor families of the same kind still teach offsets (§4.4). Data whose *labels* are free of family offsets is the better spend |

### 5.2 Deep Research proposals (the prompt's §5)

| Proposal | Assessment | Decision |
|---|---|---|
| **Proposed architecture** (large geometry encoder → camera/rays → ray-conditioned distance decoder → metric point map → detail refinement) | Describes existing frontier systems (FoundationGeo, UniDepthV2, DA3, MoGe-2/3) [Lit]. As a *student template* it is sound. As a research hypothesis it has no mechanism for the dominant view-level error (§4.3). Building it from scratch means matching 10–20 M-image corpora | **Adopt as the inherited student template** (initialise from FoundationGeo). Do not build from scratch |
| **A. Fully trainable camera-factorised metric geometry** | Camera factorisation is established [Lit]. Perfect *K* is worth −15 % to the ensemble [M]; 75 % of error variance persists under *K* [R] | Inherit, do not research |
| **B. Calibrated multi-view metric teacher supervision → monocular student** | The only proposal that targets the dominant error component (§4.3, §4.7). The original formulation emphasised metric translation; the scale-free consensus is at least as important because it is offset-free and sensor-free | **Adopt in refined form as the primary** (§9.1), with the controls in §10 |
| **C. Counterfactual metric training** | (1) Global scene-scale counterfactuals are image-invariant (§4.2): no information. (2) Object-size counterfactuals (oversized chairs) teach that semantics does not predict size, destroying the prior that monocular scale depends on. (3) Camera/focal counterfactuals are valid but already established (FoundationGeo [Lit]) and act on ≤ 15–25 % of variance. (4) Synthetic gap. The one interesting variant, rendering the same scene with and without context objects, is a *diagnostic* of whether models read object cues (DIMED [Lit]), not a training priority | **Reject as primary.** Keep focal diversity as standard augmentation |
| **D. Complementary foundation experts** | Untrained fusion is the best measured system [M]. Learned fusion added ≤ 1.5 % in-domain [M]; nothing shows it can tell which member is right on unfamiliar images | **Adopt the untrained, robust committee as the backup and deployable baseline.** Reject learned gating |
| **E. Distributional metric representations** | Carry information but do not improve decisions [M, Math §4.11] | Keep as an output and as pseudo-label confidence. Not an accuracy lever |
| **Multi-view design A/B/C/D** (single-image supervised; paired exposure without geometric loss; true metric translations; plus dense teacher) | Good skeleton. Missing pieces: an arm isolating *scale-free consistency* from *metric information*; a *shrinkage* control; exposure-matched frames; dataset-disjoint unseen families; diverse metric sources | **Adopt with modifications** (E2 arms S1–S4, S2s) |
| **Frontier-scale compute estimates** | Plausible for a frontier reproduction. This review argues the decision does not need them yet: a ≈ 130–215 GPU-h pilot answers the scientific question (§10–§11) | Defer |

### 5.3 Frontier trends: established versus assumed

- **Established** [Lit, verified 2026-12-18; see §13]:
  - two-stage relative-then-metric training with spatial scale fields and focal coverage (FoundationGeo);
  - a metric-depth scaling trend with about 20 M heterogeneous pairs and prompt-free distillation (MetricAnything);
  - teacher–student pseudo-labels aligned to sparse GT (DA3, MetricAnything);
  - multi-view self-consistency losses with ground-truth poses (Depth Pro 2);
  - remaining failures are mostly scale and shared across 12 models (DIMED);
  - per-clip rescaling of metric labels by a frozen metric teacher (Scale4D);
  - scene-consistent pseudo-labels from video (StableDepth).
- **Not established:**
  - that any of these methods lowers *single-image* metric error on *unseen camera families* specifically through multi-view consistency;
  - that teacher pseudo-labels help metric accuracy. A third-party summary of the DA3 ablation reports the metric model getting *worse* with teacher supervision (NYU 0.066 → 0.073, KITTI 0.067 → 0.086). I did not verify this in the primary table, and it is a warning.

---

## 6. Independent candidate mechanisms

Each candidate answers the nine required questions:
1. mechanism;
2. new information;
3. why it might generalise;
4. why it might fail;
5. closest prior work;
6. genuine contribution;
7. existing negative evidence;
8. smallest meaningful experiment;
9. result that would justify scaling.

### C1. Cross-view scale-consensus distillation (scale-free) — *primary mechanism*

1. **Mechanism.** On posed image sequences, align the frozen committee's per-view metric predictions through the relative poses (scale-free) to obtain each view's scene-consensus scale (§4.6). Train a monocular student on committee geometry with the consensus scale as its scale label.
2. **New information.**
   - The *true relative scale between views of the same scene*, from geometry.
   - This is exactly the component (*b_v*, 62–80 % of variance [R]) that single-view labels contain only as teacher error.
3. **Why it might generalise.**
   - The labels preserve the teacher's family and scene means. They cannot inject family offsets, the V6 failure mode (§4.7, item 4).
   - The available data scales with posed video, not with depth sensors.
   - It targets content-dependent errors that are shared across foundations (R2, R4).
4. **Why it might fail.**
   - The view-level error may be ambiguity β, not teacher excess τ.
   - Realistic alignment may lose most of the R3 ceiling.
   - Low-context views (the ones that need help most) are also where structure from motion fails.
   - The domain of video frames may narrow the student.
   - The scene-level error *a_s* (≈ 23–28 %) and *μ_F* remain.
5. **Closest prior work.**
   - Scale4D (per-clip rescaling of metric labels by median ratio to frozen DA3 metric depth, used to filter and rescale metric supervision) [Lit].
   - Depth Pro 2 (multi-view self-consistency loss with GT poses) [Lit].
   - StableDepth (scene-consistent video pseudo-labels) [Lit].
   - SD-SSMDE and SC-SfMLearner (scale-consistent self-supervised depth) [Lit].
   - Noisy-Student / Depth-Anything-style distillation [Lit].
6. **Genuine contribution, if it works.**
   - A controlled demonstration that *consensus-denoised* scale labels lower single-image metric error on unseen camera families *beyond matched single-view distillation*.
   - A decomposition of where the gain comes from (view-level excess versus shrinkage).
   - Novelty of the components: **not claimed.** The specific claim and the controls appear untested in the sources found, but the search was limited. Treat as *insufficient evidence of novelty*.
7. **Negative evidence against.**
   - T3o (within-family GT supervision) did not transfer at 1.2k images [M]. Same direction, much smaller data.
   - Depth Pro 2 trains with multi-view consistency yet scores poorly on this cohort [M]. Confounded, not a controlled test.
   - The DA3 pseudo-label warning [Lit, unverified].
8. **Smallest meaningful experiment.**
   - E0: realistic label audit. MacBook, no training.
   - Then E2: matched-exposure pilot, bounded GPU.
   - E1 (MacBook, ViT-B self-consensus) is a necessary-condition check only.
9. **Scale-up trigger.** E2: S2 beats S1 by ≥ 5 % aggregate unseen-family raw AbsRel (CI excluding 0); S2 beats the shuffled-scene control S2s by ≥ 3 % (CI excluding 0); no unseen family worse than S0 by > 5 % (full criteria in §10).

### C2. Metric-odometry scale supervision (metric poses) — *complementary mechanism*

1. **Mechanism.** The same pipeline as C1, but the translation magnitude is metric (VIO/IMU, INS, laser-registered capture). The label is the geometric metric scale itself (§4.6).
2. **New information.** True absolute scale for every frame of every metric-posed sequence, including scene types with no depth sensor. It also removes *a_s* and *μ_F*.
3. **Why it might generalise.** Metric poses are far more plentiful than metric depth maps (phones with VIO, robot and driving logs). Systematic pose-scale errors (≈ 1 % class, dataset-dependent [Inf]) are about 10× smaller than teacher scale errors (≈ 0.11 log).
4. **Why it might fail.**
   - With few metric sources the student re-learns *their* offsets relative to unseen families (§4.4; S4's failure).
   - VIO scale drift.
   - Degenerate motion.
   - Metric-posed corpora are narrow (phones indoors, cars outdoors).
5. **Closest prior work.** PackNet-SfM / semi-supervised velocity and LiDAR supervision (Guizilini et al.) [Lit]; Depth Pro 2's pose-based consistency [Lit]; DA3/MapAnything training on posed data [Lit]; Session 5's design [M].
6. **Contribution.** Quantifying the value of *metric translation beyond scale-free consensus* on unseen families (S3 vs S2).
7. **Negative evidence.** None direct. The S4 "metric supervision teaches offsets" result is the main risk.
8. **Smallest experiment.** Session 5 Phase 2 (C1–C4: label-free metric-pose scale versus *y\**) and E0's metric arm. Then arm S3 in E2.
9. **Scale-up trigger.** S3 < S2 on unseen families by ≥ 3 % (CI excluding 0) with no family regression > 5 %.

### C3. Frontier committee with robust fusion and plain distillation — *backup and deployable baseline*

1. **Mechanism.** Per-pixel robust log-depth fusion (median or trimmed mean) of K frontier models, with optional distillation into one student using per-image committee labels.
2. **New information.** None beyond the members. It removes the model-specific error components (1 − ρ).
3. **Why it generalises.** No learned parameters, so no offsets are learned. Measured LOFO −4.9 % vs the best member [M].
4. **Why it might fail or plateau.**
   - Correlation floor at 0.82 σ (§4.5).
   - Not uniformly better: on ARKit the ensemble is worse than ViT-L [M].
   - Licence restrictions on members (MoGe-2 CC-BY-NC-SA; Depth Pro 2 research-only).
   - Some members need *K* (DA3, Metric3D v2).
5. **Prior work.** Classic ensembling; Depth Anything-style teacher distillation [Lit].
6. **Contribution.** None scientifically. Practical value only.
7. **Negative evidence.** Learned fusion ≤ 1.5 % [M].
8. **Smallest experiment.** B1 (§10): committee curve on the project's protocol with 2–3 additional open members (MetricAnything student, UniDepthV2/UniK3D, DA3-metric for *K*). MacBook inference, downloads within budget.
9. **Trigger.** It is already the interim deployable system. Distilling it is worthwhile if a single student matches the committee within 2 %.

### C4. Data-scaled camera-factorised student on aggregated metric ground truth — *the conventional frontier route*

1. **Mechanism.** Replicate the MetricAnything / FoundationGeo recipe: aggregate many metric datasets (10⁶–10⁷ pairs), with focal diversity and pixel-wise scale fields.
2. **New information.** Whatever the aggregated datasets add beyond the teachers' training sets. Probably little, because the frontier already uses most public metric data [Inf].
3. **Why it might generalise.** A demonstrated scaling trend [Lit].
4. **Why it might fail.** No project-specific edge. Cost is in the thousands of GPU-hours. Label offsets across sources (MetricAnything needed sparse prompts to cope).
5. **Prior work.** MetricAnything, FoundationGeo, Metric3D v2, UniDepthV2 [Lit].
6. **Contribution.** None beyond reproduction.
7. **Negative evidence.** V5 used 30k images of 5 datasets and regressed [M]. That is not a test at scale.
8. **Smallest experiment.** Not a pilot question. It is a budget question.
9. **Trigger.** Only as the *carrier* for C1/C2 once they pass. Never as a standalone bet.

### C5. World-knowledge size evidence from a vision–language model

1. **Mechanism.**
   - An open-vocabulary VLM names objects and structures and gives size intervals (door height, mug height, car width).
   - The extents are measured in the committee's relative geometry.
   - A joint focal–scale posterior (§4.10) fuses this with the committee scale.
2. **New information.** Web-scale semantic size knowledge that depth datasets do not label, aimed at the "empty table" class of shared failures [Lit, DIMED].
3. **Why it might generalise.** VLM knowledge is not tied to depth-dataset families.
4. **Why it might fail.**
   - Hallucinated sizes.
   - Broad in-the-wild size distributions (chair log-SD 0.64 [M]).
   - Shared error among objects in a view (ICC 0.37 [M]).
   - Focal coupling under U.
   - Coverage limited to frames with recognisable objects.
5. **Prior work.** RSA, TR2M, "Language as Prior, Vision as Calibration", UniMetric, MAGE [Lit, via theory review].
6. **Contribution.** Possibly the joint focal–scale treatment with MoGe-type elasticity (theory review §5.2, "potentially novel formulation, insufficient evidence").
7. **Negative evidence.** S3 Tier-1 (hand-sourced categories) failed on coverage, not accuracy [M].
8. **Smallest experiment.** On ARKit dev views, measure the VLM size-interval accuracy and the partial correlation of the implied scale with *y\** given the committee scale (gate: partial ρ ≥ 0.15, ≥ 50 % coverage). Needs a VLM download and a new authorisation.
9. **Trigger.** Partial ρ ≥ 0.2 on two families with ≥ 50 % coverage. Ranked below C1–C3 because its coverage and accuracy are unknown and its literature is crowded.

### C6. Controlled counterfactual renders (focal, context, placement)

- **Mechanism.** Paired renders that vary focal and context independently.
- **Valid parts:** focal diversity, which is established [Lit], and context removal as a diagnostic.
- **Invalid parts:** global scale (no information) and object-size inflation (it destroys the prior).
- **Smallest experiment:** a context-removal diagnostic on 100 renders to test whether the committee's scale depends on object cues.
- **Not a training bet** (§5.2, C).

### C7. Geometry-aware detail refinement (boundaries, thin structures)

- **Mechanism.** A sparse 3D-aware or high-resolution refiner on the student's metric point map (MoGe-3-style [Lit]), trained on synthetic dense GT.
- **What it addresses.** The fine-geometry requirement. Metric scale is not its job.
- **What is missing.** The project has no reliable boundary metric: V6 boundary F1 0.04–0.06 was dominated by GT resolution [M].
- **Smallest experiment.** Build a boundary benchmark (synthetic dense GT + ETH3D/HAMMER-class laser GT).
- **When it enters.** Stage 3 module, only after scale is solved, because AbsRel is dominated by scale.

### C8. Test-time self-consistency

- **Multi-crop / flip test-time augmentation:** R6 is mixed (dev +10.5 % worse). **Rejected.**
- **Test-time adaptation with known *K*** (IntriAdapt-like [Lit]) remains open for the K regime only. Low priority.

---

## 7. Adversarial self-review

### 7.1 Attacking the primary (C1, with C2)

| Threat | How it could create a false positive or negative | Defence built into the plan |
|---|---|---|
| More data exposure | The student improves because it saw more images, not because of consensus | S1 sees **the same frames, order, steps and geometry loss**. Only the scale label differs |
| Shrinkage artefact | Consensus labels have lower variance, so the student compresses its scale predictions. That can help in-family by regression to the mean | **S2s**: consensus over *randomly re-grouped* views of the same family and of matched group sizes. Same shrinkage, no scene information. Mechanism claim needs S2 < S2s |
| Dataset / camera recognition | The student learns source-specific view relations | Evaluation only on dataset-disjoint, camera-family-disjoint units. Report per-family results |
| Hidden GT | GT-based co-visibility or occlusion gating during label generation | Labels use predicted depth and poses only. A GT-perturbation audit (labels bit-identical when GT is altered, as in S2 §B3) is a pre-registered gate |
| Different evaluation masks | Comparisons on different pixels | Fixed per-view pixel sets plus full-map metrics; identical across arms |
| Teacher contamination | Teachers trained on evaluation datasets (for example SUN RGB-D is listed in MetricAnything's sources [Lit]) | Arm-to-arm contrasts are unaffected. Claims against the frontier only on audited fresh cohorts |
| Capacity | — | Identical student architecture and initialisation in all arms |
| Training budget | — | Identical steps, batch and learning-rate schedule. Report images seen |
| Selection on dev | Tuning on the units that score | Pre-registered recipe. Evaluation families used once per stage. Confirmation used once, never for ranking (`AGENTS.md` §10) |
| R3 is optimistic | *y\** (AbsRel-optimal at GT pixels) is not what alignment measures (co-visible pixels, shape errors) | E0 measures realistic labels before any spending |
| Ambiguity, not bias | If the view-level error is β, S2 ≈ S1 | That is a valid negative. E2 is designed to detect it |
| Low-context views are unregistrable | Structure from motion fails on blank walls and empty tables, the views that need labels | Prefer VIO/SLAM-posed sources (IMU keeps the trajectory through textureless frames). Report label coverage by content type |
| Video-frame domain gap | Blur, narrow content; the student drifts | Replay distillation on diverse single images. Unseen families include still-image datasets |
| Metric sources teach offsets (C2) | S3 learns the metric sources' calibration | ≥ 5 metric source families. Report S3 per unseen family. Compare with S2 |
| Inherited teacher errors | C1 cannot fix *a_s*, *μ_F*, or failures shared by every teacher | State the C1 ceiling explicitly (≈ 20–25 % of label AbsRel on ARKit). Beyond that, C2 is needed |
| Licensing | Distilling from NC-licensed teachers may restrict the student | Committee members' licences recorded. A permissive-only committee (FoundationGeo MIT, DA3 Apache-2.0) is pre-specified as a variant |

### 7.2 What result would prove the primary wrong

1. **E0:** realistic consensus labels reduce label AbsRel by < 10 % on ARKit, or LOO by < 5 %. The signal does not survive real alignment.
2. **E2:**
   - S2 − S1 > −2 % (point estimate) on unseen families; or
   - S2 ≈ S2s; or
   - gains only on source families.

   Any of these means the view-level error is not learnable from consensus, or the gain is shrinkage.
3. **E2:** S1 worse than S0 by > 5 %. The distillation recipe itself damages the teacher. This is an engineering failure that must be fixed before any scientific conclusion.
4. **Stage 2:** the gain disappears at ViT-L/FoundationGeo scale, or fails gate G.

### 7.3 Attacking the backup (C3)

- The correlation floor bounds the gain at ≈ 10–18 % of scale sd.
- Per-family it can lose (ARKit).
- A naive geometric mean is fragile to a catastrophic member (§2.9). A median needs ≥ 3 members.
- Inference cost is not a constraint here.
- C3 is a sound *floor*, not a path past the frontier by itself.

### 7.4 Proposals rejected in this review (and why)

| Proposal | Reason |
|---|---|
| Any further head, adapter or LoRA trained on the existing cohort | §4.4; at least 9 classes measured negative |
| Counterfactual scene-scale or object-size training | §5.2, C |
| Multi-crop test-time augmentation | R6 |
| Learned gating or fusion of experts | ≤ 1.5 % [M]; no shift detector |
| GeoCalib or other independent focal estimators as a metric lever | [M] S3 |
| Retrieval / nearest-neighbour scale transfer from a labelled database | Not tested directly. ("V613 NN" was a neural-network head, not nearest neighbours.) By §4.4, retrieval on the same pooled features inherits the family-lookup failure unless the database covers the target family. The parametric analogue (heads on pooled tokens) failed LOFO [M] |
| Building a new geometry foundation from scratch | No mechanism advantage; frontier-scale cost (C4) |

---

## 8. Ranked recommendations

Scores are reviewer judgement [Judg] on a 1–5 scale (5 = best). For "cost", 5 means cheap.

| Rank | Candidate | Targets which error component | Evidence that the component is large | Evidence that the mechanism works | Information new to the foundations | Cost to a decisive answer | Risk of a false positive | Role |
|---|---|---|---|---|---|---|---|---|
| **1** | **C1 cross-view consensus distillation** | *b_v* (62–80 %) | 5 (R1–R3) | 2 (label ceiling only) | 4 (true relative scale between views) | 4 (E0 free; E2 ≈ 130–215 GPU-h) | Low, given the S1/S2s controls | **Primary** |
| 2 | C3 robust frontier committee | Model-specific parts | 5 | 5 (measured, LOFO −4.9 %) | 1 | 5 | Low | **Backup; deploy now** |
| 3 | C2 metric-odometry supervision | *μ_F* + *a_s* + *b_v* | 5 | 1 (Session 5 pending) | 5 | 4 (arm S3 of E2) | Medium (offset relearning) | **Arm of the primary** |
| 4 | C5 VLM world-knowledge size evidence | Shared "empty table" failures | 3 (DIMED) | 1 | 4 | 3 | Medium | Exploratory, after E2 |
| 5 | C7 detail refinement | Boundaries, thin structures | Unmeasured here | 4 (literature) | 2 | 3 | Low | Stage 3 module |
| 6 | C4 conventional data-scaled training | All | — | 4 (literature) | 2 | 1 | Low | Carrier for C1/C2 only |
| — | C6 counterfactual scale, C8 test-time augmentation | — | — | Negative or invalid | — | — | — | Rejected |

---

## 9. Selected primary architecture and backup

### 9.1 Primary: Cross-View Scale Distillation (XVSD) into a FoundationGeo-initialised student

**This is a learning strategy with an inherited architecture.** It is not a new network. What is new is the *label factory* and the *controlled test*.

```
──────────────────────── OFFLINE LABEL FACTORY (training only) ────────────────────────
posed sequence {I_1..I_n}  +  poses {T_i} (metric, or up to scale)  +  K_i (if known)
        │
        ▼
frozen committee 𝒯 = {FoundationGeo-1.1, MoGe-2 ViT-L, (+ MetricAnything-student, UniDepthV2/UniK3D;
                     DA3-metric only where K is known)}
   per view, per member m: affine-invariant points P_v^m(u), mask, focal f̂_v^m, log-scale σ̂_v^m (scale field S_v^m(u))
        │  robust log-space fusion (median for ≥3 members, mean for 2) → shape d_v(u), σ̂_v, confidence c_v(u)
        ▼
cross-view alignment  (Session-5 mv/geometry.py: reproject, bilinear sample, co-visibility from PREDICTED depth)
   pairwise robust relative log-scale Δ_vw (scale-free; per-scene λ free)      [arm S3: absolute σ_v from metric |t|]
        │  graph consensus (LOO):  σ̃_v = mean_{w≠v} (σ̂_w − Δ_vw),  quality q_v from residuals, n, baseline/depth
        ▼
per-view labels: shape d_v(u), scale σ̃_v, (optional region-level scale), weights q_v · c_v(u), audit flags
──────────────────────── STUDENT (single RGB image at inference) ────────────────────────
I ─► DINOv3 ViT-L encoder (init FoundationGeo-1.1, MIT) ─► multi-scale conv decoder
                         ├─► affine-invariant point map p(u) + validity mask m(u)
                         ├─► ray-direction correction Δ(u)          (FoundationGeo field)
                         ├─► pixel log-scale field ℓ(u)              (FoundationGeo field)
                         └─► per-pixel log-depth uncertainty κ(u)    (output only)
   U regime: focal and shift solved from p(u) (MoGe/FG solver)      K regime: shift solved at the true focal
   metric point map X(u) = exp(ℓ(u)) · p′(u);  depth z(u) = X_z(u)
```

**Mathematical formulation.**
- Notation as in §4.1. The student outputs *p(u)* (affine-invariant), the corrected point *p′(u)* and the scale field ℓ(*u*). The image log-scale is σ̂^S = median_u ℓ(*u*) over valid pixels.
- **Label (scale-free consensus, LOO):** σ̃_v = (1/(*n* − 1)) Σ_{w≠v} (σ̂_w − Δ_vw).
  - Δ_vw is the robust (Huber / median) log-ratio that makes the committee depths of *v* and *w* agree at co-visible points, under the known rotation and the translation direction, with the per-scene λ solved jointly.
  - In the population limit LOO removes τ_v entirely, whereas all-view consensus leaves τ_v/*n* (§4.7). LOO is therefore the primary label.
- **Quality weight:** *q_v* = 1[*n* ≥ 3, coverage ≥ 5 %, median baseline/depth ≥ 0.05] · exp(−MAD_v/0.05). All thresholds are fixed before any scoring.

**Training objective** (per view; *N* sampled valid pixels):

$$\mathcal L=\lambda_g\,\mathcal L_{\text{geom}}+\lambda_s\,\mathcal L_{\text{scale}}+\lambda_m\,\mathcal L_{\text{GT}}+\lambda_r\,\mathcal L_{\text{replay}}+\lambda_c\,\mathcal L_{\text{cam}}$$

| Term | Definition | Purpose |
|---|---|---|
| ℒ_geom | MoGe/FG affine-invariant point-map loss of *p* against the committee shape *d_v*: global closed-form scale/shift alignment plus multi-scale local patches plus normals; weighted by *c_v(u)* | Inherit the committee's relative geometry and detail |
| ℒ_scale | *q_v* · \|σ̂^S_v − σ̃_v\| (log-L1), plus a spatial term \|ℓ(*u*) − σ̂^S_v − (log *D*^𝒯_v(*u*) − σ̂_v − log *d_v(u)*)\| that keeps the committee's *relative* scale field | **The only term whose label source differs between arms** |
| ℒ_GT | Metric log-L1 on sensor-GT frames, family-balanced | Arm S4 only in E2; a small anchor in Stage 2+ |
| ℒ_replay | ‖*z*^S − *z*^{init}‖ in log space plus feature distillation to the frozen initial FoundationGeo, on a diverse single-image set | Prevents narrowing to the video-frame domain and forgetting |
| ℒ_cam | \|log *f̂* − log *f*_true\| where *K* is known | Auxiliary. Never used to produce depth in U |

Starting weights for E2 (fixed before running; not tuned on evaluation families): λ_g = 1, λ_s = 1, λ_m = 0 (S4: 1), λ_r = 0.5 annealed to 0.1, λ_c = 0.1.

**Data requirements.**

| Stage | Training corpus | Evaluation |
|---|---|---|
| Stage 1 (E2) | ≥ 5 metric-posed source families (so S2 and S3 share the same frames); ≥ 100 sequences each; ≈ 300k frames. Examples: ScanNet++ iPhone and DSLR (access), ScanNet (agreement), Argoverse 2 sensor logs outside the evaluation cohort, a second driving rig (nuScenes/Waymo, registration), TartanAir/Hypersim (synthetic, posed; "exposed" status only restricts evaluation) | ≥ 5 dataset-disjoint unseen families (§10) |
| Stage 2 | Add scale-free sources (SfM-posed consumer video). 1–3 M frames, ≥ 10 source families | As above |
| Stage 3 | 10–20 M frames, including GT datasets and committee labels on unlabeled single images | As above |

**Supervision strategy.**
- Geometry always comes from the committee, because it is better than sensor GT in detail and coverage.
- Scale comes from the consensus (scale-free) or the metric pose (metric arm).
- Sensor GT enters as a small anchor only after E2 has shown which scale source works.
- Never use GT-derived co-visibility in the label factory.

**Known and unknown camera.**
- U: the student's own focal and shift solve, as in FoundationGeo/MoGe.
- K: the shift is solved at the supplied focal. No retraining is needed, because V6 already supports both paths.
- Focal diversity in training: random centred crops with correctly updated *K* and FoundationGeo-style focal coverage.
- EXIF focal is treated as an approximate *K* at deployment (engineering choice).

**GPU scaling strategy.** Stage 1 is a pilot at fixed FoundationGeo size. Stage 2 scales data, not model size. Stage 3 adds data and, optionally, a ViT-G variant only if the Stage 2 scaling curve (data axis) is still improving.

**Expected failure modes.**
- Consensus gain is real in-family but vanishes on unseen families (shrinkage, or source-specific view relations).
- Ambiguity-dominated view error (S2 ≈ S1).
- Pose or structure-from-motion failures concentrated on low-context frames.
- Student drift to the video domain.
- Metric-pose offsets (S3).
- Detail loss from distillation.
- Licence constraints on NC teachers.

**Independent evaluation protocol.**
- Dataset-disjoint unseen camera families, with scene-group IDs and U/K regimes.
- Fixed GT pixels and full maps.
- Raw primary; aligned as a geometry check.
- Composite = geometric mean over adequately sampled families.
- Paired scene-cluster bootstrap.
- Failure rate (δ₁ < 0.5).
- Per-family bias and dispersion of *y\**.
- Within-scene ICC of student errors (mechanism readout).
- Boundary F1 on dense-GT subsets.
- One-shot confirmation on a fresh cohort (§10).

### 9.2 Backup: robust frontier committee, plain distillation optional

```
I ─► {FoundationGeo-1.1, MoGe-2 ViT-L, + MetricAnything-student, UniDepthV2/UniK3D; DA3-metric & Metric3D v2 when K known}
      each: metric depth D_m(u) (U: own focal; K: true focal)
  ─► log D(u) = median_m log D_m(u)   (geometric mean if 2 members), untrained
  ─► optional MoGe-3 refiner for detail (CUDA only)
  ─► optional distillation into one FoundationGeo-initialised student with per-image committee labels (= arm S1 of E2)
```

- **Measured:** the 2-member version reaches LOFO composite 0.0959 (U) and 0.0814 with *K* [M].
- **Ceiling:** ≈ 0.82 σ in scale-error sd (§4.5).
- **Materially different from the primary:** it adds no cross-view information. It is also the exposure-matched control for the primary.
- **Training objective, if distilled:** the same ℒ_geom + ℒ_replay as §9.1. ℒ_scale uses the single-view committee scale.
- **Camera handling:**
  - U: each member uses its own solver, and members that need *K* are excluded.
  - K: every member gets the true focal.
- **Failure modes:**
  - correlated-error floor;
  - one catastrophic member dominating a 2-member mean;
  - members with non-commercial licences;
  - per-family losses (ARKit).
- **Evaluation:** identical to §9.1.

### 9.3 Is the evidence sufficient to select a final architecture?

**No.**
- The evidence selects the *learning signal* to test (C1, with C2 as an arm) and the *inherited student template* (FoundationGeo).
- It does not show that a student trained on consensus labels transfers.
- E2 resolves this. Its outcomes map directly to a final choice:
  - S2 passes → XVSD.
  - S2 fails and S3 passes → metric-odometry student (C2) with ≥ 10 metric source families.
  - Both fail → committee only. Pause training spend. Consider C5 as the last new information source.

---

## 10. Pre-registered validation campaign

**Rules common to all experiments.**
- The partition plan is fixed *before any label is generated*:
  - training sources and evaluation families are disjoint at dataset level;
  - evaluation families are never used for fitting, label-threshold choice, early stopping or ranking;
  - ranking uses dev only;
  - confirmation is used once and never ranks (`AGENTS.md` §10).
- Exposed datasets (KITTI, DDAD, iBims-1, ETH3D, NYU, DIODE, Hypersim, VKITTI2, TartanAir, HAMMER, GSO) may be training sources but are diagnostic only for evaluation.
- Every run records: code digest, committee member hashes, label-factory digest, frames seen, device and precision, seeds, per-view outputs.
- U and K are reported separately. Raw and aligned are reported separately.
- The original gate G is **not** modified (E3).

**Proposed allocation.** Fix it after access checks and before E0 labels.

| Role | Datasets / families |
|---|---|
| **Unseen evaluation families** | ARKitScenes iPad/FARO (223 visits; best-powered; every V6 method failed here); SUN RGB-D kv1/kv2/RealSense (proxy groups; flagged); TUM (underpowered; descriptive); **≥ 2 newly captured families** (B2) |
| **Training sources** | Everything posed that is not in the evaluation list |
| **Confirmation** | Untouched `confirm` buckets of ARKitScenes and TUM (`v6split1`), plus the fresh cohort's held-back half |

Committee training-set overlap with every evaluation family must be audited and reported. It does not bias arm-to-arm contrasts but does bias any frontier claim.

**ARKitScenes discipline.**
- E0 and E1 use only the ARKit `train` bucket. E2 evaluates on the ARKit `dev` bucket (79 visits; add frames per visit for power).
- ARKit `dev` has been examined repeatedly in V6, but it is never used to fit, label-tune or select anything in this campaign. Disclose this with every result.
- **Disclosure:** this review's re-analyses R1–R4 read existing ARKit `train`+`dev` outputs, and those results motivated this plan. ARKit `dev` results in E2 are therefore *development* evidence.
- The fresh cohort (B2) is the only uncontaminated test.

### E0 — Realistic consensus-label audit (MacBook, no training) — *next step*

| Field | Specification |
|---|---|
| Hypothesis | GT-free, scale-free consensus scale labels from the ViT-L+FG committee, aligned with true rotations and translation directions (per-scene λ free), reduce per-view label raw AbsRel relative to single-view committee labels on ARKitScenes: by ≥ 12 % with all views, and by ≥ 8 % with LOO |
| Controls | Single-view label; shuffled-scene consensus (same family, matched *n*); perfect-alignment emulation (R3) as the ceiling; metric-pose label where poses are metric |
| Partitions | ARKitScenes **`train` bucket only** (144 visits). ARKit `dev` is reserved untouched for E2's unseen-family evaluation, because E0 informs the go/no-go decision. Argoverse 2 `train`+`dev` (Session 5 poses); ETH3D train/dev scenes; TUM (if authorised). GT used only for scoring. No `confirm`/`final` |
| Primary metric | Label raw AbsRel at the cached GT pixels, U and K, per family; paired scene-cluster bootstrap (2,000) |
| Secondary | Label log-scale RMS vs *y\**; coverage (fraction of views with *q_v* > 0); dependence on *n*, baseline/depth and committee disagreement |
| Success | ARKit thresholds above, with CI excluding 0. Shuffled control ≤ 3 % improvement. Label GT-perturbation audit bit-identical |
| Failure | < 10 % (all views) and < 5 % (LOO) on ARKit → close C1 as a label source. C2 is decided by Session 5 C1–C4 plus E0's metric arm |
| Inconclusive | < 20 scene groups usable, or coverage < 50 % |
| Seeds | Deterministic. Bootstrap seed fixed |
| Runtime / data | About 10 extra frames per ARKit visit (≈ 2,200 frames) plus `.traj` poses: ≈ 1.5–2 GB download (needs authorisation; ledger has 9,142,905,975 B remaining as of this review). Committee inference ≈ 1 h on MPS. Alignment: CPU minutes |
| Stopping | One pass. Alignment thresholds fixed from Session-5 Phase-1 geometry tests, never tuned on scored data |
| Interpretation | **Positive** → acquire E2 data. **Negative** → C1 closed; E2 runs only S1/S3/S4 if Session 5 supports metric poses. **Inconclusive** → add frames per visit once |

### E1 — Learnability check at small scale (MacBook, optional, informational)

| Field | Specification |
|---|---|
| Hypothesis | A MoGe-2 ViT-B student (existing `depthModelMax/v6/rep` trainer, T3-type LoRA + decoder) trained **only on its own LOO consensus labels** (no GT, no committee) from ARKit `train` visits improves raw U AbsRel on held-out ARKit `dev` visits by ≥ 3 % against both T0 and the shuffled-consensus control |
| Controls | T0; self single-view labels (an identity target, which tests optimiser drift); S2s shuffled |
| Partitions | ARKit `train` bucket only, split by a pre-registered visit hash into ≈ 100 training visits (≈ 30 frames each, ≈ 3,000 frames) and ≈ 44 held-out visits (in-family, new scenes). ARKit `dev` stays untouched for E2. SUN kv1/kv2/RealSense as an unseen drift check |
| Budget | 600 steps × 8 images (S4 saturated by 300–500 steps), 3 seeds, 3 arms ≈ 11 h MPS; ≈ 2.5–3 GB data (cumulative with E0 ≤ 5 GB) |
| Success | ≥ 3 % in-family improvement vs both controls (paired CI excluding 0) in ≥ 2 of 3 seeds. No unseen family worse by > 5 % |
| Interpretation | **Positive** raises confidence in E2. **Null** is "not learnable at about 4k frames" and is **not** decisive (T3o precedent: 1.2k images were too few for within-family learning), so it does not block E2. **Harmful** (in-family worse by > 3 %) blocks E2 until explained |

### E2 — Matched-exposure scale-label-source pilot (bounded GPU) — *the decisive experiment*

| Field | Specification |
|---|---|
| Hypothesis H2 | A FoundationGeo-initialised student trained with LOO consensus scale labels (S2) has lower unseen-family raw U AbsRel than an identical student trained with single-view committee scale labels (S1) |
| Arms | All share student initialisation, frames, sample order (seeded), steps, batch, LR schedule, ℒ_geom and ℒ_replay. They differ only in ℒ_scale's label. **S0**: committee and FoundationGeo, untrained. **S1**: single-view committee scale. **S2**: LOO scale-free consensus. **S2s**: shuffled-scene consensus (same family, matched *n*). **S3**: metric-pose scale. **S4**: sensor-GT scale (on the GT subset; compared within that subset) |
| Seeds | 2 per trained arm, paired across arms |
| Data | ≥ 5 metric-posed source families, ≈ 300k frames. Unseen families as in the allocation table |
| Budget | 10k steps × 32 images per run. Estimated 11–18 GPU-h per run (assumption: 5–8 img/s for a 313 M ViT-L forward+backward at 1,400–2,500 tokens in bf16 on one A100/H100-class GPU; **measure in the first hour and re-plan**). 5 trained arms × 2 seeds ≈ 110–180 GPU-h. Committee labels ≈ 15–30 GPU-h. Evaluation ≈ 5 GPU-h. **Total ≈ 130–215 GPU-h** |
| Primary metric | Unseen-family composite raw U AbsRel. Contrast S2 vs S1 |
| Secondary | K regime; scalar-aligned AbsRel; δ₁; failure rate; per-family *y\** bias and sd; within-scene vs scene-level error sd of the student on posed unseen families; boundary F1 on a dense-GT subset; label coverage |
| **Pilot continuation threshold** (pre-specified; additional to, not replacing, gate G) | (a) S2 − S1 ≤ **−5 %** aggregate, CI excluding 0, in both seeds; (b) S2 − S2s ≤ −3 % with CI excluding 0 (shrinkage excluded); (c) no adequately sampled unseen family with S2 worse than S0 by > 5 %; (d) scalar-aligned AbsRel of S2 within +2 % of S0; (e) label GT-perturbation audit passes |
| Pre-registered mechanism predictions | S2 reduces the student's view-level error sd more than its scene-level sd. Gains are larger on views with low committee agreement or few co-visible neighbours. Failing these while (a) passes flags an unexplained gain to be investigated before Stage 2 |
| Failure | S2 − S1 > −2 % (point) → C1 closed. If S3 − S1 ≤ −5 % (CI excluding 0) and (c)/(d) hold → continue with C2 only. If S1 > S0 + 5 % → recipe broken (engineering). Fix it once, then rerun S1/S2 only |
| Inconclusive | Point estimate between −2 % and −5 %, or CI spans 0 → **one** pre-registered extension at 2× data with the same arms. No further extensions |
| Stopping | Fixed step budget. Final-step weights are evaluated (no checkpoint picking on evaluation families). Abort a run on non-finite loss or if S1's monitor loss diverges from S0 by > 10 % on source dev scenes (recipe fault). Abort the pilot if measured throughput implies > 1.5× the budget, and re-plan before spending more |
| Interpretation | **Positive:** offset-free view-level supervision transfers. Proceed to E3. **Negative:** the view-level error behaves as ambiguity for current students, or the gain is shrinkage. Stop training investment; deploy C3 |

### E3 — Stage 2 confirmation at scale (GPU)

| Field | Specification |
|---|---|
| Hypothesis | The E2 winner, trained on 1–3 M frames (adding scale-free sources), passes the **unchanged gate G** against FoundationGeo alone and against the committee, in U and K |
| Gate G (unchanged) | (1) ≥ 70 % of adequately sampled unseen families improve; (2) none regresses > 5 % (point); (3) aggregate ≤ −10 % with CI excluding 0; (4) better than the train-constant-calibrated reference (CI); (5) full-map geometry and catastrophic rates not worse by > 1 pp; (6) ≥ 3 seeds; (7) holds for both backbones tested (FoundationGeo-initialised and MoGe-2-ViT-L-initialised students) |
| Then | One confirmation evaluation on the fresh cohort's held-back half and the ARKit/TUM `confirm` buckets. Never used for ranking |
| Budget | ≈ 600–1,500 GPU-h (3 seeds × 2 backbones × winner plus S1 control, at 3–5× E2 data) |
| Stopping / interpretation | Evaluate the data-scaling curve at ½, 1 and 2× E2 data. Stop if the unseen-family composite does not improve between consecutive doublings. **Pass** → Stage 3. **Fail** → stop training investment, publish the negative result, deploy C3 |

### B1 — Committee curve (MacBook, parallel, no training)

| Field | Specification |
|---|---|
| Hypothesis | Adding 1–3 open frontier members, fused by log-space median, improves the unseen-family composite by ≥ 3 % over the ViT-L+FG geometric mean (U and K separately) |
| Members | MetricAnything student pointmap (326 M; MoGe-2-derived) [Lit]; UniDepthV2 or UniK3D (licence to check); DA3-metric (K only); Depth Pro 2 at dense GT-independent pixels (closes S3's PC-0 question) |
| Data | Existing caches plus ≈ 1.3–3 GB of weights each (authorisation; within the ledger) |
| Success / failure | ≥ 3 % (CI excluding 0) → new committee and E2 teacher. Otherwise keep two members |
| Seeds / runtime / stopping | Deterministic inference. About 1–3 h MPS per member on the 2,816 cached views. One pass. Fusion rule (median / geometric mean) fixed before scoring |
| Selection discipline | Committee membership for E2 is decided on `train`-bucket views only. `dev` views, which hold the E2 evaluation units, are scored for reporting and never used to choose members |

### B2 — Fresh evaluation cohort (owner action, no compute)

- Capture ≥ 2 new camera families: for example iPhone Pro LiDAR and iPad, or an Android ToF phone.
- ≥ 30 scenes each, ≥ 5 frames per scene, with intrinsics and VIO poses. Record scene IDs. Hold back half as confirmation.
- Request access to ScanNet++, nuScenes and Waymo.
- This is **the only uncontaminated generalisation test the project can obtain**. Without it every result remains "development evidence on repeatedly examined data".

---

## 11. Staged GPU investment criteria

| Stage | What it establishes | Compute / cost (assumption: $2–4 per GPU-h; to be re-priced) | Entry criteria | Exit to next stage | Abandon if |
|---|---|---|---|---|---|
| **0 — MacBook** | E0 label quality; B1 committee curve; B2 cohort; pre-registration; access requests; E1 (optional) | $0 (≈ 1–2 h MPS for E0, ≈ 11 h for E1; ≤ 5 GB downloads) | Owner authorisation for the small downloads | E0 passes, **or** Session 5 C1–C3 pass for metric poses; unseen families fixed (≥ 5 adequately sampled, or ≥ 3 plus the fresh cohort) | E0 fails **and** Session 5 fails → no training spend; deploy C3 |
| **1 — bounded pilot** | E2: does offset-free cross-view scale supervision transfer to unseen families beyond matched distillation? | ≈ 130–215 GPU-h ≈ **$300–900**, plus 0.5–1.5 TB transient storage | Stage-0 exit | Pilot continuation threshold met | S2 and S3 both fail their criteria |
| **2 — confirmation at scale** | E3: gate G (unchanged) with 3 seeds and 2 backbones; one-shot confirmation | ≈ 600–1,500 GPU-h ≈ **$1.2k–6k** | Stage-1 exit | Gate G passes; the one-shot confirmation agrees in sign and retains ≥ 50 % of the development effect | Gate G fails → stop; publish the negative result |
| **3 — frontier campaign** | Full XVSD (C1 + C2 labels, 10–20 M frames), detail refiner (C7), K-path; frontier comparison on fresh cohorts | ≈ 5,000–20,000 GPU-h ≈ **$10k–80k** | Stage-2 exit | — | Data-axis scaling curve flat across two doublings |

**Scientific versus engineering uncertainty.**

| Scientific (what only experiments answer) | Engineering (solvable with effort) |
|---|---|
| Is the view-level error teacher excess (learnable) or ambiguity? | Pose and structure-from-motion quality at scale; dynamic-object masking |
| Does consensus supervision transfer to unseen families beyond matched distillation and shrinkage? | Data access and licensing (ScanNet++, Waymo, nuScenes; NC teachers) |
| Does metric-pose supervision add value without relearning offsets? | Throughput, storage, CUDA-only components (MoGe-3 refiner) |
| How large is the monocular ambiguity floor R*? | Reproducibility across MPS/CUDA; label-factory correctness tests |

**Reviewer's prior** [Judg; not evidence]:

| Event | Probability |
|---|---|
| E0 passes | ≈ 0.6–0.7 |
| E2 passes, given E0 passes | ≈ 0.3 |
| E3 passes gate G, given E2 passes | ≈ 0.4–0.5 |
| **End to end** | **≈ 0.08–0.10** |

- Reaching a decisive negative costs at most Stage 0 + Stage 1 (≲ $1k plus engineering time).
- That asymmetry is why the pilot is worth running despite a modest prior.

**What counts as enough evidence to spend more:** only the Stage-1 continuation threshold (for Stage 2) and the unchanged gate G plus a one-shot confirmation (for Stage 3). In-distribution gains, gains on source families, and gains on exposed benchmarks never count.

---

## 12. Final recommendation and direct answers

**Recommendation.**
1. Deploy the untrained committee now, and extend it robustly once B1 is done.
2. Close the correction/adaptation line on the current cohort.
3. Run E0 as soon as authorised, together with B1 and B2.
4. Use Session 5's Phase-2 results, when available, as the metric-pose half of E0, without waiting on them for anything else.
5. If E0 passes, run the bounded E2 pilot with the exact arms and thresholds above.
6. Commit to scale only through E3's unchanged gate G.
7. Record this plan in the campaign's own state files. This review did not modify them.

**Where did V5 and V6 fundamentally go wrong?**
- They tried to extract general metric-scale knowledge from small, narrow, offset-laden labelled cohorts placed on top of foundations trained on 10³–10⁴× more data.
- The learnable content of those cohorts relative to the foundation is dataset/camera calibration (§4.4), and every mechanism found it.
- The programme kept varying the *learner* (heads, decoders, LoRA, losses) instead of the *information source*.
- V5 additionally selected on its confirmation data.
- V6's evaluation discipline was excellent. It is why the failure is now well understood.

**Are we solving the wrong learning problem?**
- Yes. "Learn a correction to a frontier model from a few labelled datasets" is domain adaptation.
- The right problem: *obtain supervision free of family offsets for the content-dependent, view-level scale error that current foundations share, at a scale independent of depth sensors, and learn E[σ | I] from it.* Measure only on unseen camera families.

**What should we stop doing?**
- Training heads, adapters, LoRA, decoders or camera-aware losses on the existing cohort.
- Physical-cue pilots with hand-sourced categories.
- GeoCalib and other independent focal estimators as a metric lever.
- Selecting on in-distribution or confirmation scores.
- Treating AV2 sparse LiDAR as an equal-weight scale family.
- Adding gates without adding data.

**What should we preserve?**
- LOFO and LODO protocols; scene-cluster bootstrap; pre-registration; locked partitions; ledgers.
- The cached-pixel evaluation and full-map checks.
- The untrained committee.
- Session 5's validated multi-view geometry (`depthModelMax/v6/mv/`).
- The resumable trainer (`depthModelMax/v6/rep/train.py`).
- The negative-result record.
- The original distance-conditioned and probability ideas, as comparison baselines and as the uncertainty output.

**What is our strongest remaining opportunity?**
- Cross-view scale supervision from posed sequences: scale-free consensus, with metric poses as an arm.
- It targets 62–80 % of the scale-error variance [R] with labels that carry no family offset, and its data is not limited by depth sensors.
- Its label-quality ceiling on ARKitScenes is −15 % to −24 % raw AbsRel at only 3 views per scene [R].
- Whether a monocular student can turn that into single-image accuracy is the open question.

**What would you build if starting today?**
1. A fresh, dataset-disjoint evaluation cohort with scene IDs (B2) and the existing evaluation harness.
2. A robust frontier committee (B1).
3. A label factory that turns posed sequences into committee-geometry plus consensus/metric-scale labels, with GT-independence tests.
4. A FoundationGeo-initialised student trained under the matched-exposure design of E2.
5. Only after E2/E3 pass: scale data, add C7 detail refinement and the K path.

No new backbone and no new head.

**What is the single most informative experiment to run next?**
- **E2**, the matched-exposure scale-label-source pilot (S1 vs S2 vs S2s vs S3 vs S4, identical frames and steps, unseen families).
- Precede it with **E0** (days, $0), which can stop the consensus route before any GPU spend.

**What exact result would justify spending money on training?**
- **Stage 2 money:** in E2, *S2 − S1 ≤ −5 %* aggregate unseen-family raw U AbsRel with a 95 % paired scene-cluster CI excluding 0 in both seeds; S2 − S2s ≤ −3 % (CI excluding 0); no adequately sampled unseen family with S2 worse than S0 by > 5 %; scalar-aligned AbsRel within +2 % of S0; GT-independence audit passed.
- **Frontier-campaign money:** gate G passed unchanged at Stage 2 (≥ 70 % families improve, none > +5 %, aggregate ≤ −10 % with CI excluding 0, better than the constant, geometry within 1 pp, ≥ 3 seeds, both backbones), then a one-shot confirmation on the fresh cohort.

---

## 13. Sources and evidence provenance

### 13.1 Project files read (read-only)

- `AGENTS.md`; `V5_RECONNAISSANCE.md` (§1–4); `DepthModelMax_Research/README.md`; `paper/analysis/FINDINGS.md`; `reports/v5_recovery/FINDINGS.md` (excerpt); `benchmarks/consolidated/accuracy.csv` (frontier rows).
- Campaign: `CURRENT_STATE.md`, `NEXT_EXPERIMENTS.md`, `RESEARCH_JOURNAL.md`, `V6_DEVELOPMENT_REPORT.md` (§A–C, E, G–P), `V6_GENERALIZATION_REPORT.md` (complete; `session_reports/session_2.md` is a byte-identical copy), `V6_PHYSICAL_EVIDENCE_REPORT.md` (complete), `V6_REPRESENTATION_LEARNING_REPORT.md` (complete), `session_reports/session_1.md`.
- `independent_theory_review/V6_THEORETICAL_REVIEW.md` (§1–5, 7), its `data/r04_av2_camera_slot.csv` and `r01_crop_pairs_vitb_V604noaug_{U,K}.csv`.
- `metric_evidence_review/METRIC_EVIDENCE_REPORT.md` (§2), `data/a01_*`, `a02_camera_ceiling.csv`.
- `session5/{RULES,PREREGISTRATION}.md`, `session5/quarantine_locked_partition/README.md`, `session5/tables/av2_geometry_validation.json`, session-5 logs. Session 5 had no Phase-2 output at review time.
- Source: `depthModelMax/v6/cachedata.py` (oracle definitions), `s2cohort.py` (cache loader), `mv/geometry.py` (cross-view geometry), `rep/` (trainer structure).
- `download_ledger.json` (totals only): 20,857,094,025 B used, 9,142,905,975 B remaining at review time.

### 13.2 New re-analyses (all CPU; train/dev only; GT used only as the oracle target)

| ID | Inputs | Output |
|---|---|---|
| R1 | `pa_eval_ensemble/per_view.jsonl` (2,816 views; 5 adequate families) | Nested variance shares of *y\** |
| R2 | Same; scene-cluster bootstrap (400 resamples) | ICC(1); cross-model correlations; within-scene deviation correlations |
| R3 | Session-2 caches `cache/{A.vitl,foundationgeo}/*.npz` (`gt`, `logD_u`, `logD_k`; identical pixels verified) | Exact AbsRel under consensus / LOO / per-view-oracle corrections |
| R4 | R3 caches plus the `scalars` JSON (predicted log-depth quantiles and sd) | Within-scene correlations with view statistics |
| R5 | R3 caches (AV2) | Depth-binned residuals after per-view median |
| R6 | `r01_crop_pairs_vitb_V604noaug_{U,K}.csv` | Crop self-ensemble RMS |
| Reconciliation | `per_view.jsonl` by bucket | AV2 slot η² by bucket |

### 13.3 Literature verified on 2026-12-18 (web search of primary pages)

| Work | Facts used |
|---|---|
| **MetricAnything**, arXiv 2601.22054 (ECCV 2026); project page and GitHub | ≈ 20 M image–depth pairs; 10,000+ camera models; sparse metric prompt teacher; prompt-free students (one fine-tuned from MoGe-2, 326 M); first clear metric scaling trend; ARKitScenes and SUN RGB-D among sources |
| **FoundationGeo**, arXiv 2607.11588 (ECCV 2026); abstract and HTML v3 | 10.2 M samples, 19 datasets; pixel scale field and ray-direction field; focal coverage as bottleneck; 23,700 Blender focal-diverse renders; 7-benchmark AbsRel 14.8 vs MoGe-2 15.7 |
| **Depth Anything 3**, arXiv 2511.10647 (ICLR 2026) | Teacher–student; teacher depth aligned to sparse GT by RANSAC scale/shift; metric model with canonical focal. The ablation "teacher supervision hurt the metric model" comes from a third-party summary and was **not verified** in the primary table |
| **Depth Pro 2**, arXiv 2611.26603 | Trained on 1–32-frame clips mixing image, video and multi-view; multi-view self-consistency loss using ground-truth poses |
| **DIMED**, "What the Averages Hide", arXiv 2611.20518 | 12 models; ≈ 79 % of failures are scale-only; failures shared and content-dependent; TUM poster scenes underestimated 1.8–2.3×; intrinsics and larger models reduce but do not remove failures |
| **Scale4D** (Meta, 2026-11-25, project PDF) | Per-clip rescaling of metric supervision by median ratio to frozen DA3 metric depth; filtering of inconsistent clips; camera-asymmetric self-training |
| StableDepth (ICCV 2025); SD-SSMDE (CVPR 2022); Guizilini et al. (CoRL 2019); Wang et al. (ICCV 2021); GasMono (ICCV 2023); Distill Any Depth (CVPR 2026) | Scale-consistent and scene-consistent pseudo-labels; velocity/LiDAR semi-supervision; pseudo-label noise suppression |

### 13.4 Relied on earlier verification (theory review §5.1, 2026-12-17; not re-checked here)

MoGe-2, MoGe-3, UniDepth/UniDepthV2, Metric3D, ZeroDepth, DMD, CAM-Convs, Depth Any Camera, GeoCalib, Perspective Fields, WildCamera, IntriAdapt, Hoiem et al., Single View Metrology in the Wild, Torralba & Oliva, van Dijk & de Croon, Kinoshita & Nishino, GVDepth, Metric from Human, RSA, TR2M, "Language as Prior, Vision as Calibration", UniMetric, MAGE, ScaleDepth, MiDaS, anchor regression / IRM / V-REx / GroupDRO / DomainBed, RA-Depth, Sarbolandi et al., FounRef.

### 13.5 Unknown or not measured

- Committee members' training-set overlap with every evaluation family.
- VIO/INS pose-scale accuracy of candidate sources.
- GPU throughput and prices (the estimates in §10–§11 are assumptions).
- Licences of UniDepthV2/UniK3D and of the MetricAnything weights.
- Realistic (non-emulated) consensus-label quality (E0).
- Every student result.
- Session 5 Phase-2 outcomes.

---

## Appendix A. Re-analysis code (reproducible; run with the shared environment; read-only)

```python
# source /Users/Shared/Code/Globals/globalEnv/bin/activate ; python -  (from the campaign directory)
import json, numpy as np, re
rows = [json.loads(l) for l in open('metric_evidence_review/pilots/runs/pa_eval_ensemble/per_view.jsonl')]
assert {r['bucket'] for r in rows} <= {'train', 'dev'}
fam = np.array([r['family'] for r in rows]); grp = np.array([r['gkey'] for r in rows])
Y = lambda k: np.array([r['ystar'][k] for r in rows])      # k in L_solver, FG_solver, E0_solver, *_known_ORACLE
ADEQ = ['arkit_ipad', 'av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense']

def shares(y, f, g):                                        # R1: family / scene|family / view shares
    m = lambda lab: np.array([y[lab == x].mean() for x in lab])
    yf, yg, t = m(f), m(g), np.var(y)
    return np.var(yf) / t, np.mean((yg - yf) ** 2) / t, np.mean((y - yg) ** 2) / t

def icc1(y, g):                                             # R2: one-way ANOVA ICC(1)
    gs = sorted(set(g)); k, N = len(gs), len(y); ns = np.array([np.sum(g == x) for x in gs])
    mu = np.array([y[g == x].mean() for x in gs])
    msb = np.sum(ns * (mu - y.mean()) ** 2) / (k - 1)
    msw = sum(np.sum((y[g == x] - y[g == x].mean()) ** 2) for x in gs) / (N - k)
    n0 = (N - np.sum(ns ** 2) / N) / (k - 1); sa = (msb - msw) / n0
    return sa / (sa + msw)

m = np.isin(fam, ADEQ)
print(shares(Y('E0_solver')[m], fam[m], grp[m]))            # -> (0.08, 0.23, 0.70)
a = fam == 'arkit_ipad'; print(icc1(Y('E0_solver')[a], grp[a]))   # -> 0.21
```

```python
# R3: exact AbsRel at cached pixels under scene-consensus scale (perfect-alignment emulation)
# from DepthModelMax_Research/: caches .scratch/v6_development_20261216/cache/{A.vitl,foundationgeo}/<view_id>.npz
def wmed_log(logD, gt):                                     # y* = log weighted median of g/p, weights p/g (cachedata.oracle_log_scale)
    p = np.exp(logD); ok = np.isfinite(gt) & np.isfinite(p); r, w = gt[ok] / p[ok], p[ok] / gt[ok]
    o = np.argsort(r); c = np.cumsum(w[o]); return np.log(r[o][np.searchsorted(c, 0.5 * c[-1])])
def absrel(logD, gt, y):
    p = np.exp(logD + y); ok = np.isfinite(gt) & np.isfinite(p); return np.mean(np.abs(p[ok] - gt[ok]) / gt[ok])
# ensemble logD = (logD_ViT-L + logD_FG)/2 on identical pixels; y*_v per view; consensus c_g = mean_{v in g} y*_v;
# corrected view: absrel(logD, gt, y*_v - c_g)  (residual error = scene mean);  LOO: c = mean over the other views
```

