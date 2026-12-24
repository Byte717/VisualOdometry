# V6 — Session 4: Metric Representation Learning

Campaign `v6_development_20261216`, session 4 (2026-12-17 18:40 → 2026-12-18 08:40, Apple M-series, 32 GiB, MPS fp32). Owner authorisation: bounded local training, extended overnight window; no downloads (`download_ledger.json` records `downloaded_bytes_total` = 17,281,869,330 B, remaining 12,718,130,670 B; the file is unmodified since 2026-12-17 17:51 and nothing was added this session), no paid compute, shared environment unchanged, nothing pushed. Code: `depthModelMax/v6/rep/` (additive; V2–V5 and V6 sessions 1–3 untouched; local commits e37b46e…c8a3558; 16 tests pass). Records: `session4/` (RULES, PREREGISTRATION with 4 dated addenda, journal, 40 run directories, `results.csv`, tables, figures, checkpoints manifest). Experiment ids: `S1*` screening, `S1o` offset-robust, `S1x` within-SUN, `S1i` in-distribution, `S1s` seeds, `S2*` camera-aware, `S3i` LOFO-5, `S3l` LODO, `S4` scaling.

## A. Executive summary

1. **Result: adapting the spatial representation did not produce transferable metric information on this cohort. The two candidates carried through the full five-family gate (T3, T3o) both fail the pre-registered development gate G, and no variant met the pre-registered "promising" rule in screening.** The gate was not modified.
2. **Held-out camera families (LOFO-5, unknown intrinsics U, aggregate change in AbsRel vs the unmodified ViT-B foundation T0; 150 steps, seed 0):** LoRA-on-last-4-blocks + dense metric decoder (**T3**) **+8.3 %** [+4.3, +12.5] (worse than T0; model vs constant +12.6 %); the same with family-centred supervision (**T3o**, the best-behaved) **−3.9 %** [−6.2, −1.3], i.e. statistically **equal to the train-fold constant calibration (−3.8 %)** and to the best deployable session-2 head (−4.2 %), against T1 (previous pooled head) +10.1 % and the untrained ViT-L + FoundationGeo ensemble **−25.7 %** (composite AbsRel 0.0959 vs 0.1292). Known intrinsics K: T3 +16.3 %, T3o +4.3 % (constant +0.8 %). Worst family: ARKitScenes (+74 % T3, +19 % T3o); 3 of 5 families improve for T3o (criterion needs ≥ 70 %).
3. **Screening on two folds (ARKit, AV2), nine architectures/variants:** unknown-camera change on held-out ARKit +18 % … +118 % for every variant (T2 +110 %, T2b +115 %, T3 +78 %, T3u +74 %, T2o +46 %, T3o +18 % [3 seeds +16.0 ± 3.5], camera-aware T4 +118 %, T4o +48 %, T5o +35 %); on held-out AV2 −5 % … +31 % (T3o −3.6 ± 1.8 % over 3 seeds; T3u/T3 ≈ 0).
4. **What the representation learned is a dataset/scene-type lookup, not a transferable scale cue.** On ARKit, where the oracle log-scale of the foundation is +0.008, the adapted models applied +0.05 … +0.19; within-ARKit correlation of applied correction with the oracle is 0.12–0.21 (U) and negative for K; removing the family-mean correction leaves the image-level residual harmful (−0.0 … +24 %). In AV2 and kv2 the within-family correlation is higher (0.37–0.56); on AV2, if the family intercept were known the image-level residual would help by ≈ 4–6 % (≈ 0 on kv2) — but the intercept is exactly what does not transfer.
5. **Ordinary domain fine-tuning vs metric representation.** Trained on all families and evaluated on dev, T3/T2 improve U by **−13.2 % / −12.9 %** (full-map AbsRel −17 % / −16 %, relative geometry unchanged: scalar-aligned +0.1 %, affine-aligned −2.1 %). Architecture makes no difference in-distribution (T2 ≈ T3). Under LOFO the same recipe loses most of it (§4.5: kv2 −34 % → −21 %; kv1 −8 % → +14 %; ARKit +7 % → +77 %). What survives (kv2, realsense) is consistent with a sensor-level offset shared across SUN sensors (hypothesis, consistent with sessions 2–3; not separately tested).
6. **Geometry.** In-distribution geometry is preserved. On held-out families the adapted models degrade relative geometry on ARKit (full-map scalar-aligned AbsRel +12.9 % T3, +12.5 % T3o, 12 dev views; sampled-pixel oracle-scalar-aligned +10 % at 150 steps, +25 % after 600 steps) and **camera-aware point-map supervision roughly doubles that degradation** (T4/T4o/T5o: sampled-pixel scalar-aligned +18…+22 % on ARKit; depth-channel drift 5× larger) without improving U generalisation.
7. **Learning dynamics (600-step T3o, ARKit fold).** Fit-family gain saturates by step 300–500 (−16 %), the worst fit family keeps degrading (+9 → +16 %), the held-out ARKit result does not move (+16.4 % vs 16.0 ± 3.5 % at 150 steps) and its K and geometry get worse: more training does not close the gap.
8. **Blocker attribution (§5).** Supervision quality (dataset/label offsets) is a major contributor — family-centring moves LOFO-5 from +8.3 % to −3.9 % and ARKit from +78 % to +18 % — but not the whole story; data diversity (4–8 training families; within-SUN sensor holdouts also fail to show a significant gain) and an unresolved identifiability limit explain the rest. It is **not** architecture (all adaptation depths behave alike), **not** training length (S4), and **not** low power for the effects that matter (failures are +18…+118 %, seed SD 2–3.5 pp), although power is insufficient to detect a true −3 % effect.
9. **Recommendation: do not run a larger GPU pilot of this mechanism; do not escalate to ViT-L/FoundationGeo; do not extend local training.** A GPU pilot would only be scientifically justified after the data blockers change (§6). No candidate meets the criterion "positive held-out evidence" that the owner set for larger-model transfer.

**What was and was not done against the owner's ladder.** Screening (150 steps), preliminary accuracy (LOFO-5 at 150 steps, one 600-step run) were executed; 2,000–10,000-step runs were **not** run because the pre-registered rules found nothing promising and the 600-step run showed saturation without held-out benefit (the compute window was not filled; the last supervisor job ended 06:41). Items not done: ViT-L/FoundationGeo transfer (not justified), G (pose-based cross-view supervision: no poses retained, re-fetching AV2 poses is a download), LOFO-5 for T2b/T3u/T4 arms (screened on two folds only), seeds for arms other than T3o, synthetic rendering with controlled intrinsics (§4.9).


## 1. Question, data, protocol

**Hypothesis (owner, session 4).** Metric generalisation requires adapting the *spatial representations inside* the pretrained depth model, not correcting its finished predictions. **Operational test.** If true, a model whose metric channel is trained on dense features (and optionally whose encoder is adapted under geometry-preserving regularisation) should reduce unknown-camera and known-camera AbsRel on **held-out camera families** relative to (i) the unmodified foundation T0, (ii) a train-fold constant calibration, (iii) the session-1/2 pooled-feature head T1, with relative geometry preserved. Ordinary domain-specific fine-tuning (in-distribution gain) must be reported separately.

**Data (no downloads this session; ledger 17,281,869,330 B unchanged).** The V6 cohort of sessions 1–2: AV2 ring cameras (LiDAR), SUN RGB-D (Kinect v1/v2, RealSense, Xtion), ARKitScenes (iPad, FARO mesh), TUM RGB-D (Kinect v1 ×2, Xtion), partition rule `v6split1` (scene-group hash). **Only train and dev buckets were read** (`rep/views.py::load_records` raises for `confirm`/`final`; unit-tested). All of these datasets were examined repeatedly in sessions 1–3; **nothing here is independent confirmation.**

**Units and folds.** Physical camera families (`av2_ring`, `sun_kv1`, `sun_kv2`, `sun_realsense`, `sun_xtion`, `arkit_ipad`, `tum_fr1/2/3`); adequately sampled = ≥ 20 scene groups (five families: arkit_ipad 223, av2_ring 66, sun_kv1 137, sun_kv2 94, sun_realsense 22; the other four are *unresolved* and excluded from every aggregate). **LOFO:** fit on the train-bucket views of all other families (scene groups disjoint, asserted in code), evaluate on all train+dev views of the held-out family. **LODO** analogous for datasets. Fit sets: 841–1,548 views (after withholding 15 % of fit scene groups for monitoring), 150-step budget.

**Metrics (identical to sessions 2–3).** View-level pixel AbsRel at the 2,048 cached GT pixels of each view (same pixels as the T0 cache; T0 reproduced bit-exactly by the identity-initialised model, §3), raw (no alignment), common protocol (short side 384, 1,800 tokens, MPS fp32). **U** = unknown intrinsics (solver focal and shift), **K** = true intrinsics supplied. Relative change r_f = AbsRel_model/AbsRel_T0 − 1 per family, family aggregate = geometric mean of (1+r_f) over adequately sampled families, scene-group cluster bootstrap (paired) for 95 % intervals. Additional measurements: scalar-oracle-aligned AbsRel and scale-invariant relative-geometry error (sampled pixels, per run), full valid-GT-pixel maps with scalar- and affine-aligned AbsRel, mean log depth ratio, δ1 and AbsRel>1 maps (≤ 12 dev views per held-out family), catastrophic-view rates, applied-vs-oracle correction diagnostics.

**Controls on identical views.** T0; **T1** = session-2 LOFO ERM head (3-seed-mean log-scale correction; `V6S2-07base_family_A.vitb_{U,K}`); **constant** = fold-specific train constant minimising pixel AbsRel (recomputed); untrained **ViT-L**, **FoundationGeo**, and their geometric-mean ensemble (`session4/tables/controls_lofo.json`).

**The development gate G** is that of `session2/PREREGISTRATION.md`, unchanged: (1) ≥ 70 % of adequate families improve; (2) none regress > +5 % (point); (3) aggregate ≤ −10 % with CI excluding 0; (4) better than constant (CI); (5) full-map geometry and catastrophic rates not worse by > 1 pp; (6) ≥ 3 seeds; (7) holds for ViT-L and FoundationGeo. Criteria 6–7 were only to be run for candidates passing 1–5 (none did).

**Budget actually used.** Pre-registration (`PREREGISTRATION.md`, 4 addenda, each dated and disclosing what had been seen) fixed the recipe and stage rules before results; the optimizer settings were never tuned. Every run is one seed unless stated; screening runs evaluate a fixed 200-view subset of the held-out family (identical across arms).


## 2. Architecture and mathematical formulation

### 2.1 The foundation and where metric information enters (observed from the code, `moge/model/v2.py`)
MoGe-2 ViT-B (`A.vitb`, 104.7 M parameters; sha256 `16b8110e…`) maps an image to an **affine-invariant point map** p(u) = (x(u), y(u), z(u)) (z = exp of a head output), a mask m(u), and a **single global metric scale** s = exp(MLP(cls)) read from the DINOv2 class token. Metric depth is assembled outside the network by a non-differentiable solver: with the solved focal f and z-shift t, D(u) = (z(u)+t)·s. In the **unknown-camera regime (U)** the solver estimates (f, t) from the point map; in the **known-camera regime (K)** f is fixed by the supplied intrinsics and only t is solved. Hence the foundation's *only* metric channel is one scalar per image computed from one token: precisely the kind of global quantity the session-1 head corrected after the fact.

### 2.2 What was added (all identity-initialised; `depthModelMax/v6/rep/model.py`)

```
image (3,H,W) ─► DINOv2-B encoder (12 blocks; tapped at blocks 5, 11) ─► patch tokens ─┐        class token ─► scale_head(MLP) ─► log s_cls
                   │  T3: LoRA r=8 on qkv/proj/fc1/fc2 of blocks 8-11   (+393 k)       │                                        │
                   │  T3u: blocks 10-11 fully trainable (14.2 M, lr 2e-5)              ▼                                        │
                   │                                                      neck (ConvStack): levels 0..4                          │
                   │                                                      768@1x  256@2x  128@4x  64@8x  32@16x  (+uv channels)  │
                   │                              T2b: zero-init residual adapters on levels 0-2 (+103 k) ──────────────────────┐ │
                   │                                                                                                           ▼ │
                   │         ┌───────────── dense metric decoder (152 k, zero-init outputs) ◄── levels 0,1,2                     │
                   │         │   proj 1x1 -> 64 ch, fuse at 2x resolution, residual 3x3 block,                                    │
                   │         │   local head 1x1 -> l_U(u), l_K(u)   (bounded 0.35·tanh, spatial mean removed)                      │
                   │         │   global head on pooled features -> g_U, g_K (bounded 0.7·tanh)       [T5: + focal head, aux only] │
                   │         ▼                                                                                                    │
                   │   points_head / mask_head (frozen)  ◄── (adapted) neck ──► p(u), m(u) ──► MoGe LM solver (f, t; detached) ──┘
                   ▼
        D_r(u) = (z(u) + t_r) · exp(log s_cls + g_r) · exp(l_r(u)),     r ∈ {U, K}      (g = l = 0 ⇒ the foundation exactly)
```
The regime r selects one of two decoder outputs; **no camera number and no regime flag is an input** (an earlier shared-output version was an error, Appendix A item 1). Because l_r(u) has zero spatial mean, g_r carries the global metric correction and l_r(u) only *relative metric structure*; a global positive scale preserves all pixel-pair depth ratios exactly (verified 2.6e-7 in session 2).

Trainable parameters (measured, `config.json`): **T2** 152,452 (decoder). **T2b** 255,172 (decoder + 102,720 neck adapters). **T3** 545,668 (decoder 152,452 + LoRA A 172,032 + B 221,184). **T3u** 14,331,268 (decoder + 14,178,816 encoder-block parameters). **T5** adds 4,225 (focal head; 549,893). The foundation keeps 104,743,592 frozen parameters (14.2 M of them trainable only in T3u). For comparison the session-1 pooled head has ≈ 0.24 M parameters and consumes only [cls, mean-token, 22 scalar statistics].

### 2.3 Objectives (`rep/losses.py`; natural logs; N = 4,096 random valid GT pixels per view; both regimes solved and averaged)
With e_i = log D_i − log g_i (g_i the ground-truth planar depth):

| term | definition | purpose |
|---|---|---|
| L_metric | (1/N) Σ min(\|e_i\|, 2) | direct metric supervision (log-L1; AbsRel-aligned, outlier-robust) |
| L_rel | sqrt( mean e² − (mean e)² + 1e-6 ) | relative structure: error left after the best global scale; equals the RMS of pixel-pair log-ratio errors / √2 (Eigen et al. scale-invariant log loss) |
| L_distill | mean over neck levels 0-2 of ‖n−n^T‖²/‖n^T‖² + (1 − cos(cls, cls^T)) | geometry preservation: teacher = adapters off / frozen copy |
| L_loc | mean l² | the spatial field is a perturbation |
| L_pts (T4) | (1/N) Σ ‖s·p_i + τ·e_z − P_i‖ / z_i, P_i = z_i·(uv_i/f_true, 1) | **camera-aware**: GT intrinsics enter the loss; (s, τ) per-view closed-form scale/z-shift, no gradient (MoGe's affine-invariant point loss) |
| L_cons (T4) | (1/M) Σ \|log D_crop(u) − log D_full(u)\| at identical physical pixels of an original and a random crop (same camera centre, different intrinsics) | valid cross-view consistency (pose-free) |
| L_cam (T5) | \|log f̂ − log f_true\| | joint camera supervision (auxiliary head; never used for depth) |

Total: L = L_metric + 0.5 L_rel + 0.1 L_loc + 1.0 L_distill [+ 1.0 L_pts + 0.5 L_cons] [+ 0.5 L_cam]. **Family-centred supervision (`o` arms)** replaces log D_i by log D_i + b_f in L_metric only, with b_f the fit-family mean of the oracle log-scale of T0 (constants computed from the *fit* families; deployment uses no b_f), i.e. the decoder is trained on within-family deviations only (a fixed-effects design; theory review §6E).

Established formulations these follow (not claimed as novel): scale-invariant log loss (Eigen 2014), MoGe's affine-invariant point-map loss with a closed-form scale/shift, canonical-camera/known-focal thinking of Metric3D (the K regime and L_cons), UniDepthV2's explicit camera pathway (L_pts, L_cam, here weaker: supervision only), LoRA (Hu 2021), feature distillation for catastrophic-forgetting control. The idea tested — adapting *spatial* representations so the metric channel reads dense features instead of one token — is the premise of those methods, not a new claim.

### 2.4 Optimisation (declared before running; not tuned)
AdamW (wd 0.01); lr 1e-3 (decoder/adapters), 3e-4 (LoRA), 2e-5 (unfrozen blocks); 10-step warm-up then cosine to 10 %; grad-clip 1.0; **8 views per optimizer step** (4 original+crop pairs for L_cons arms: the same number of forward passes); family-balanced → group-balanced → uniform view sampling; fp32 on MPS; activation checkpointing in arms with point-map gradients. One optimizer step = 8 images processed (T4: 4 pairs = 8 images). A 150-step run therefore processes 1,200 images (≈ one epoch of a ~1,250-view fit set).


## 3. Implementation verification and measured cost

**Numerical correctness (before any training).**
- *Identity at initialisation:* the T3 model (decoder + LoRA, outputs zero-initialised) reproduces the cached T0 log-depths **bit-exactly** (max |ΔlogD| = 0.0 on 24 random views, U and K, identical NaN patterns) through the full image→solver→GT-grid path; also verified on the real weights for T2, T2b, T3 and the base `MoGeModel.forward` (points, mask and metric scale differences 0.0).
- *Adapters off = frozen teacher:* class token with LoRA disabled equals the unmodified encoder (1e-5); zero-init decoder outputs g = l = 0 exactly (unit tests).
- *Gradients:* at the LoRA identity point only B receives gradient (A's gradient is exactly 0, as theory requires); decoder and LoRA-B receive non-zero gradients in a real forward/backward, and every frozen parameter has `requires_grad=False` (integration test on the real model). Border-clamped bilinear sampler equals `F.interpolate(align_corners=False)` at pixel centres (1.2e-7). Point-map loss is 0 for an exact affine copy and > 0.05 for a wrong true focal (camera-awareness test).
- *Resumability:* checkpoint round-trip tested (unit test); the SIGTERM → checkpoint-and-exit path was exercised once (the aborted 76-step run); evaluation-only reloads of `final.pt` (`init_from`, fit-partition id verified) were used 4 times. **A mid-training resume from `last.pt` was implemented but never exercised in anger** (no run was interrupted).
- 16 unit/integration tests (`depthModelMax/v6/rep/tests`) pass; sessions 1–3 test suites untouched. **Not tested:** CPU-vs-MPS numerical parity of *training* (only MPS fp32 was used for training; inference parity for the foundation was established in session 1); bf16.

**Measured throughput and memory (MPS fp32, 384×512-class inputs, 1,800 tokens, 8 images per optimizer step).** See Appendix T7 for every run. Summary: T2 2.6 s/step (2.5 img/s end-to-end incl. data loading and monitors), 2.1 GB MPS; T2b 4.7 s, 3.2 GB; T3/T3o 5.9 s (1.2 img/s), 4.3 GB; T3u 5.3 s, 4.7 GB; T4/T4o/T5o (point-map gradients through the frozen heads, activation checkpointing, crop pairs) 7.3 s (≈ 1.0 img/s), 8.9–9.9 GB; process RSS ≤ 1.9 GB. **Back-propagation through the whole MoGe-2 ViT-B is practical locally; there is no memory or speed blocker at this scale.** System health over 371 samples: free memory ≥ 43 %, swap constant at the pre-existing 1.2 GB (no growth), `pmset` CPU_Speed_Limit 100 throughout (no thermal warning recorded; no cool-down was triggered), 0 non-finite gradient/loss events in 40 runs.

**Gradient statistics (medians over steps, pre-clip; Appendix T7).** Total gradient norm median 0.55–0.85 for T2/T3/T3o (clip threshold 1.0; single-step spikes up to ≈ 9 were seen early in the first, aborted run), decoder ≈ 0.46–0.85, LoRA-B 0.23–0.26 (A ≈ 10× smaller, as expected at the identity point), full-unfreeze T3u 2.7–3.0 (encoder blocks dominate; clipped), camera-aware arms 0.9–1.7. Update ratios ‖Δθ‖/‖θ‖ per optimizer step: decoder ≈ 3e-3, LoRA-A 2e-3, LoRA-B 1.5–2.8e-2, unfrozen encoder blocks 2e-5, neck adapters 7e-3: the pretrained weights move very little.

**Computation actually used.** 40 completed training/evaluation runs (0 failures, 0 unsafe stops): training wall-clock **10.1 h**, held-out inference 1.2 h (+ monitors, full-map and analysis passes); supervisor window 19:06 → 06:41. Number of images processed per run = 8 × optimizer steps (1,200 for 150-step runs, 4,800 for the 600-step run); effective batch 8 images, one optimizer update per step (in `summary.json`/Appendix T7: images, updates and batch are recorded separately).


## 4. Results

All changes are relative to T0 (ViT-B foundation, raw) on identical views and pixels; "U/K" as defined in §1; intervals are paired scene-group cluster bootstraps (300–1,000 resamples). Single seed unless stated. **Everything here is development evidence on repeatedly examined data.**

### 4.1 Controls on the five adequately sampled LOFO families (U; same views)
| family | groups | T0 AbsRel (U) | const | T1 (session 2) | ViT-L | FoundationGeo | ViT-L+FG ensemble | ensemble AbsRel (U) |
|---|---|---|---|---|---|---|---|---|
| arkit_ipad | 223 | 0.1065 | +7.0% | +75.0% | -31.9% | +22.9% | -18.6% | 0.0867 |
| av2_ring | 66 | 0.1569 | +1.8% | +0.5% | -5.6% | -22.3% | -25.5% | 0.1169 |
| sun_kv1 | 137 | 0.1224 | -2.0% | +4.5% | -11.7% | -10.4% | -16.8% | 0.1019 |
| sun_kv2 | 94 | 0.1122 | -14.5% | -11.1% | -29.4% | -32.7% | -35.3% | 0.0725 |
| sun_realsense | 22 | 0.1566 | -9.9% | -1.1% | -27.6% | -26.2% | -30.8% | 0.1084 |
| **aggregate (geo-mean)** | | composite 0.1292 | -3.8% | +10.1% | -21.9% | -15.7% | -25.7% | composite 0.0959 |

Known intrinsics (K) aggregate vs T0: constant +0.8%, T1 +16.9%, ViT-L -20.7%, FoundationGeo -8.8%, ensemble -21.4% (composite AbsRel T0 0.1035 → ensemble 0.0814). Controls recomputed from caches (`src/controls.py`); they reproduce the session-2 composites (T0 ViT-B 0.1292, ensemble 0.0959).

### 4.2 Screening on two held-out folds (A: frozen encoder + dense decoder T2; B: + neck adapters T2b; C: LoRA T3; D: partial unfreeze T3u; offset-robust T2o/T3o; E/F: camera-aware T4, T4o, T5o)
| run | arm | fold | U | 95% CI (U) | K | aligned AbsRel (U) | SI-geometry (U) | const (U) | T1 (U) | mean applied corr (U) | oracle y* | corr(applied,y*) | U with family-mean correction removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_T2_lofo_arkit_ipad_s0 | T2 | arkit_ipad | +109.5% | [+88%, +133%] | +65.8% | +10.7% | +6.6% | +6.1% | +77.0% | +0.186 | +0.008 | 0.12 | +7.0% |
| S1_T2_lofo_av2_ring_s0 | T2 | av2_ring | +30.8% | [+22%, +41%] | +50.0% | +3.5% | -0.6% | +2.4% | +1.0% | +0.111 | +0.009 | 0.43 | +2.5% |
| S1_T2b_lofo_arkit_ipad_s0 | T2b | arkit_ipad | +115.1% | [+93%, +139%] | +61.9% | +10.5% | +6.3% | +6.1% | +77.0% | +0.190 | +0.008 | 0.14 | +8.4% |
| S1_T2b_lofo_av2_ring_s0 | T2b | av2_ring | +25.6% | [+17%, +35%] | +39.8% | +2.5% | -0.8% | +2.4% | +1.0% | +0.107 | +0.009 | 0.46 | -0.3% |
| S1_T3_lofo_arkit_ipad_s0 | T3 | arkit_ipad | +78.1% | [+61%, +98%] | +32.1% | +10.0% | +5.5% | +6.1% | +77.0% | +0.156 | +0.008 | 0.21 | -0.0% |
| S1_T3_lofo_av2_ring_s0 | T3 | av2_ring | +0.6% | [-4%, +5%] | +17.8% | +5.1% | -0.5% | +2.4% | +1.0% | +0.049 | +0.009 | 0.48 | -5.5% |
| S1_T3u_lofo_arkit_ipad_s0 | T3u | arkit_ipad | +74.5% | [+57%, +93%] | +37.3% | +6.5% | +3.5% | +6.1% | +77.0% | +0.152 | +0.008 | 0.15 | +6.9% |
| S1_T3u_lofo_av2_ring_s0 | T3u | av2_ring | -0.5% | [-3%, +3%] | +4.9% | +3.7% | -0.6% | +2.4% | +1.0% | +0.041 | +0.009 | 0.37 | -2.3% |
| S1o_T2o_lofo_arkit_ipad_s0 | T2o | arkit_ipad | +46.0% | [+32%, +62%] | +14.1% | +9.6% | +5.7% | +6.1% | +77.0% | +0.115 | +0.008 | 0.12 | +8.0% |
| S1o_T2o_lofo_av2_ring_s0 | T2o | av2_ring | +9.1% | [+2%, +16%] | +12.3% | +3.5% | -0.8% | +2.4% | +1.0% | -0.052 | +0.009 | 0.30 | +6.6% |
| S1o_T3o_lofo_arkit_ipad_s0 | T3o | arkit_ipad | +18.4% | [+9%, +28%] | +6.2% | +9.8% | +5.6% | +6.1% | +77.0% | +0.075 | +0.008 | 0.17 | +2.6% |
| S1o_T3o_lofo_av2_ring_s0 | T3o | av2_ring | -1.5% | [-4%, +1%] | -1.1% | +2.5% | -0.9% | +2.4% | +1.0% | -0.025 | +0.009 | 0.39 | -4.3% |
| S2_T4_lofo_arkit_ipad_s0 | T4 | arkit_ipad | +118.4% | [+96%, +143%] | +26.3% | +21.5% | +12.8% | +6.1% | +77.0% | +0.188 | +0.008 | -0.12 | +24.2% |
| S2_T4_lofo_av2_ring_s0 | T4 | av2_ring | +8.7% | [+5%, +13%] | +3.4% | +5.5% | -0.4% | +2.4% | +1.0% | -0.051 | +0.009 | 0.03 | +3.1% |
| S2b_T4o_lofo_arkit_ipad_s0 | T4o | arkit_ipad | +47.6% | [+32%, +64%] | +6.2% | +19.9% | +12.0% | +6.1% | +77.0% | +0.100 | +0.008 | -0.09 | +24.1% |
| S2b_T4o_lofo_av2_ring_s0 | T4o | av2_ring | +9.6% | [+6%, +14%] | +1.1% | +4.9% | -0.5% | +2.4% | +1.0% | -0.063 | +0.009 | 0.13 | -0.3% |
| S2c_T5o_lofo_arkit_ipad_s0 | T5o | arkit_ipad | +34.5% | [+22%, +47%] | +11.7% | +18.1% | +11.1% | +6.1% | +77.0% | +0.086 | +0.008 | -0.07 | +14.9% |
| S2c_T5o_lofo_av2_ring_s0 | T5o | av2_ring | +5.7% | [+3%, +9%] | +1.4% | +5.7% | -0.4% | +2.4% | +1.0% | -0.044 | +0.009 | 0.03 | +0.9% |
Reading: (i) every variant regresses on held-out ARKit by +18 % to +118 % (point estimate; the lower CI bound of every row is > 0), and all are worse than the constant (+6.1 %); (ii) adapting the encoder (T3, T3u) is no better than a frozen encoder with a dense decoder in-distribution (§4.5) and only moderately better held-out (ARKit +74…+78 % vs +110…+115 %); (iii) family-centred supervision is the only change that reduces the ARKit regression materially (T2 +110 → T2o +46; T3 +78 → T3o +18); (iv) camera-aware supervision makes held-out ARKit **worse** (T3o +18 → T4o +48 → T5o +35) and degrades aligned (geometry) error (+10 → +20 %); (v) on AV2 only T3o/T3u/T3 are statistically neutral. **Pre-registered consequence:** no arm is "promising" (needs U < 0, K ≤ +2 %, aligned ≤ +3 %, geometry ≤ +10 % on both folds), so the S3 rule (LOFO-5 for promising candidates) was not triggered; LOFO-5 was nevertheless run for T3 and T3o as an informational S3i (Addendum 3).

### 4.3 Seed reproducibility (T3o, three independent seeds, same data and subsets)
| fold | seed 0 | seed 1 | seed 2 | mean | SD |
|---|---|---|---|---|---|
| arkit_ipad U | +18.4% | +17.5% | +12.0% | +16.0% | 3.5 pp |
| arkit_ipad K | +6.2% | +9.4% | +4.3% | +6.6% | 2.5 pp |
| av2_ring U | -1.5% | -4.9% | -4.5% | -3.6% | 1.8 pp |
| av2_ring K | -1.1% | +1.8% | +1.4% | +0.7% | 1.5 pp |
Seed SD (2–3.5 pp) is small relative to the effects discussed; the ARKit regression and the small AV2 gain reproduce in every seed. (Only T3o was replicated; other arms are single-seed.)

### 4.4 Leave-one-family-out over the five adequate families (entire held-out families; 150 steps; seed 0) and gate G
Figure: `session4/figures/fig_lofo_per_family.png` (data `fig_lofo_per_family.json`).

![LOFO](session4/figures/fig_lofo_per_family.png)

| family | groups | T0 AbsRel (U) | model vs T0 (U) [95% CI] | const vs T0 | T1 vs T0 | model vs T0 (K) |
|---|---|---|---|---|---|---|
| arkit_ipad | 223 | 0.1065 | +73.7% [+63%, +85%] | +7.0% | +75.0% | +32.0% |
| av2_ring | 66 | 0.1569 | -0.7% [-3%, +1%] | +1.8% | +0.5% | +16.2% |
| sun_kv1 | 137 | 0.1224 | +19.1% [+5%, +33%] | -2.0% | +4.5% | +9.2% |
| sun_kv2 | 94 | 0.1122 | -22.7% [-32%, -14%] | -14.5% | -11.1% | +25.5% |
| sun_realsense | 22 | 0.1566 | -6.1% [-10%, -2%] | -9.9% | -1.1% | +1.2% |

**U**: aggregate vs T0 +8.3% [+4.3%, +12.5%]; constant -3.8%; T1 +10.1%; model vs constant +12.6% [+8.8%, +16.8%]; criteria c1=FAIL, c2=FAIL, c3=FAIL, c4=FAIL, c5=pass; **gate FAIL**

**K**: aggregate vs T0 +16.3% [+13.5%, +19.1%]; constant +0.8%; T1 +16.9%; model vs constant +15.4% [+12.7%, +18.1%]; criteria c1=FAIL, c2=FAIL, c3=FAIL, c4=FAIL, c5=pass; **gate FAIL**
| family | groups | T0 AbsRel (U) | model vs T0 (U) [95% CI] | const vs T0 | T1 vs T0 | model vs T0 (K) |
|---|---|---|---|---|---|---|
| arkit_ipad | 223 | 0.1065 | +19.1% [+13%, +25%] | +7.0% | +75.0% | +7.0% |
| av2_ring | 66 | 0.1569 | -3.1% [-4%, -2%] | +1.8% | +0.5% | -1.0% |
| sun_kv1 | 137 | 0.1224 | -7.8% [-12%, -3%] | -2.0% | +4.5% | +7.0% |
| sun_kv2 | 94 | 0.1122 | -32.1% [-35%, -28%] | -14.5% | -11.1% | +11.3% |
| sun_realsense | 22 | 0.1566 | +13.6% [+4%, +25%] | -9.9% | -1.1% | -2.2% |

**U**: aggregate vs T0 -3.9% [-6.2%, -1.3%]; constant -3.8%; T1 +10.1%; model vs constant -0.0% [-2.9%, +3.1%]; criteria c1=FAIL, c2=FAIL, c3=FAIL, c4=FAIL, c5=pass; **gate FAIL**

**K**: aggregate vs T0 +4.3% [+2.4%, +6.1%]; constant +0.8%; T1 +16.9%; model vs constant +3.5% [+1.7%, +5.2%]; criteria c1=FAIL, c2=FAIL, c3=FAIL, c4=FAIL, c5=pass; **gate FAIL**
Gate criteria 6 (≥ 3 seeds) and 7 (ViT-L and FoundationGeo) apply only to candidates passing 1–5 and were not run. Catastrophic views (AbsRel > 1) are rare for T0 (0.06 %) and unchanged by either arm (T3 0.09 %, T3o 0.05 %); no invalid predictions or solver failures occurred (0 in all 40 runs). Worst-family regression: ARKit (+73.7 % T3, +19.1 % T3o). Against the **untrained ViT-L + FoundationGeo ensemble** (−25.7 % U, −21.4 % K vs ViT-B; composite 0.0959 / 0.0814), no adapted ViT-B model is competitive (best −3.9 % U).

### 4.5 Ordinary domain fine-tuning versus transferable metric representation
In-distribution (train bucket of all families → dev bucket, 150 steps):
| arm | regime | per-family change vs T0 (dev) | aggregate over dev families with >=20 groups |
|---|---|---|---|
| T3 | U | ark +7%, av2 -4%, kv1 -8%, kv2 -34%, realsense -14%, xtion -21%, tum_fr1 -48%, tum_fr2 +3%, tum_fr3 -37% | -13.2% [-18.9%, -7.0%] |
| T3 | K | ark +7%, av2 -1%, kv1 +1%, kv2 -6%, realsense -5%, xtion -12%, tum_fr1 -58%, tum_fr2 +1%, tum_fr3 -26% | +0.6% [-3.6%, +5.6%] |
| T2 | U | ark +8%, av2 -1%, kv1 -8%, kv2 -33%, realsense -4%, xtion -17%, tum_fr1 -34%, tum_fr2 +1%, tum_fr3 -34% | -12.9% [-17.9%, -7.1%] |
| T2 | K | ark +5%, av2 +1%, kv1 +1%, kv2 -3%, realsense +4%, xtion -2%, tum_fr1 -49%, tum_fr2 +0%, tum_fr3 -18% | +1.0% [-2.3%, +4.9%] |
Direct comparison on the *same dev views* of each adequate family (in-distribution T3 vs the T3 LOFO model that never saw the family; `session4/tables/decomposition_indist_vs_lofo.json`):
| family | dev views | in-distribution T3 | LOFO T3 (family held out) | domain-specific part (in-dist − LOFO) |
|---|---|---|---|---|
| arkit_ipad | 237 | +7.2% | +76.9% | -69.7 pp |
| av2_ring | 384 | -3.9% | +1.2% | -5.2 pp |
| sun_kv1 | 31 | -7.9% | +14.2% | -22.1 pp |
| sun_kv2 | 97 | -33.8% | -20.7% | -13.1 pp |
| sun_realsense | 33 | -14.4% | -8.2% | -6.2 pp |
Interpretation: in-distribution gains are large for sensors where T0 is systematically biased and a learned positive offset is *correct* (SUN and TUM sensors: session-2 oracle log-scale +0.05…+0.12, TUM fr3 +0.45; kv2 −34 %, TUM units −37…−48 %, xtion −21 %) and nil for ARKit (+7 % even with ARKit in the fit set), where T0 is already calibrated (oracle +0.006). With the family held out, 61 % of the kv2 gain and 57 % of the realsense gain survive (consistent with a bias shared across SUN sensors — hypothesis, not separately tested), nothing survives for AV2/kv1/ARKit. The T2 (decoder on frozen features) and T3 (LoRA) in-distribution results coincide (−12.9 vs −13.2 %), so encoder adaptation adds no in-distribution or held-out *metric* capacity at this budget.

### 4.6 Controlled label consistency: within-SUN sensor holdouts and a dataset holdout
| run | held out | fit views | U [CI] | K |
|---|---|---|---|---|
| S1x_T2_lofosun_sun_kv1_s0 | sun_kv1 | 298 | +6.9% [-6%, +20%] | +2.6% |
| S1x_T2_lofosun_sun_kv2_s0 | sun_kv2 | 241 | -6.6% [-16%, +5%] | +91.5% |
| S1x_T3_lofosun_sun_kv1_s0 | sun_kv1 | 298 | +8.0% [-4%, +20%] | -1.3% |
| S1x_T3_lofosun_sun_kv2_s0 | sun_kv2 | 241 | +1.0% [-10%, +14%] | +99.7% |
| S3l_T3o_lodo_sunrgbd_s0 (U) | dataset sunrgbd | 1201 | sun_kv1 +1% (const -2%, 137 grp), sun_kv2 -26% (const -10%, 94 grp), sun_realsense +28% (const -7%, 22 grp), sun_xtion +4% (const -4%, 6 grp) ; adequate agg -1.4% [-5.9%, +3.0%] | |
| S3l_T3o_lodo_sunrgbd_s0 (K) | dataset sunrgbd | 1201 | sun_kv1 +3% (const +1%, 137 grp), sun_kv2 +5% (const +2%, 94 grp), sun_realsense +8% (const +2%, 22 grp), sun_xtion -8% (const -4%, 6 grp) ; adequate agg +5.4% [+4.0%, +6.9%] | |
With labelling style and capture pipeline held constant (fit on the other SUN RGB-D sensors only; 241–298 fit views) the held-out sensor results are not significantly better than T0 (kv2 −6.6 % T2 / +1.0 % T3; kv1 +6.9 / +8.0 %), and the known-camera regime regresses by +92 / +100 % on kv2 — the widest-field-of-view camera (69°; a focal extrapolation is a hypothesis, not tested here) — so consistent labelling alone does not make the mechanism transfer. Holding out all of SUN RGB-D (T3o, LODO) gives −1.4 % [−5.9, +3.0] over three adequate families, not better than the per-family constants (−1.8, −10, −6.8 %), with realsense +28 %. LODO for AV2/ARKit is identical to their LOFO folds (single-family datasets); TUM units are unresolved. LODO was not repeated for other arms (S5 rule not triggered).

### 4.7 What the adapted representation actually applies (diagnostic; ground truth used only to build y*, the AbsRel-optimal scalar of T0)
For each held-out view, a = median log ratio of the adapted depth to T0's (the correction actually applied) and y* the oracle. On ARKit: mean oracle y* = +0.008, mean applied +0.056 … +0.190 (T3o S4 / T2b); corr(a, y*) 0.12–0.21 (U) and −0.03…−0.08 (K) for the non-camera-aware arms, OLS slope of y* on a 0.2–0.3 (U). **The decoder is not reading metric scale from the image; it maps "close-range indoor scene" to a positive offset learned from SUN/TUM, which over-corrects ARKit** (the full table `T1` lists applied/oracle/corr per run; `results.csv` has the same columns for every run and regime). Removing the family-mean applied correction still leaves a harmful residual on ARKit (+0 … +24 %) and a helpful one on AV2 (−2 … −6 % for T3/T3o/T3u), consistent with session 2's finding that the information that does exist in the features is an intercept-contaminated, family-specific signal.

### 4.8 Geometry preservation (pretrained versus adapted representation)
| run | regime | AbsRel T0 -> model | scalar-aligned AbsRel | affine-aligned AbsRel | mean log depth ratio T0 -> model | maps with AbsRel>1 (T0 / model / n) |
|---|---|---|---|---|---|---|
| S1i_T2_indist_all_s0 | U | 0.1744 -> 0.1464 (-16.1%) | 0.0553 -> 0.0555 (+0.4%) | 0.0545 -> 0.0541 (-0.8%) | -0.102 -> -0.026 | 0 / 1 / 108 |
| S1i_T2_indist_all_s0 | K | 0.1486 -> 0.1360 (-8.5%) | 0.0548 -> 0.0541 (-1.3%) | 0.0545 -> 0.0537 (-1.5%) | -0.058 -> -0.020 | 0 / 0 / 108 |
| S1i_T3_indist_all_s0 | U | 0.1744 -> 0.1441 (-17.4%) | 0.0553 -> 0.0554 (+0.1%) | 0.0545 -> 0.0534 (-2.1%) | -0.102 -> -0.011 | 0 / 1 / 108 |
| S1i_T3_indist_all_s0 | K | 0.1486 -> 0.1304 (-12.3%) | 0.0548 -> 0.0534 (-2.6%) | 0.0545 -> 0.0533 (-2.2%) | -0.058 -> -0.010 | 0 / 0 / 108 |
| S3i_T3_lofo_arkit_ipad_s0 | U | 0.1276 -> 0.1633 (+27.9%) | 0.0193 -> 0.0218 (+12.9%) | 0.0167 -> 0.0184 (+9.9%) | -0.059 -> +0.101 | 0 / 0 / 12 |
| S3i_T3_lofo_arkit_ipad_s0 | K | 0.1230 -> 0.1300 (+5.7%) | 0.0185 -> 0.0219 (+18.1%) | 0.0167 -> 0.0183 (+9.2%) | -0.070 -> +0.015 | 0 / 0 / 12 |
| S3i_T3_lofo_av2_ring_s0 | U | 0.1239 -> 0.1320 (+6.5%) | 0.0928 -> 0.1023 (+10.2%) | 0.1189 -> 0.1182 (-0.5%) | -0.013 -> +0.022 | 0 / 0 / 12 |
| S3i_T3_lofo_av2_ring_s0 | K | 0.1200 -> 0.1463 (+21.9%) | 0.0961 -> 0.0996 (+3.7%) | 0.1189 -> 0.1176 (-1.0%) | +0.010 -> +0.065 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_kv1_s0 | U | 0.1277 -> 0.1415 (+10.8%) | 0.0522 -> 0.0524 (+0.2%) | 0.0461 -> 0.0457 (-0.8%) | -0.085 -> +0.026 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_kv1_s0 | K | 0.1042 -> 0.1175 (+12.8%) | 0.0491 -> 0.0496 (+1.0%) | 0.0461 -> 0.0457 (-0.8%) | -0.076 -> -0.037 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_kv2_s0 | U | 0.1125 -> 0.0794 (-29.4%) | 0.0369 -> 0.0371 (+0.8%) | 0.0353 -> 0.0364 (+3.3%) | -0.102 -> +0.041 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_kv2_s0 | K | 0.0766 -> 0.0997 (+30.0%) | 0.0391 -> 0.0391 (-0.0%) | 0.0353 -> 0.0367 (+4.1%) | -0.040 -> -0.092 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_realsense_s0 | U | 0.1836 -> 0.1763 (-4.0%) | 0.0566 -> 0.0570 (+0.6%) | 0.0501 -> 0.0514 (+2.7%) | -0.137 -> -0.147 | 0 / 0 / 12 |
| S3i_T3_lofo_sun_realsense_s0 | K | 0.1500 -> 0.1371 (-8.6%) | 0.0551 -> 0.0552 (+0.3%) | 0.0501 -> 0.0513 (+2.6%) | -0.144 -> -0.131 | 0 / 0 / 12 |
| S3i_T3o_lofo_arkit_ipad_s0 | U | 0.1276 -> 0.1476 (+15.6%) | 0.0193 -> 0.0218 (+12.5%) | 0.0167 -> 0.0182 (+9.1%) | -0.059 -> +0.028 | 0 / 0 / 12 |
| S3i_T3o_lofo_arkit_ipad_s0 | K | 0.1230 -> 0.1276 (+3.8%) | 0.0185 -> 0.0219 (+17.9%) | 0.0167 -> 0.0181 (+8.5%) | -0.070 -> -0.040 | 0 / 0 / 12 |
| S3i_T3o_lofo_av2_ring_s0 | U | 0.1239 -> 0.1237 (-0.1%) | 0.0928 -> 0.0988 (+6.4%) | 0.1189 -> 0.1173 (-1.3%) | -0.013 -> -0.049 | 0 / 0 / 12 |
| S3i_T3o_lofo_av2_ring_s0 | K | 0.1200 -> 0.1189 (-0.9%) | 0.0961 -> 0.0997 (+3.8%) | 0.1189 -> 0.1176 (-1.0%) | +0.010 -> -0.013 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_kv1_s0 | U | 0.1277 -> 0.1251 (-2.0%) | 0.0522 -> 0.0521 (-0.2%) | 0.0461 -> 0.0455 (-1.3%) | -0.085 -> -0.069 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_kv1_s0 | K | 0.1042 -> 0.1092 (+4.8%) | 0.0491 -> 0.0494 (+0.5%) | 0.0461 -> 0.0452 (-1.9%) | -0.076 -> -0.032 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_kv2_s0 | U | 0.1125 -> 0.0783 (-30.4%) | 0.0369 -> 0.0376 (+1.9%) | 0.0353 -> 0.0365 (+3.5%) | -0.102 -> -0.039 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_kv2_s0 | K | 0.0766 -> 0.0850 (+11.0%) | 0.0391 -> 0.0389 (-0.3%) | 0.0353 -> 0.0364 (+3.3%) | -0.040 -> -0.070 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_realsense_s0 | U | 0.1836 -> 0.2046 (+11.4%) | 0.0566 -> 0.0570 (+0.7%) | 0.0501 -> 0.0509 (+1.8%) | -0.137 -> -0.197 | 0 / 0 / 12 |
| S3i_T3o_lofo_sun_realsense_s0 | K | 0.1500 -> 0.1394 (-7.1%) | 0.0551 -> 0.0560 (+1.6%) | 0.0501 -> 0.0516 (+3.0%) | -0.144 -> -0.133 | 0 / 0 / 12 |
| S3l_T3o_lodo_sunrgbd_s0 | U | 0.1338 -> 0.1337 (-0.1%) | 0.0497 -> 0.0538 (+8.3%) | 0.0429 -> 0.0445 (+3.8%) | -0.093 -> -0.118 | 0 / 0 / 48 |
| S3l_T3o_lodo_sunrgbd_s0 | K | 0.1130 -> 0.1120 (-0.9%) | 0.0457 -> 0.0507 (+10.8%) | 0.0429 -> 0.0468 (+9.2%) | -0.040 -> -0.043 | 0 / 0 / 48 |
(Full-map metrics: all valid GT pixels, ≤ 12 dev views per family; T0 recomputed through the same code path.) In-distribution the adapted models preserve geometry (scalar-aligned AbsRel +0.1 %/+0.4 %, affine-aligned −2.1 %/−0.8 % for T3/T2) while the full-map raw AbsRel falls 16–17 % (U) and 9–12 % (K): the in-distribution gain is metric, not geometric. On held-out families, however, **metric changes are accompanied by geometry changes**: ARKit scalar-aligned +12.5–12.9 % and affine-aligned +9 %; the other families change ≤ 3.5 % (affine) except AV2 scalar-aligned +6–10 % (sparse LiDAR). Representation drift relative to the frozen foundation (monitor sets; neck relative MSE / cosine and median-removed log z-drift): T3 0.0009 / 0.0043, T3u 0.0023 / 0.0042, T2b 0.0002 / 0.0043 versus **camera-aware T4: 0.007 / 0.022** (all on monitor views of the fit families, first 12 views) — the distillation weight was constant, so the point-map loss pulled the encoder further from the pretrained features.

### 4.9 Camera-aware supervision, cross-view supervision and synthetic data
- *Explicit camera supervision (E, F):* L_pts (true-intrinsics point-map loss), L_cons (original/crop metric-depth consistency) and L_cam (auxiliary focal head). In K, L_pts+L_cons helped only on AV2 (T3 +17.8 % → T4 +3.4 %) and ARKit (+32 % → +26 %); in U they hurt both folds (T3 → T4: ARKit +78 → +118 %, AV2 +0.6 → +8.7 %; T3o → T4o +18 → +48 %, −1.5 → +9.6 %; T5o +35 %, +5.7 %). The auxiliary focal head reaches a monitor-set log-focal error of 0.054–0.064 vs the solver's 0.074–0.085 (not a held-out result, and it is not used for depth). Zoom (crop) consistency was already shown anti-equivariant for the pooled head (ITR-04a); here it was enforced as a loss and still did not improve U transfer.
- *Valid cross-view supervision with pose (G):* **not executable.** The cohort retains no extrinsics or trajectories (AV2 ego-poses/calibration, ARKit `.traj`, TUM `groundtruth.txt` were read only during acquisition); re-fetching AV2 calibration + poses is a small download but requires owner authorisation. The only physically valid paired observation available without pose is a crop (same camera centre, changed intrinsics), used in L_cons. *Do not conflate* with scale/translation-confounded pairs: a crop changes focal in normalised units while depth values are unchanged, so it is a recoverable intrinsic-only supervision; a dolly-zoom or global scene rescaling would be indistinguishable in the image and was not used.
- *Synthetic rendering with varied intrinsics/viewpoints/distances:* **not run.** There are no scene assets in the cohort and none may be downloaded; depth-image-based forward warping of the existing RGB-D would only re-use the same depth values (no new scale information) and creates disocclusion artefacts. A procedural renderer with visible metric cues would be a separate implementation and, per the owner's rule, a synthetic-only gain would not establish real-world generalisation. Judged not justified before the real-data mechanism shows any transfer.

### 4.10 Learning dynamics and scaling
Curves (data in `session4/figures/curves_*.csv`, `monitor_*.json`): `session4/figures/curves_S4_T3o_lofo_arkit_ipad_s0.png`, `curves_S1i_T3_indist_all_s0.png`, `curves_S1o_T3o_*`, `curves_S2_T4_*`, `curves_S1_T3u_*`, `curves_S1_*`.

![S4](session4/figures/curves_S4_T3o_lofo_arkit_ipad_s0.png)

T3o 600 steps (4,800 images, 600 updates, effective batch 8; ARKit fold; monitor = scene groups of the fit families withheld from fitting): monitor unknown-camera AbsRel vs T0 −8 % (100), −7 % (200), −15 % (300), −16 % (400), −18 % (500), −16 % (600); known +4 … −5 %; aligned ≈ 0; relative geometry −2.6 %; **worst fit family** +9 % → +16 %; training metric loss 0.098 → 0.058; held-out ARKit (200 views): U +16.4 % [+5, +27], K +13 %, aligned +25 %, geometry +17 % — versus 150 steps (3 seeds) U +16.0 ± 3.5 %, K +6.6 ± 2.5 %, aligned +8–10 %. **Performance saturates on the fit families at ≈ 300–500 steps, the held-out family does not improve, and held-out K/geometry get worse (overfitting to the fit families/offsets).** 2,000–10,000-step runs were therefore not launched. Learning rate, gradient norms, update ratios and memory curves are in the figures and Appendix T7; the LR schedule differs from the 150-step runs (cosine over the run), so the comparison is indicative.

### 4.11 Larger-model transfer
Not run, per the owner's rule ("larger-model experiments require positive held-out evidence"): no ViT-B candidate showed positive held-out improvement beyond the constant control. A large-model smoke test would not constitute evidence and was not made.


## 5. Negative results, explanations and what the remaining blocker is

**N1. A dense metric decoder on frozen features (A/T2) is a worse transfer model than the pooled head's constant.** It reproduces the in-distribution gain (−12.9 %) and fails held-out ARKit (+110 %) by applying a +0.19 log offset learned from scene-type cues. *Explanation (measured):* the offset the model applies on ARKit is 3× the mean it applies on its own monitor families; image-level residual after removing it has corr 0.12 with the oracle.
**N2. Residual spatial adapters on the decoder (B/T2b) change nothing** (ARKit +115 % vs +110 %; in-distribution identical): the metric channel, not the geometry path, carries the failure. Neck adapters need point-map gradients and drift 0.0002 only.
**N3. LoRA on the last 4 blocks (C/T3) and full unfreezing of the last 2 blocks (D/T3u) are equal to the frozen-encoder decoder in-distribution** (−13.2 % vs −12.9 %) and only moderately less harmful held-out (+74–78 %). The extra spatial adaptation did not create more transferable metric information; it created more room to fit family-specific offsets (monitor gain −17 % vs −13 %, held-out unchanged).
**N4. Family-centred supervision (T2o/T3o) is the only change with a large held-out effect (ARKit +78 → +18 %, LOFO-5 +8.3 → −3.9 %).** It stops the model from absorbing family means, which leaves a small image-level signal. But the best outcome (−3.9 %) is *the constant calibration* (−3.8 %) — the same ceiling as session 2's nested-amplitude head (−4.2 %), reached by a completely different mechanism. A model that equals the constant has demonstrably not learned a transferable metric cue beyond a global bias toward the fit families.
**N5. Camera-aware point-map supervision, crop consistency and a joint focal head (E, F) make held-out U worse and drift the representation** (aligned error ×2 on ARKit, drift ×5). Plausible cause (not isolated): L_pts aligns scale and shift per view, so it constrains perspective structure that MoGe already predicts well, and its gradient moves the encoder (constant distillation weight); the crop consistency forces the metric channel to be zoom-invariant, which for ARKit zooms is not what the (focal-biased) solver delivers. Known-camera error improved only where it was already large (AV2 K +17.8 → +3.4 %).
**N6. More data of the same kind and longer training do not help held-out transfer** (S4: saturation by step 300–500, held-out flat, worst fit family worsening; session 2's scaling curves showed gain grows with the number of *domains*, not images).
**N7. Consistent labelling alone is not sufficient** (within-SUN holdouts: not significant; K regime +92/+100 % on the widest-FOV sensor).

**Blocker attribution (evidence-based; "not measured" where applicable).**
| candidate blocker | evidence for | evidence against | verdict |
|---|---|---|---|
| **Supervision quality** (dataset/label offsets, non-identifiable scale) | removing family means cuts the ARKit regression 4× and flips LOFO-5 from +8.3 to −3.9 %; applied offsets differ from the oracle by +0.05…+0.19 on ARKit; session-2 label-offset findings; TUM fr3 scene ambiguity | centring still leaves ARKit +16 ± 3.5 % and realsense +14 %; within-SUN (consistent labels) also not significant | **major, not sufficient** |
| **Data diversity** (4–8 training families, 1–3 sensors per dataset) | transfer exists only between very similar sensors (kv2/realsense); LODO SUN no better than constants; session-2 scaling ∝ number of domains | not tested with more domains (none available offline) | **probable, untestable here** |
| **Architecture** | none | T2 ≈ T2b ≈ T3 ≈ T3u in-distribution (−12.9…−13.2 %) and all fail held-out similarly; camera-aware heads/losses do not help | **not the blocker at this scale** |
| **Training length/optimisation** | — | 600 steps ≈ 150 steps held-out; fit-family gain saturates | **not the blocker** |
| **Experimental power** | CIs of ±10–20 pp on 200-view subsets; single seed for most arms; LOFO-5 has only 5 adequate families (realsense 22 groups) | failures are +18…+118 % (≫ seed SD 2–3.5 pp); results are consistent across 40 runs | **limits detection of a true ≤ 5 % gain; does not explain the failures** |

**Does adapting spatial features improve absolute metric accuracy or damage relative geometry?** In-distribution it improves absolute accuracy (full-map −16…−17 % U) and *does not* damage relative geometry. Held-out it changes both: absolute error worsens on 2 of 5 families (ARKit, kv1/realsense depending on arm) and relative geometry (oracle-scalar-aligned) degrades on ARKit by 10–13 %, and by ~20 % when camera-aware losses are added. So the tradeoff the owner asked to investigate is present out-of-domain and absent in-domain.

**The foundation ensemble remains far ahead.** The untrained ViT-L + FoundationGeo ensemble improves on ViT-B for all five families at once (−17 … −35 % U; composite 0.0959 vs 0.1292); the best adapted ViT-B reaches −3.9 % aggregate with two families worse than T0. Even a perfect fix of the ViT-B intercept on AV2 (oracle-intercept diagnostic ≈ −4…−6 %) would remain far from it. (Observation from the controls; no claim is made about why ViT-L/FoundationGeo are better.)


## 6. Recommendation, retained artefacts, unfinished work

### 6.1 Is further local training or a bounded GPU pilot scientifically justified?
**No, for this mechanism on this data.** (i) No candidate improved held-out performance beyond the constant calibration, the pre-registered gate fails for both LOFO-5 candidates, and 18 arm × fold screening cells (9 variants) found no case of consistent held-out benefit; (ii) the single scaling run shows saturation and no held-out progress; (iii) the failure mode (family-offset lookup) is the one documented in sessions 2–3 and is reproduced by every architecture, so a bigger GPU run would amplify capacity, not information; (iv) the owner's condition for larger-model transfer (positive held-out evidence on ViT-B) is not met. **Do not run a ViT-L/FoundationGeo adaptation and do not request GPU time for this experiment as designed.**

A bounded GPU pilot would become justified only if it changes the *blocking quantity*, not the compute: (a) ≥ 8–10 additional adequately sampled physical camera families with **several cameras on the same scenes** and reference-grade depth labels from one pipeline (the theory review's de-confounded design; owner action: ScanNet++, nuScenes, Waymo access), and (b) a pose-bearing dataset so that valid cross-view supervision (G) can be tested. Then the minimal pilot is: T3o on ViT-B, 2,000–3,000 steps, 3 seeds, pre-registered LOFO-10 + LODO, gate G unchanged; abort if the aggregate is not ≥ 5 pp better than the constant calibration on the first held-out families. Configuration to reuse: `depthModelMax/v6/rep/train.py` (resumable; recipe in `PREREGISTRATION.md`; ≈ 1.2 img/s on this MacBook for T3o, so the GPU pilot is mostly a data question).

**Cheap, no-new-data follow-ups that remain consistent with the findings** (not run): (1) deploy the untrained ViT-L + FoundationGeo ensemble (still the most robust measured system); (2) re-fetch AV2 calibration + ego poses (a few MB; needs authorisation) to test valid multi-camera cross-view consistency on the one family where it is available; (3) analyse whether a centred (T3o-like) objective with strong shrinkage of the decoder output to zero on new families recovers the constant at no cost — this would be a calibration variant and was deliberately **not** pursued (owner: no more post-hoc calibration).

### 6.2 Best retained checkpoints
Model identity: MoGe-2 ViT-B `A.vitb` (sha256 `16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6`, archive file `models/v4_a1/pretrained/model.pt`); adapters are stored as *trainable-parameter state dicts* (weights-only), not full models. **No retained checkpoint is a recommended deployment model.** For reference/reproduction: best-behaved arm T3o — `session4/checkpoints/S3i_T3o_lofo_*/final.pt` (the five LOFO folds; ≈ 4 MB each), `session4/checkpoints/S4_T3o_lofo_arkit_ipad_s0/final.pt` (600 steps), in-distribution `S1i_T3_indist_all_s0/final.pt`; all 38 retained `final.pt` files with SHA-256, fit-partition ids, code identity and config are listed in `session4/checkpoints/CHECKPOINTS_MANIFEST.json`. `best.pt`/`last.pt` and the two 57 MB T3u checkpoints were deleted after verification (hashes kept; recomputable from config+seed). Total retained: 67 MB.

### 6.3 Computation, storage, downloads
Training wall-clock 10.1 h and held-out inference 1.2 h over 40 completed runs (+ monitors, full-map and analysis); supervisor window 19:06–06:41 (≈ 11.6 h of the authorised ≈ 14 h); the last ≈ 1.8 h were deliberately not filled. Scratch/records written: 564 MB → 67 MB checkpoints + ≈ 225 MB experiment records + figures and tables. **Downloads: 0 bytes; cumulative ledger 17,281,869,330 B, remaining 12,718,130,670 B (unchanged).** No confirmation or final data were read; no push; V2–V5 and sessions 1–3 files unmodified (new files only under `depthModelMax/v6/rep/` and `session4/`).

### 6.4 Unfinished / not done (and why)
- ViT-L / FoundationGeo transfer: not justified (no positive ViT-B evidence).
- 2,000–10,000-step runs, more than one 600-step run, multi-seed for arms other than T3o: not triggered by the pre-registered rules / saturation observed.
- LOFO-5 for T2, T2b, T3u, T4-family arms (screened on two folds only); LODO beyond SUN (AV2/ARKit LODO ≡ LOFO; TUM unresolved).
- Gate criteria 6–7 for any candidate; criterion 5 on full maps for all folds uses ≤ 12 dev views per family.
- G (pose-based cross-view supervision) and synthetic rendering: infeasible without new data/code beyond scope (§4.9).
- Mid-training resume path exercised only by design/unit test (no run was interrupted).

### 6.5 Limitations (to read with every number)
Development data examined repeatedly; 200-view screening subsets (wide intervals) and a single seed for most arms; one data cohort with 1–3 sensors per dataset; sparse LiDAR GT for AV2 (full-map "aligned" metrics are less meaningful there); the K-regime results depend on the known-focal solver convention (fx only). The selection of T3/T3o for LOFO-5 and of T3o for seeds/scaling/LODO followed seeing screening results (disclosed in Addenda 3–4); those are exploratory choices, but the conclusions they support are negative. Conclusions apply to ViT-B MoGe-2 at 150–600 optimizer steps of 8 images; they do not exclude benefits at a different scale of data or compute.


## Appendix A — Deviations, corrections and disclosures (chronological)
1. **A1 (19:05) design error fixed before any held-out result:** shared U/K decoder output → separate outputs (`session4/aborted/`; PREREGISTRATION Addendum 1).
2. **Addendum 2 (19:20):** after seeing the first held-out result (T2/ARKit +110 %), a diagnostic offset-robust arm (T2o/T3o) was added; it is a *diagnostic*, not used to rank S1 candidates.
3. **Addendum 3 (22:35):** S3 rule (promising candidates only) was not triggered; LOFO-5 was run anyway for T3 and T3o ("informational"), choosing arms after seeing S1; ARKit/AV2 folds re-use S1 checkpoints with the whole family evaluated.
4. **Addendum 4 (03:30):** T4o/T5o added; S4 scaling check run with T3o on the ARKit fold instead of T2+T3. Within-SUN holdouts (`lofosun`), in-distribution references (`S1i`), seeds (`S1s`) and one LODO (`S3l`) were also added after seeing screening results; all are logged in `session4/queue/queue.jsonl`.
5. The planner (`src/planner.py`) applied the pre-registered rules automatically (decisions in `session4/logs/planner_decisions.jsonl`: S2 launched; S3 skipped "no promising candidate"); several jobs were added or re-ordered by hand (documented above).
6. Known implementation caveats: monitor/drift statistics are computed on withheld scene groups of the *fit* families (not on the held-out family); the 200-view screening subset is a fixed stable-hash subset of the held-out family (identical across arms); full-map metrics use ≤ 12 dev views per family; cached-pixel evaluation reproduces T0 bit-exactly.
7. Held-out family data (train+dev buckets) were never used for fitting, early stopping, selection of the final step (final-step weights are always evaluated), or normalisation; the "best" monitor checkpoints were not used for any reported number. Scene-group disjointness between fit and held-out sets is asserted in code for every fold.

## Appendix B — Reproduction
```
source /Users/Shared/Code/Globals/globalEnv/bin/activate
python -m pytest depthModelMax/v6/rep/tests -q                      # 16 tests
python -m depthModelMax.v6.rep.train arm=T3o scheme=lofo unit=arkit_ipad seed=0 steps=150 eval_n=200 monitor_every=50 n_monitor=64 tag=S1o
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/gate_eval.py S3i T3o      # gate G, session4/tables/gate_S3i_T3o.json
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/{controls,build_results,report_tables,fig_lofo,make_figures}.py
python DepthModelMax_Research/campaigns/v6_development_20261216/session4/src/supervisor.py      # queue (resumable)
```
Files: `session4/{RULES,PREREGISTRATION,SESSION4_STATE,RESEARCH_JOURNAL_S4}.md`, `results.csv` (118 rows: run × family × regime with protocol, controls, diagnostics, identities), `session4/experiments/<run>/{config.json,metrics.jsonl,train_log.txt,summary.json,predictions.npz,fullmap.json}`, `session4/tables/`, `session4/figures/`, `session4/checkpoints/CHECKPOINTS_MANIFEST.json`, `session4/logs/{supervisor.log,health.jsonl,planner_decisions.jsonl}`, `session4/aborted/`.

## Appendix C — Per-run resources, gradients and update magnitudes
| run | trainable params | steps | updates | images processed | eff. batch (views) | s/step median | img/s | MPS driver GB (max) | peak RSS GB | swap MB (max) | grad norm median (total / decoder / lora_B / enc blocks) | update ratio median | non-finite | train wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_T2_lofo_arkit_ipad_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.53 | 2.1 | 1.1 | 1237 | 0.80 / 0.80 / nan / nan | decoder 3.7e-03 | 0 | 7.9 |
| S1_T2_lofo_av2_ring_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.51 | 2.1 | 1.3 | 1237 | 0.79 / 0.79 / nan / nan | decoder 3.9e-03 | 0 | 8.0 |
| S1_T2b_lofo_arkit_ipad_s0 | 255,172 | 150 | 150 | 1200 | 8 | 4.7 | 1.46 | 3.2 | 1.4 | 1237 | 0.81 / 0.81 / nan / nan | decoder 3.1e-03, neck_adapter 6.9e-03 | 0 | 13.7 |
| S1_T2b_lofo_av2_ring_s0 | 255,172 | 150 | 150 | 1200 | 8 | 4.8 | 1.43 | 3.2 | 1.6 | 1229 | 0.78 / 0.78 / nan / nan | decoder 3.4e-03, neck_adapter 7.0e-03 | 0 | 14.0 |
| S1_T3_lofo_arkit_ipad_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.3 | 1237 | 0.73 / 0.67 / 0.23 / nan | decoder 3.1e-03, lora_A 2.3e-03, lora_B 1.6e-02 | 0 | 17.0 |
| S1_T3_lofo_av2_ring_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.5 | 1237 | 0.66 / 0.60 / 0.24 / nan | decoder 3.2e-03, lora_A 2.1e-03, lora_B 1.6e-02 | 0 | 17.0 |
| S1_T3u_lofo_arkit_ipad_s0 | 14,331,268 | 150 | 150 | 1200 | 8 | 5.3 | 1.30 | 4.7 | 1.3 | 1237 | 2.72 / 0.72 / nan / 2.60 | decoder 2.6e-03, encoder_blocks 2.4e-05 | 0 | 15.4 |
| S1_T3u_lofo_av2_ring_s0 | 14,331,268 | 150 | 150 | 1200 | 8 | 5.3 | 1.30 | 4.7 | 1.5 | 1229 | 2.99 / 0.69 / nan / 2.83 | decoder 3.2e-03, encoder_blocks 2.2e-05 | 0 | 15.4 |
| S1i_T2_indist_all_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.53 | 2.1 | 1.3 | 1221 | 0.84 / 0.84 / nan / nan | decoder 2.9e-03 | 0 | 7.9 |
| S1i_T3_indist_all_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.5 | 1229 | 0.75 / 0.68 / 0.24 / nan | decoder 3.8e-03, lora_A 2.3e-03, lora_B 1.6e-02 | 0 | 17.0 |
| S1o_T2o_lofo_arkit_ipad_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.54 | 2.1 | 1.2 | 1237 | 0.61 / 0.61 / nan / nan | decoder 3.7e-03 | 0 | 7.9 |
| S1o_T2o_lofo_av2_ring_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.50 | 2.1 | 1.3 | 1237 | 0.66 / 0.66 / nan / nan | decoder 4.1e-03 | 0 | 8.0 |
| S1o_T3o_lofo_arkit_ipad_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.4 | 1237 | 0.59 / 0.51 / 0.23 / nan | decoder 2.2e-03, lora_A 1.9e-03, lora_B 2.1e-02 | 0 | 17.0 |
| S1o_T3o_lofo_av2_ring_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.6 | 1237 | 0.55 / 0.47 / 0.25 / nan | decoder 2.9e-03, lora_A 2.3e-03, lora_B 1.5e-02 | 0 | 17.1 |
| S1s_T3o_lofo_arkit_ipad_s1 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 5.4 | 1.4 | 1221 | 0.58 / 0.49 / 0.24 / nan | decoder 3.3e-03, lora_A 2.2e-03, lora_B 1.8e-02 | 0 | 17.1 |
| S1s_T3o_lofo_arkit_ipad_s2 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.4 | 1221 | 0.59 / 0.51 / 0.23 / nan | decoder 2.8e-03, lora_A 2.4e-03, lora_B 1.9e-02 | 0 | 17.0 |
| S1s_T3o_lofo_av2_ring_s1 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 5.4 | 1.6 | 1221 | 0.56 / 0.46 / 0.26 / nan | decoder 3.2e-03, lora_A 2.1e-03, lora_B 1.4e-02 | 0 | 17.0 |
| S1s_T3o_lofo_av2_ring_s2 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.6 | 1221 | 0.58 / 0.50 / 0.25 / nan | decoder 3.4e-03, lora_A 2.6e-03, lora_B 1.8e-02 | 0 | 17.0 |
| S1x_T2_lofosun_sun_kv1_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.65 | 3.5 | 1.1 | 1229 | 0.85 / 0.85 / nan / nan | decoder 3.7e-03 | 0 | 7.6 |
| S1x_T2_lofosun_sun_kv2_s0 | 152,452 | 150 | 150 | 1200 | 8 | 2.6 | 2.79 | 3.4 | 1.1 | 1229 | 0.80 / 0.80 / nan / nan | decoder 2.9e-03 | 0 | 7.2 |
| S1x_T3_lofosun_sun_kv1_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.19 | 5.6 | 1.2 | 1229 | 0.67 / 0.65 / 0.15 / nan | decoder 3.4e-03, lora_A 2.0e-03, lora_B 1.6e-02 | 0 | 16.7 |
| S1x_T3_lofosun_sun_kv2_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.24 | 4.5 | 1.1 | 1229 | 0.62 / 0.57 / 0.19 / nan | decoder 2.7e-03, lora_A 1.9e-03, lora_B 1.6e-02 | 0 | 16.1 |
| S2_T4_lofo_arkit_ipad_s0 | 545,668 | 150 | 150 | 1200 | 8 | 7.3 | 0.98 | 8.9 | 1.5 | 1221 | 1.01 / 0.84 / 0.46 / nan | decoder 2.9e-03, lora_A 2.4e-03, lora_B 1.5e-02 | 0 | 20.3 |
| S2_T4_lofo_av2_ring_s0 | 545,668 | 150 | 150 | 1200 | 8 | 7.3 | 0.98 | 9.9 | 1.8 | 1221 | 0.97 / 0.79 / 0.45 / nan | decoder 3.0e-03, lora_A 2.7e-03, lora_B 1.9e-02 | 0 | 20.3 |
| S2b_T4o_lofo_arkit_ipad_s0 | 545,668 | 150 | 150 | 1200 | 8 | 7.3 | 0.97 | 8.9 | 1.6 | 1221 | 0.94 / 0.76 / 0.44 / nan | decoder 3.0e-03, lora_A 2.5e-03, lora_B 1.8e-02 | 0 | 20.6 |
| S2b_T4o_lofo_av2_ring_s0 | 545,668 | 150 | 150 | 1200 | 8 | 7.2 | 0.99 | 9.9 | 1.8 | 1221 | 0.91 / 0.73 / 0.44 / nan | decoder 3.0e-03, lora_A 2.5e-03, lora_B 2.0e-02 | 0 | 20.3 |
| S2c_T5o_lofo_arkit_ipad_s0 | 549,893 | 150 | 150 | 1200 | 8 | 7.3 | 0.99 | 8.9 | 1.7 | 1213 | 1.66 / 1.08 / 0.47 / nan | decoder 2.8e-03, decoder.cam 1.8e-03, lora_A 2.4e-03, lora_B 2.1e-02 | 0 | 20.3 |
| S2c_T5o_lofo_av2_ring_s0 | 549,893 | 150 | 150 | 1200 | 8 | 7.2 | 0.99 | 9.9 | 1.9 | 1213 | 1.64 / 0.95 / 0.47 / nan | decoder 2.9e-03, decoder.cam 1.7e-03, lora_A 2.7e-03, lora_B 1.8e-02 | 0 | 20.3 |
| S3i_T3_lofo_sun_kv1_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.5 | 1221 | 0.77 / 0.69 / 0.25 / nan | decoder 2.3e-03, lora_A 2.0e-03, lora_B 1.7e-02 | 0 | 17.0 |
| S3i_T3_lofo_sun_kv2_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.4 | 1221 | 0.63 / 0.54 / 0.24 / nan | decoder 2.8e-03, lora_A 2.8e-03, lora_B 2.3e-02 | 0 | 17.1 |
| S3i_T3_lofo_sun_realsense_s0 | 545,668 | 150 | 150 | 1200 | 8 | 6.0 | 1.17 | 4.3 | 1.4 | 1221 | 0.70 / 0.63 / 0.26 / nan | decoder 2.9e-03, lora_A 1.9e-03, lora_B 2.1e-02 | 0 | 17.1 |
| S3i_T3o_lofo_sun_kv1_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.5 | 1221 | 0.57 / 0.49 / 0.24 / nan | decoder 3.3e-03, lora_A 2.0e-03, lora_B 1.7e-02 | 0 | 17.0 |
| S3i_T3o_lofo_sun_kv2_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.18 | 4.3 | 1.4 | 1221 | 0.56 / 0.49 / 0.26 / nan | decoder 3.1e-03, lora_A 2.7e-03, lora_B 2.8e-02 | 0 | 16.9 |
| S3i_T3o_lofo_sun_realsense_s0 | 545,668 | 150 | 150 | 1200 | 8 | 6.0 | 1.17 | 4.3 | 1.4 | 1221 | 0.59 / 0.50 / 0.26 / nan | decoder 3.1e-03, lora_A 2.2e-03, lora_B 1.8e-02 | 0 | 17.1 |
| S3l_T3o_lodo_sunrgbd_s0 | 545,668 | 150 | 150 | 1200 | 8 | 5.9 | 1.17 | 4.3 | 1.4 | 1221 | 0.69 / 0.61 / 0.26 / nan | decoder 3.8e-03, lora_A 2.1e-03, lora_B 1.7e-02 | 0 | 17.1 |
| S4_T3o_lofo_arkit_ipad_s0 | 545,668 | 600 | 600 | 4800 | 8 | 5.9 | 1.27 | 4.3 | 1.5 | 1221 | 0.60 / 0.55 / 0.18 / nan | decoder 2.8e-03, lora_A 2.1e-03, lora_B 8.4e-03 | 0 | 63.0 |
