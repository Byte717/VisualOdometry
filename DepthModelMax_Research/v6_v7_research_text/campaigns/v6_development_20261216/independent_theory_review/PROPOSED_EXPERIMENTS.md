# Proposed experiments from the independent theory review (IDs `ITR-xx`)

These experiments are written for the primary session or a later session. **None has been run.**

- IDs use the prefix `ITR-` so they cannot collide with `V601–V616` or `V6S2-xx`.
- Each experiment states a hypothesis, a pre-registered pass/fail rule, the exact data, a procedure that reuses existing V6 code, its outputs, its cost and its relation to session-2 work.
- Rationale and derivations are in `V6_THEORETICAL_REVIEW.md` (cited as §x).

## Global rules for all ITR experiments

- **Partitions.**
  - Fit only on `train`-bucket views.
  - Rank only on `dev`, or on leave-one-family-out (LOFO) / leave-one-dataset-out (LODO) evaluation sets defined as in `session2/PREREGISTRATION.md` (held-out unit = all train+dev bucket views of that unit; units = physical camera families; "adequately sampled" = ≥ 20 scene groups).
  - **Never use `confirm` for ranking. Never touch `final`.**
- **Metric.**
  - View-level pixel AbsRel at the cached sampled GT pixels; the protocol (U/K, raw) is stated per table.
  - Per-unit relative change r_u = AbsRel_model / AbsRel_foundation − 1.
  - Aggregate = exp(mean_u log(1 + r_u)) − 1 (the session-2 definition).
  - CIs: scene-group cluster bootstrap, 2,000 resamples. Reuse `boot_rel` in `src/v604_scale.py` or the session-2 equivalent.
- **Seeds.** 3 for comparisons, 5 for anything proposed for freezing. Report each seed *and* the seed-ensemble (state which).
- **Deployability.** Domain, unit and group ids may appear **only** in training losses. Nothing at inference may read GT, ids or GT-derived scale.
- **Logging.** One directory per experiment: `config.json`, per-view predictions (`predictions.npz` with `view_id`), `results.csv`, stdout log. Record the source commit / `code_identity()` and flush incrementally.
- **Environment.** `source /Users/Shared/Code/Globals/globalEnv/bin/activate` for every Python invocation. CPU for heads. MPS only for new foundation passes (ITR-04c only), one job at a time.

**Shared code handles** (existing, read-only):
- `depthModelMax.v6.cachedata`: `Cohort`, `oracle_log_scale`, `absrel_rows`, `per_domain_composite`, `Cohort.logD_at_focal`.
- `depthModelMax.v6.scale`: `geometry_features`, `GlobalHead`, `fit_head`, `pixel_loss`, `predict`, `standardise`.
- `depthModelMax.v6.robust`: `view_loss`, `feature_sets`, `fit_scalers`.
- The LODO loop structure of `src/v613_lodo_nn.py`.

---

## Recommended order and decision tree

```
ITR-09 (seconds) ─┐
ITR-01 (minutes) ─┼─> offset-dominated?  ── yes ──> ITR-02 (rank 1) ──┐
                  │                       └─ no ──> deprioritise E; go to ITR-03/05/06
ITR-03 (minutes) ─┴─> Kinect-v2 / FOV extrapolation fixed by removing identifier channels? ── yes ──> ITR-04 (rank 2)
ITR-05 (minutes) ──> focal consensus / fusion transfers? ── yes ──> rank 3 enters the conditional architecture (review §10)
ITR-07, ITR-08 (minutes) ──> label/support/metadata offsets ──> unit definitions for ITR-02; data-cleaning actions
ITR-06 (minutes) ──> camera-height cue informative? ── yes ──> ITR-10 (needs authorisation)
```

---

## ITR-01 — Decompose held-out failure into offset, amplitude and image-level terms

- **Question.** On a held-out unit, does the V6 head fail because of a wrong *intercept* (unit offset) and/or *amplitude*, while its within-unit ranking still carries information?
- **Evidence motivating it.** All 30 V613 held-out units show a positive head–oracle correlation (0.02–0.77), yet the head beats the training constant in only 14/30 [review §1, R01-6].
- **Hypothesis H1.** For held-out units where the head is worse than the foundation, ≥ 50 % of the excess MSE (head minus identity, log units) is the offset term, and the within-unit correlation is > 0.
- **Pre-registered decision.**
  - **H1 supported** if it holds in ≥ 60 % of adequately sampled regressing units (unknown-camera regime, pooled over ViT-L and FoundationGeo; ViT-B reported separately).
  - **H1 rejected** if the image-level term (within-unit variance of r) accounts for > 50 % of the excess in ≥ 60 % of those units → the relationship itself does not transfer; deprioritise ITR-02 in favour of new information (ITR-05/06/10).
- **Data.** `Cohort(F, views=('orig',), buckets=('train','dev'))` for F ∈ {A.vitb, A.vitl, foundationgeo}; regimes U and K. Units: the session-2 LOFO families present in the cache (av2_ring, sun_kv1, sun_kv2, sun_realsense, sun_xtion), plus the new families once cached.
- **Procedure.** Copy the loop of `src/v613_lodo_nn.py` exactly (same head, standardisation, clipping and 2→3 seeds), with these changes:
  1. Evaluate on the session-2 evaluation set: all train+dev views of the held-out unit.
  2. **Save per-view `yh` for every seed and the seed-ensemble.**
  3. Per held-out unit u and residual r = ŷ − y*:
     - offset_u = (mean_u r)²
     - image_u = var_u(r)
     - identity terms with r0 = −y*
     - within-unit correlation ρ_u
     - calibration slope b_u (regress y* on ŷ within the unit)
  4. Two *privileged diagnostic* AbsRel values (never deployable, labelled ORACLE):
     - (a) ŷ − mean_u(ŷ − y*) — oracle intercept;
     - (b) the oracle intercept plus the oracle slope.

     These bound what E could achieve.
  5. Cluster-bootstrap CIs per unit for ρ_u and for each term.
- **Outputs.** `ITR-01_lodo_decomposition/{predictions.npz, decomposition.csv, config.json}`.
- **Cost.** ≈ 3 foundations × 2 regimes × 5 units × 3 seeds × ~10 s → ~15 min CPU.
- **Relation to session 2.** Complements their LOFO runs (V6S2-07). If they already save per-view LOFO predictions, ITR-01 is pure post-processing.

---

## ITR-02 — Offset-absorbing hierarchical head (formulation E)

- **Question.** Does giving the training loss free per-unit offsets (and optionally a demeaning penalty) stop the shared head from learning non-transferable offsets, and improve held-out units?
- **Hypothesis H2.** On LOFO/LODO held-out units, E_mid beats the session-1 ERM head (same features, capacity and seeds). Expected in-domain dev cost: ≤ 5 pp of composite relative change.
- **Pre-registered decision.**
  - **Pass** if, versus the ERM head, the aggregate held-out relative change improves by ≥ 5 pp with the paired cluster-bootstrap CI excluding 0, **and** ≥ 60 % of adequately sampled units are better than the ERM head.
  - **Pass also requires** the aggregate held-out change versus the foundation to be ≤ 0 (not worse than the foundation).
  - Otherwise reject.
  - Report against the training constant as well.
- **Variants.** The unit used for the nuisance offsets is fixed before running.
  - **E-dataset:** offsets per dataset (av2, sunrgbd, arkit, tum).
  - **E-unit:** offsets per camera unit. Argoverse slots count separately here because the slot effects (R04) may be nuisance or viewpoint bias; this variant tests both.
  - **E-dataset+sensor:** offsets per (dataset, sensor).
  - Demeaning weight λ_dm ∈ {0, 1, 10}.
  - The deployment intercept is the unit-weighted mean of the offsets.
- **Model (minimal code, reusing `GlobalHead`).**

```python
import torch, torch.nn as nn
from depthModelMax.v6 import scale as S

class OffsetAbsorbingHead(nn.Module):
    """y_train = h(x) + b[unit]  (training);  y_deploy = h(x) + mean(b)  (deployment)."""
    def __init__(self, d_geo, d_vis, n_units, **kw):
        super().__init__()
        self.h = S.GlobalHead(d_geo, d_vis, **kw)          # identical to the session-1 head
        self.b = nn.Parameter(torch.zeros(n_units))
    def forward(self, geo, vis, unit=None):
        y = self.h(geo, vis)[:, 0]
        return y + self.b[unit] if unit is not None else y + self.b.mean()

def loss_fn(model, idx, unit, logD, gt, ystar, lam_b=1e-2, lam_dm=1.0):
    y = model(Zg[idx], Zp[idx], unit[idx])
    L = S.pixel_loss(logD[idx], gt[idx], y) + 0.1 * (y - ystar[idx]).abs().mean()
    L = L + lam_b * (model.b ** 2).mean()
    if lam_dm > 0:   # full-batch demeaning penalty (training set is small: compute on all training views once per step)
        hall = model.h(Zg[tr_idx], Zp[tr_idx])[:, 0]
        m = torch.stack([hall[unit[tr_idx] == k].mean() for k in torch.unique(unit[tr_idx])])
        L = L + lam_dm * ((m - m.mean()) ** 2).mean()
    return L
```

  Training loop:
  - Same as `scale.fit_head`: AdamW 2e-3, weight decay 1e-2, cosine schedule, 120 epochs, batch 64, patience 20.
  - Early stopping uses the *leave-one-unit-out validation loss within the training units*, not random groups. This avoids selecting for in-domain calibration.
  - Clip ŷ to the training percentile range, as in V6.
- **Evaluation.**
  - Session-2 LOFO and LODO; in-domain dev for the cost.
  - Repeat the ITR-01 decomposition for E.
  - Compare against ERM (V6 recipe), the training constant, and the session-2 R0–R5 heads if available.
- **Outputs.** `ITR-02_offset_absorbing/…` with per-view predictions for every variant and seed.
- **Cost.** ≈ 12 variants × 3 seeds × (5–8 folds) × ~15 s → ~1–2 h CPU, less if the variants are pruned after ViT-B.
- **Risk / interpretation.**
  - If E-unit beats E-dataset on held-out Argoverse cameras but loses elsewhere, slot effects are viewpoint biases and should not be absorbed.
  - Report both variants. Do not pick one on held-out results alone: choose by leave-one-unit-out validation inside training.

---

## ITR-03 — Camera-as-identifier test (formulation A; Kinect-v2 FOV extrapolation)

- **Question.** Is the Kinect-v2 regression (+35.4 % U, +20.8 % K for ViT-L) caused by camera channels acting as family identifiers and extrapolating?
  - Kinect v2's HFOV is 69.2°; every training camera is ≤ 63° [review §1, point 3].
- **Hypothesis H3.** Removing the identifier channels and handling the camera through physics reduces the held-out Kinect-v2 regression by ≥ 10 pp (U and K) for ViT-L and FoundationGeo, at ≤ 3 pp in-domain dev cost.
- **Pre-registered decision.**
  - **Pass** if H3 holds for both ViT-L and FoundationGeo with the Kinect-v2 paired CI of the difference excluding 0 (26 groups, adequately sampled).
  - **Reject the camera-as-identifier explanation** if V1/V2 do not move Kinect v2 by ≥ 5 pp. The failure is then attributed to labels, scene content or relationship shift (ITR-01/07/08).
- **Feature variants** (indices as in `robust.GEO`):
  - **V0:** the session-1 16-d G + pooled tokens (control).
  - **V1:** V0 minus {log_f, dlog_f, known, log_aspect}.
  - **V2:** V1 with the absolute depth channels {logD_mean, q05…q95, log_scale} replaced by *centred* versions (q − q50, logD_std) plus **one** absolute channel, q50 − log f̂ (focal-normalised median depth; review §6-A).
  - **V3:** V2 plus recomposition at a fused focal f̂ from ITR-05. The base log-depth for target, loss and evaluation is `co.logD_at_focal(log_f_hat)`, and one extra channel log f̂ − log f_u is added (focal *disagreement*, not identity).
- **Overlap.** Session-2 ablations D/E/F cover V1-like and F-like variants. ITR-03 differs in the pre-registered Kinect-v2 prediction, the centred depth channels and the physics recomposition (V3). Coordinate to avoid duplicated runs.
- **Procedure.** LOFO over the cached families; ViT-L and FoundationGeo; U and K. With known K (K regime), V3 uses f_true, and V1–V3 remove log f_true as an input.
- **Outputs.** `ITR-03_camera_identifier/…`, including a per-variant table of held-out Kinect v2 and in-domain composites.
- **Cost.** ~30 min CPU.

---

## ITR-04 — Zoom equivariance: diagnostics and consistency training (formulation D)

- **Question.** Can a label-free consistency loss make the head's camera response physically correct without the in-domain cost of GT-supervised crop augmentation?
- **Evidence.** The final no-aug ViT-B head is anti-equivariant: violation RMSE 0.246 vs 0.150 for a head that ignores the zoom; correlation 0.22. The crop-aug head scores 0.090 / 0.76 [review §7.1].

**ITR-04a — diagnostics (no training).**
- For ViT-L and FoundationGeo, the cache has no crops. Extract **centred** crops (principal point preserved; crop fraction k⁻¹ ∈ {0.6, 0.75}) of the 581 dev originals with `src/v602_cache.py`-style extraction (MPS; primary session's resource budget: ≈ 581 × 2 × 0.6–0.9 s ≈ 15–20 min per foundation).
  - Note: the cached ViT-B crops have random offsets (`data.crop_view`) and are misspecified for MoGe's centred-principal-point solver.
- Load the retained heads (`checkpoints/v6_scalehead_*.pt`) through `pipeline.V6Estimator` or the cached-feature path.
- Report per foundation and regime:
  - the required change Δy* = y*(crop) − y*(orig);
  - the head change Δŷ;
  - corr(Δŷ, Δy*);
  - RMSE(Δŷ − Δy*) vs RMSE(Δy*) (the "ignore" baseline).
- **Pass criterion for "the head is equivariant":** violation < 0.7 × the ignore baseline.

**ITR-04b — oracle-paired consistency (upper bound; existing ViT-B cache, off-centre crops acknowledged).**
- Loss: L = pixel loss on originals + 0.1·aux + λ · mean_pairs |(ŷ(crop) − ŷ(orig)) − (y*(crop) − y*(orig))|, λ ∈ {0.1, 0.3, 1.0}.
- Crops enter **only** through the paired term, never through the pixel loss. This avoids the 2:1 crop oversampling that hurt the V610 crop-aug run.
- Evaluate:
  1. dev originals (in-domain cost);
  2. dev crop violation;
  3. LOFO held-out Kinect v2 and Xtion.
- **Pass** if the in-domain cost is ≤ 3 pp, the violation is < 0.7 × the ignore baseline, and Kinect v2 held-out improves by ≥ 10 pp versus the V6 head. **If 04b fails, do not pursue 04c.**

**ITR-04c — label-free version.**
- Extend extraction to store, for every orig and centred-crop view, log D0 at the solver focal on a **fixed, GT-independent grid** (e.g. 32 × 48 normalised locations).
- Δ_T(x) = −median_{grid points in overlap} [log D0(Tx)(Tu) − log D0(x)(u)], with u mapped by the known crop geometry (bilinear sampling of the orig grid).
- Same loss with Δ_T in place of Δy*. Optionally add unlabeled views from any new camera family (no GT needed), with the held-out families' views excluded in LOFO.
- **Pass** criteria as in 04b, plus: Δ_T must agree with Δy* on dev (correlation ≥ 0.7) before training.
- **Cost.** 04a: ~40 min MPS (2 foundations); 04b: ~20 min CPU; 04c: extraction ~40 min MPS + ~30 min CPU.

---

## ITR-05 — Multi-foundation focal consensus, recomposition and log-depth fusion (formulations G + B)

- **Question.** Does a few-parameter fusion of independent focal estimates and depths transfer better than learned heads?
- **Evidence.** ViT-L and FoundationGeo solver focal errors correlate at r = 0.04 on dev; consensus RMS 0.053 vs 0.062 (FoundationGeo) and 0.098 (ViT-L); the raw ensemble is −9.5 % in-domain [review §7.1].
- **Hypothesis H5.**
  - (a) The bias-corrected, inverse-variance focal consensus has a lower held-out log-focal RMSE than the best single solver in ≥ 4/5 units.
  - (b) Recomposing ViT-L at the consensus focal improves its raw held-out AbsRel in ≥ 4/5 units.
  - (c) The log-mean ensemble at the consensus focal beats the log-mean ensemble at own focals and the better single member in ≥ 4/5 units, with aggregate ≤ −3 % vs the better member.
- **Procedure** (per LOFO fold; every estimated quantity uses only the training units of that fold).
  1. For m ∈ {A.vitl, foundationgeo} (optionally A.vitb, and Depth Pro 2 focal from `manifests/dp2focal.jsonl`):
     - δ_m = co_m.log_f_u − co_m.log_f_true on training views;
     - bias b_m = mean(δ_m);
     - error covariance Σ = cov([δ_m]).
  2. Weights w = Σ⁻¹1 / (1ᵀΣ⁻¹1). Consensus on every view: log f̂ = Σ_m w_m (co_m.log_f_u − b_m). **Deployable:** uses only solver outputs and training-estimated constants.
  3. Base log-depth at f̂ for each model: `co_m.logD_at_focal(log_f_hat)`.
     - **Caveat:** the stored grid spans ±0.3 around f_true, so locating f̂ on it is an evaluation-time convenience equivalent to re-solving at f̂.
     - Values outside ±0.3 are clipped *toward f_true*, which would leak.
     - **Report the number of clipped views and repeat the evaluation excluding them.**
  4. Ensemble: log D_ens = ½ (log D_A(f̂) + log D_B(f̂)) on the shared sampled pixels. Sample indices are identical across foundations because they are seeded by the record id; verify this by asserting equal `yx`.
  5. Metrics per held-out unit: focal RMSE; raw AbsRel for each member at own vs consensus focal; ensemble at own vs consensus focal. Paired cluster-bootstrap CIs.
- **Pass / fail.** H5(c) is the deciding criterion for including G in the architecture. H5(a)/(b) decide whether consensus is part of it.
- **Outputs.** `ITR-05_focal_consensus/…`.
- **Cost.** < 10 min CPU.
- **Relation to session 2.** Extends V6S2-08 (complementary foundations) with the focal-consensus step.

---

## ITR-06 — Camera-height cue (minimal physical-prior test, formulation F)

- **Question.** Does a ground-plane camera-height cue carry information about y* *beyond* the head?
- **Hypothesis H6.**
  - partial corr(y_h, y* | ŷ) ≥ 0.15 within ≥ 3/5 units;
  - adding y_h with BLUE weights (estimated on training units) improves held-out AbsRel in ≥ 3/5 units.
- **Procedure.**
  1. For each view, back-project the cached sample points at the solver focal: normalised `yx` → pixel rays (centred principal point, f_px from `focal_u` via the inverse of `data.moge_focal`), multiplied by the base depth exp(logD_u).
  2. RANSAC a plane (threshold 2 % of the median depth, 500 iterations). Keep it only if:
     - its normal is within 35° of the image-down camera axis (the y-axis after accounting for unknown pitch: choose the largest inlier plane among candidates with |n·ŷ_cam| > cos 35°);
     - the camera is above it;
     - ≥ 15 % of points are inliers.
  3. h_c = distance from the camera centre to the plane. Cue: y_h = log h̄ − log h_c, with h̄ = one global prior, the median of the *training-unit* h_c computed at the true scale (h_c · e^{y*}) — training data only.
  4. Report:
     - the fraction of views with a valid plane per unit;
     - partial correlation with y* given ŷ (V6 head, cross-fitted);
     - LOFO incremental AbsRel from the BLUE combination ŷ' = ŷ + k(y_h − ŷ), with k from training units.
- **Caveat.** The cached sample points are selected where GT is valid. For lidar, this over-represents the ground: a favourable bias. Label results as a diagnostic. A deployable version needs full predicted point maps (re-extraction).
- **Cost.** < 15 min CPU.
- **Decision.** If H6 fails, ITR-10 (object-size priors) should be justified by literature alone and needs explicit authorisation for model downloads.

---

## ITR-07 — GT-support bias of the oracle target

- **Question.** How much does y* depend on *which* pixels carry GT (sparse lidar vs dense structured light), independent of the scene?
- **Hypothesis H7.** On dense-GT SUN views, recomputing y* on a lidar-like support changes it by |mean Δ| ≥ 0.02 or sd(Δ) ≥ 0.03. That is material relative to the head's mean |correction| of 0.045–0.068.
- **Procedure.**
  1. Pool the normalised `yx` of Argoverse cached samples (training views) into a 2-D histogram density ρ_lidar(yx).
  2. For each SUN view, importance-resample its cached GT pixels with weights ∝ ρ_lidar(yx) / ρ_SUN(yx), with ρ_SUN estimated from SUN training views.
  3. Recompute y*_lidar-like with `oracle_log_scale` on the resampled set (bootstrap 20×; average).
  4. Δ = y*_lidar-like − y*_dense.
  5. Repeat in reverse for Argoverse with a 10 m depth cap (SUN drops depths > 10 m).
  6. Report per sensor, per foundation and regime.
- **Decision.** If H7 holds, (i) treat sensor support as a nuisance unit in ITR-02; (ii) consider a support-canonicalised target (the oracle computed with support weights matched to a reference distribution) for future training.
- **Cost.** < 5 min CPU.

---

## ITR-08 — Xtion offset audit (label vs metadata vs scene)

- **Evidence.**
  - All four foundations over-predict Xtion depth with known K (y*_K −0.08 to −0.18).
  - SUN's Xtion fx (570.3 px) equals TUM fr3's published Xtion **IR** focal (567.6) within 0.5 %, but is 6.5 % above TUM's **RGB** focal (535.4).
  - The Xtion solver errors deviate from each model's dev-wide bias by −0.080 / −0.044 / −0.082, vs −0.063 predicted if the SUN focal is the IR focal [review R06].
- **Hypothesis H8.** SUN RGB-D's Xtion intrinsics overstate the RGB focal by ≈ 6 %, i.e. the RGB images are not in the IR camera frame that K describes. Part of the Xtion "domain offset" is a metadata artefact.
- **Procedure** (data checks; no training).
  1. Read the SUN RGB-D documentation and the Xtion `intrinsics.txt` files: is RGB registered to depth or vice versa?
  2. For Xtion views, estimate the focal from images independently: the bias-corrected FoundationGeo + ViT-L consensus from ITR-05, and vanishing points if a calibration tool is authorised. Compare with 570.3 and with 535.4 × (crop scale).
  3. Once session 2 caches TUM fr3 (Xtion, CC BY 4.0), compare the solvers' δ_f and y*_K on TUM fr3 using TUM's RGB K (535.4) with the SUN Xtion values.
  4. Depth-binned ratio test: a multiplicative label bias is constant across depth bins; a focal error interacts with depth spread through the shift-solve elasticity (review §2.4).
- **Decision.**
  - **If H8 holds:** record a data-correction note (do not modify archived evidence). Re-run known-K Xtion numbers with the corrected focal in a new experiment. Treat sensor metadata as a nuisance unit in ITR-02.
  - **If rejected:** the offset is label-related or scene-related and remains unresolved with 3 dev groups.
- **Cost.** < 30 min, mostly reading.

---

## ITR-09 — Transfer-calibrated amplitude α (cheapest possible improvement)

- **Question.** Does shrinking the head's correction by an amplitude chosen by leave-one-unit-out (LOUO) on the *training* units reduce held-out regressions?
- **Rationale.** Review §4.1: with held-out correlation ρ, the optimal amplitude is ρσ_y/σ_ŷ. In-domain, the V6 amplitude is calibrated (slope ≈ 1); out of domain, ρ roughly halves.
- **Procedure.** Within each LOFO fold:
  1. For each training unit u′, train the head on the other training units and predict u′.
  2. α* = argmin_{α ∈ [0, 1.5]} Σ_{u′} mean_views A_v(α ŷ). Also fit a variant with an intercept: α ŷ + c, with c from the same LOUO fit.
  3. Apply α* (and c) to the fold's final head on the held-out unit.
- **Pass.** The held-out aggregate improves versus α = 1 (CI excluding 0) and no adequately sampled unit worsens by more than 2 pp.
- **Cost.** With 4–5 training units per fold: 5 folds × 5 inner fits × 3 seeds ≈ 75 fits ≈ 20 min CPU. If ITR-01 saved the inner predictions, the cost is seconds.

---

## ITR-10 — Object-size prior pilot (formulation F; requires explicit authorisation)

- **Prerequisites.**
  - ITR-05: a cross-domain focal estimate exists. Without one, size cues inherit the focal error at elasticity 1 (review §3.6).
  - ITR-06 is informative, or the literature case is accepted.
  - The owner authorises detector or VLM downloads within the storage budget.
- **Design.**
  - An open-vocabulary detector/segmenter on the dev images.
  - A table of log-size priors (μ_j, τ_j) with a heavy-tailed "atypical" mixture component.
  - Extents ĥ_j measured along gravity, using the support-plane normal from ITR-06.
  - A robust 1-D optimisation (review §6-F), jointly with the focal posterior of formulation B.
- **Pre-registered decision.**
  - On LOFO, the fused estimate must improve the held-out aggregate by ≥ 5 % over the best of {ITR-02, ITR-05} systems, in ≥ 60 % of adequately sampled units.
  - Report the cue availability rate (fraction of views with ≥ 1 valid object).
- **Compare to** MAGE (arXiv 2612.17342), UniMetric (arXiv 2610.16945) and GVDepth (ICCV 2025) as prior art. Any gain is a combination result, not a new formulation.

---

## Summary table

| ID | Formulation | Compute | Needs new extraction? | Decides |
|---|---|---|---|---|
| ITR-01 | diagnostic | CPU ~15 min | no | whether E is the right fix |
| ITR-02 | E (rank 1) | CPU ~1–2 h | no | rank-1 adoption |
| ITR-03 | A / camera-as-identifier | CPU ~30 min | no | Kinect-v2 mechanism; feature set |
| ITR-04 | D (rank 2) | MPS ~40–80 min + CPU | 04a/04c yes | equivariance component |
| ITR-05 | G + B (rank 3) | CPU < 10 min | no | fusion / consensus component |
| ITR-06 | F (minimal) | CPU < 15 min | no (diagnostic) | physical-prior path |
| ITR-07 | target definition | CPU < 5 min | no | nuisance units; target canonicalisation |
| ITR-08 | data audit | reading + CPU | no | Xtion metadata |
| ITR-09 | E (amplitude) | CPU ~20 min | no | cheapest transfer fix |
| ITR-10 | F (full) | downloads + MPS | yes | long-term physical-prior gain |
