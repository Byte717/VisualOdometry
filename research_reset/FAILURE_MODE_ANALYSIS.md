# Failure-mode analysis of contemporary foundation models

Evidence tags as in FOUNDATION_MODEL_COMPARISON.md (MAC-NEW numbers use the 191 non-locked images; see `manifests/LOCKED_PARTITION_DISCLOSURE.md`): **[MAC-NEW]** (E001, this session), **[LAMBDA]** (historical per-image records, H001 re-analysis), **[V6]** (archived V6 measurements). All data are exposed benchmarks used only for diagnosis.

## 0. Notation
For one image with scored pixel set M (GT-valid and prediction-valid), predicted planar depth d_i and GT g_i (metres):

- AbsRel = (1/|M|) Σ_i |d_i − g_i| / g_i
- log-scale error ℓ = log median(d) − log median(g) (ℓ > 0: too far)
- AbsRel-optimal scalar s\* = argmin_s (1/|M|) Σ_i |s d_i − g_i| / g_i, computed exactly as the weighted median of g_i/d_i with weights d_i/g_i; y\* = log s\* (ORACLE; uses GT)
- shape error = AbsRel(s\* d) ("oracle global scalar"); scale share = 1 − AbsRel(s\* d)/AbsRel(d)

Worked example: if d = 0.8 g at every pixel, AbsRel = 0.2, s\* = 1.25, y\* = log 1.25 = 0.223, shape error 0 and scale share 1.

## 1. Absolute scale is the dominant error, and it is shared
- One global scalar removes **38–75 %** of raw AbsRel per domain (ViT-L, U): NYU 38 %, DIODE-in 75 %, ETH3D 61 %, KITTI 49 %, DIODE-out 60 %; composite 0.1216 → 0.0418 [MAC-NEW] (`figures/fig_error_decomposition.png`).
- HAMMER (indoor): the median-scale alignment removes 73–92 % of raw error for all seven frontier models; DDAD (driving): only 14–44 % (known K: 11–16 %) [LAMBDA].
- Scale errors are **shared across models**: HAMMER log-scale correlation median 0.84–0.85 across MoGe-2/3, UniDepthV2, DA3, Metric3D [LAMBDA]; ViT-B/ViT-L 0.72 [MAC-NEW]; ViT-L/FoundationGeo 0.68 [V6]. 62–80 % of the variance of y\* is between views of the same scene [V6].
- Consequence: averaging models cannot remove most of the scale error (ensemble floor ≈ √ρ ≈ 0.82–0.92 σ).

## 2. Relative geometry (shape) is a secondary error indoors and a primary error outdoors
- Composite shape error after the oracle scalar is 0.042 (ViT-L) vs 0.122 raw [MAC-NEW].
- Outdoors the residual is depth-dependent: after per-image median scaling the far range is compressed (predicted too near) — ViT-L, mean log(pred/GT) at 40–80 m: KITTI −0.027, DIODE-out −0.055, ETH3D −0.100 (−0.111 beyond 80 m); beyond 80 m (DIODE-out) −0.51 [MAC-NEW] (`figures/fig_depth_bin_residual.png`). V6 found the same on AV2 (+0.04 to +0.09 too near beyond 40 m) [V6]. DDAD: global scaling removes only 11–16 % of the error [LAMBDA].
- This is the regime addressed by FoundationGeo's pixel scale field and MetricAnything's distance-balanced loss (published).

## 3. Camera focal length and zoom sensitivity (new measurement)
- **Focal under unknown intrinsics** (MoGe-2 ViT-L, U): mean log(f_pred/f_true) NYU −0.035, DIODE-in −0.188, ETH3D −0.033, KITTI −0.016, DIODE-out −0.113; the per-image focal error correlates **−0.37 to −0.78** with y\* (underestimated focal → depth too near) [MAC-NEW]. Supplying the true focal lowers composite AbsRel 0.1216 → 0.1012 (−17 %) [MAC-NEW], matching the V6 ensemble result (−15.2 %).
- **Zoom inconsistency.** A 1.5× central zoom (crop + resize; focal × 1.5, physical depth unchanged) should leave metric depth on the same pixels unchanged. Measured change of the log median metric depth over identical GT pixels [MAC-NEW] (`figures/fig_zoom_consistency.png`):

| Model | Regime | mean Δ | mean \|Δ\| | mean \|scale error\| full image (window) → zoomed |
|---|---|---|---|---|
| ViT-B | U | −0.068 | **0.124** | 0.135 → 0.211 |
| ViT-B | K | +0.008 | 0.070 | 0.113 → 0.137 |
| ViT-L | U | −0.052 | **0.103** | 0.128 → 0.194 |
| ViT-L | K | +0.016 | 0.062 | 0.095 → 0.119 |

- **Mechanism (decomposition of Δ into the two MoGe-2 pathways).** Δ = Δ(log s) [CLS-MLP scale head] + Δ(log median(z + t)) [relative map + solver shift]. Under zoom the scale head output falls by −0.12 on average (|·| 0.135) for both ViT-B and ViT-L; the relative pathway rises by +0.13–0.14 (K) but only +0.05–0.07 (U) because the predicted focal under-responds (mean log focal ratio 0.34 vs the true 0.405). The two pathways are anti-correlated (−0.50 to −0.75) but cancel imperfectly per image. In other words, **MoGe-2 represents "how much of the scene is visible" twice — in the CLS scale and in the relative map's shift/focal — and the two estimates must cancel; under unknown intrinsics they do not.**
- The zoomed view's scale error is 50 % larger (ViT-L U 0.128 → 0.194), i.e. narrower fields of view / less context hurt scale — consistent with FoundationGeo's finding that long-focal benchmarks (DDAD, ETH3D, HAMMER, DIODE) are the weak cases.

## 4. Hypothesis tested and rejected: relative-magnitude coupling
MoGe-2 trains the scale head toward the alignment scale of its *own* relative map (target depends on the decoder's arbitrary output magnitude). If the CLS head failed to track that magnitude, y\* would correlate with log median(z + t) within a domain. Measured: corr = −0.01 (ViT-B), −0.10 (ViT-L); OLS slope +0.035 ± 0.044 / −0.025 ± 0.043 (1200 tokens, domain fixed effects) [MAC-NEW]. **Rejected** on this cohort. The scale head tracks the relative map's magnitude on unmodified images; the failure appears only under camera changes (§3).

Side observation: corr(y\*, predicted log s) = −0.22 (ViT-L) / −0.27 (ViT-B) within domains — the scale head is over-dispersed (large predicted scales tend to be too large). This is the signal that shrinkage exploits in distribution; V6 showed it does not transfer beyond a constant.

## 5. Depth discontinuities and fine structure
- With the historical boundary definition (10 % log-depth jump between neighbouring GT pixels, 2-px band), boundary metrics were computable on ETH3D (a subset of its 31 non-locked images) and KITTI (40/40) only; NYU/DIODE GT produced no qualifying edges in this cohort (reported as not measured, not as zero error) [MAC-NEW].
- ViT-L: boundary-band AbsRel is 1.7× (ETH3D) / 1.3× (KITTI) the image mean raw, and 4.5× / 2.0× after median alignment; depth-edge F1 0.04–0.06 at these GT densities (sparse LiDAR / laser) [MAC-NEW]. HAMMER boundary-band AbsRel is 0.19–0.41, dominated by scale [LAMBDA].
- MoGe-3's sparse 3D refinement and MoGe-2's real-data refinement target this; boundary error is not the leading contributor to raw AbsRel.

## 6. Indoor vs outdoor
| | Indoor (NYU, DIODE-in, HAMMER) | Outdoor (KITTI, DIODE-out, DDAD) |
|---|---|---|
| Scale share of raw error | 38–92 % | 14–60 % |
| Cross-model scale correlation | 0.8–0.96 | 0.3–0.6 (K) |
| Main residual | global, view-level scale | far-range compression + scale |
| Focal sensitivity | DIODE-in focal −0.19 log | KITTI small, DIODE-out −0.11 |

## 7. Semantics, textureless, reflective/transparent surfaces
- No semantic or material labels exist in the local cohort; these were **not measured** here.
- External evidence: DIMED (12 models) — failures are content-dependent and shared (e.g. one empty table placed 1.3–5.1× too far by every model; poster scenes 1.8–2.3× too near) [Lit]; V6 TUM fr3 offset +0.45 log [V6]. HAMMER (reflective/transparent objects) shows small shape errors (aligned 0.036–0.050) but large scale errors [LAMBDA].

## 8. What this implies for architecture research
1. The largest error is per-image global scale, shared across all families, therefore not fixable by ensembling and not by small-data heads.
2. A specific, measurable architectural weakness exists in the MoGe-family decoupled design: the CLS scale pathway and the relative/shift pathway must cancel camera changes, and do not under unknown intrinsics (|Δ| 0.10–0.12 log under a 1.5× zoom, comparable to the total per-image scale error 0.13).
3. Far-range compression outdoors is real but already targeted by published dense scale fields and loss design.
4. Shape and boundary errors are smaller contributors to raw AbsRel.
