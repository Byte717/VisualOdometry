# E020 — camera-consistency audit of frontier metric depth models

**Status:** complete. Preregistered in session 1 (FINAL_RECOMMENDATION.md §20, thresholds unchanged). New MacBook measurements (Apple M5, MPS fp32); 191 exposed images (V5 cohort minus the 9 ETH3D images in V6-locked scenes, removed from the index before any load — those 9 remain documented as contaminated by sessions 1–2, `manifests/LOCKED_PARTITION_DISCLOSURE.md`). Exposed data: diagnosis only, not a zero-shot or generalisation claim.

## Models (checkpoints verified by SHA-256; weight-only loading)
| Model | Checkpoint | Regimes | Tokens / resolution | Metric-scale pathway |
|---|---|---|---|---|
| MoGe-2 ViT-B, ViT-L | local (V4/V5 archive) | U, K | 1,800 (patch 14) | exp(MLP(CLS)) × (z + t) |
| MetricAnything student (MoGe-2-L fine-tune) | `yjh001/metricanything_student_pointmap` f3b49bf7… | U, K | 1,800 | same architecture as MoGe-2 |
| FoundationGeo-1.1 | `mxliu-hku/FoundationGeo-1.1` 029f04f3… (= V6 record) | U, K | 1,378 (patch 16, same internal area) | per-pixel scale field × (z + t) |
| UniDepthV2-L | `lpiccinelli/unidepth-v2-vitl14` ba73d3de… (= V5 record) | U, K (camera passed) | model default | none separable (camera-prompted log-depth; ΔS := 0) |
| DA3-Metric-L | `depth-anything/DA3METRIC-LARGE` bbea5b0b… | **K only** (needs intrinsics) | longest side 504 | canonical depth × f / 300 |

## Protocol (verification items requested for session 2)
- **Corresponding pixels:** both predictions are resampled (bilinear, historical support rule) to the *native* grid of the crop window and compared only on pixels that are GT-valid and valid in both predictions.
- **Intrinsics:** the zoom view is a native crop (c_x, c_y shifted) resized to short side 384 (f scaled) through `data/interface.py` (tested); K-regime models receive each view's own transformed focal.
- **Depth convention:** all five models output planar optical-axis depth; GT is planar; no Euclidean range enters.
- **U and K** are reported separately; DA3 has no U regime.
- **Interpolation vs camera:** control B_k degrades the full view by exactly the up-sampling factor the zoom needed (same FoV, same K); 111 of 191 images needed no up-sampling at 1.5× (DIODE, ETH3D), giving a camera-only subset.
- **Consistency vs accuracy:** scale error and AbsRel of the zoomed view vs the full view on the same pixels are reported next to |Δ|.
- **Parity:** FoundationGeo vs V6's per-image record on this cohort: K within 0.3 %, U within ≈ 3 % (FoundationGeo's bundled solver, as its official `infer`, vs MoGe's); MoGe-2 ViT-L reproduces session 1 (|Δ| 0.105 vs 0.103).

## Results (k = 1.5 and 2; Δ = log median metric depth, zoom minus full, identical pixels; ideal 0)
| Model | Regime | k | mean abs Δ [95% CI] | mean Δ | ΔS | ΔZ | interp. control | no-upsampling abs Δ (n) | scale err full→zoom | AbsRel full→zoom | log f ratio (ideal) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moge2_vitb | U | 1.5 | 0.126 [0.106, 0.145] | -0.074 | -0.119 | +0.046 | 0.015 | 0.137 (111) | 0.135→0.213 (+58%) | 0.142→0.203 | 0.327 (0.405) |
| moge2_vitb | K | 1.5 | 0.070 [0.056, 0.082] | +0.009 | -0.119 | +0.130 | 0.007 | 0.088 (111) | 0.113→0.138 (+22%) | 0.133→0.166 | 0.405 (0.405) |
| moge2_vitb | U | 2 | 0.206 [0.178, 0.229] | -0.154 | -0.228 | +0.075 | 0.020 | 0.231 (111) | 0.138→0.291 (+111%) | 0.143→0.257 | 0.520 (0.693) |
| moge2_vitb | K | 2 | 0.105 [0.086, 0.120] | +0.033 | -0.228 | +0.262 | 0.009 | 0.133 (111) | 0.118→0.163 (+37%) | 0.138→0.207 | 0.693 (0.693) |
| moge2_vitl | U | 1.5 | 0.105 [0.085, 0.124] | -0.054 | -0.118 | +0.066 | 0.009 | 0.116 (111) | 0.127→0.196 (+54%) | 0.127→0.181 | 0.335 (0.405) |
| moge2_vitl | K | 1.5 | 0.063 [0.049, 0.072] | +0.018 | -0.118 | +0.138 | 0.004 | 0.085 (111) | 0.095→0.119 (+26%) | 0.105→0.133 | 0.405 (0.405) |
| moge2_vitl | U | 2 | 0.169 [0.139, 0.194] | -0.104 | -0.221 | +0.118 | 0.016 | 0.188 (111) | 0.132→0.262 (+99%) | 0.128→0.229 | 0.551 (0.693) |
| moge2_vitl | K | 2 | 0.107 [0.083, 0.124] | +0.044 | -0.221 | +0.266 | 0.008 | 0.143 (111) | 0.099→0.152 (+53%) | 0.109→0.178 | 0.693 (0.693) |
| metricanything | U | 1.5 | 0.107 [0.089, 0.123] | -0.020 | -0.088 | +0.069 | 0.010 | 0.119 (111) | 0.121→0.175 (+45%) | 0.126→0.173 | 0.361 (0.405) |
| metricanything | K | 1.5 | 0.075 [0.065, 0.083] | +0.016 | -0.088 | +0.105 | 0.006 | 0.085 (111) | 0.112→0.134 (+20%) | 0.123→0.143 | 0.405 (0.405) |
| metricanything | U | 2 | 0.160 [0.127, 0.187] | -0.060 | -0.177 | +0.118 | 0.014 | 0.183 (111) | 0.124→0.229 (+84%) | 0.127→0.212 | 0.584 (0.693) |
| metricanything | K | 2 | 0.113 [0.097, 0.128] | +0.032 | -0.177 | +0.211 | 0.008 | 0.131 (111) | 0.112→0.161 (+44%) | 0.124→0.174 | 0.693 (0.693) |
| foundationgeo | U | 1.5 | 0.149 [0.133, 0.163] | -0.094 | -0.017 | -0.081 | 0.012 | 0.169 (111) | 0.143→0.218 (+52%) | 0.138→0.193 | 0.290 (0.405) |
| foundationgeo | K | 1.5 | 0.083 [0.065, 0.097] | +0.006 | -0.017 | +0.021 | 0.006 | 0.112 (111) | 0.100→0.123 (+24%) | 0.105→0.135 | 0.405 (0.405) |
| foundationgeo | U | 2 | 0.232 [0.202, 0.254] | -0.177 | -0.036 | -0.144 | 0.017 | 0.269 (111) | 0.143→0.298 (+109%) | 0.138→0.254 | 0.466 (0.693) |
| foundationgeo | K | 2 | 0.127 [0.099, 0.151] | +0.040 | -0.036 | +0.074 | 0.009 | 0.171 (111) | 0.101→0.148 (+47%) | 0.107→0.178 | 0.693 (0.693) |
| unidepthv2 | U | 1.5 | 0.218 [0.183, 0.248] | -0.148 | +0.000 | -0.146 | 0.029 | 0.249 (111) | 0.194→0.329 (+69%) | 0.210→0.324 | 0.149 (0.405) |
| unidepthv2 | K | 1.5 | 0.121 [0.087, 0.146] | +0.011 | +0.000 | +0.013 | 0.012 | 0.162 (111) | 0.122→0.186 (+53%) | 0.160→0.263 | n/a (reports own estimate) |
| unidepthv2 | U | 2 | 0.361 [0.293, 0.421] | -0.244 | +0.000 | -0.243 | 0.079 | 0.430 (111) | 0.194→0.444 (+129%) | 0.206→0.417 | 0.207 (0.693) |
| unidepthv2 | K | 2 | 0.211 [0.158, 0.253] | +0.011 | +0.000 | +0.013 | 0.015 | 0.278 (111) | 0.124→0.260 (+110%) | 0.160→0.377 | n/a (reports own estimate) |
| da3metric | K | 1.5 | 0.070 [0.048, 0.088] | +0.020 | +0.405 | -0.385 | 0.008 | 0.098 (111) | 0.129→0.143 (+12%) | 0.132→0.142 | 0.405 (0.405) |
| da3metric | K | 2 | 0.110 [0.076, 0.136] | +0.041 | +0.693 | -0.647 | 0.012 | 0.154 (111) | 0.128→0.171 (+33%) | 0.136→0.173 | 0.693 (0.693) |

Figures: `figures/fig_E020_zoom_consistency.png`, `figures/fig_E020_pathways.png` (data JSON alongside). Per-image records: `experiments/E020_camera_consistency/records_*.jsonl`; summary: `analysis.json`, `summary.txt`.

## Preregistered gate (k = 1.5)
| Rule | Outcome |
|---|---|
| STOP if FoundationGeo mean |Δ| < 0.04 (U) | **not triggered** (0.149) |
| PROCEED if ≥ 2 non-MoGe-2 models have mean |Δ| ≥ 0.07 (U; K for DA3) **and** ≥ 25 % higher scale error on zoomed views | **met**: FoundationGeo (0.149, +52 %) and MetricAnything (0.107, +45 %); DA3-Metric fails (0.070, +12 %) |

Models were audited sequentially as authorised (FoundationGeo → DA3-Metric → MetricAnything decided the gate). Because FoundationGeo did not trigger the stop rule, UniDepthV2 — the remaining preregistered model and the only one with a self-prompting camera module — was then audited for the architecture question (it also meets both criteria: 0.218, +69 %). Downloads: 5.44 GB of the 7 GB allowance; none after UniDepthV2.

## What E020 establishes
1. **A camera-change failure mode exists in every audited checkpoint without intrinsics.** A 1.5× zoom (focal × 1.5, physical depth unchanged) changes metric depth on identical pixels by 0.10–0.22 log on average (five U-capable checkpoints), and the zoomed view's scale error rises 45–69 %. It is not an interpolation artefact (controls 0.009–0.029; |Δ| is larger on the 111-image no-up-sampling subset).
2. **It has two components.** (i) With the *true* focal, every model — including DA3 with its explicit focal pathway — still changes by 0.06–0.12 at 1.5× (0.11–0.21 at 2×): a per-image, context-dependent scale fluctuation common to all four families, with near-zero mean. (ii) Without intrinsics, MoGe-family models add a larger, *systematic* component: their focal estimates under-respond to zoom (log ratio 0.29–0.36 vs 0.405) and their metric depth drifts too near (mean Δ −0.02 to −0.15).
3. **Architecture matters for the systematic part.** DA3's explicit d·f/300 pathway keeps zoomed-view accuracy nearly intact given K (scale error +12 %, AbsRel 0.132 → 0.142), whereas the other models given the same K still lose 20–53 % (UniDepthV2 the most). In MoGe-2 the scale MLP and the relative pathway partially cancel (ΔS −0.12, ΔZ +0.05…+0.14); FoundationGeo's per-pixel scale field barely responds (ΔS −0.017) and leaves the correction to the solver-driven relative map. **FoundationGeo's focal-diverse training does not resolve the inconsistency** (it has the largest |Δ| in U), so the session-2 instruction to deprioritise zoom-consistency research if FoundationGeo resolved it does not apply.

4. **No audited architecture solves the unknown-camera component.** The focal estimate of every U-capable model under-responds to a 1.5× zoom: 37 % (UniDepthV2), 72 % (FoundationGeo), 81–83 % (MoGe-2 B/L), 89 % (MetricAnything) of the true log-focal change. UniDepthV2's explicit camera module is the *least* consistent. MoGe-2 is trained with FoV-crop augmentation (relative FoV 0.5–1.0, published config) and correct labels, yet remains inconsistent. The pattern matches a learned field-of-view prior plus the focal/scale ambiguity of a single image (a crop of a far scene resembles a full view of a nearer one): part of the inconsistency is plausibly Bayes-ambiguous, and enforcing consistency may trade accuracy (as the session-1 E013/E014 screens showed). A diagnostic one-parameter coupling of the scale pathway to the model's own focal change removes almost nothing (ViT-L |Δ| 0.105 → 0.103; `p3_coupling_check.txt`).
5. **Known intrinsics remove the systematic part** (mean Δ ≈ 0 for all models in K) and DA3's explicit-focal design converts them into nearly unchanged zoomed-view accuracy. The practical lever with evidence is *intrinsics availability* (optional K at inference, e.g. EXIF), not a new module.

## What E020 does not establish
- That fixing consistency improves accuracy on native images (session 1's E012–E014 found no local accuracy gain from a consistency loss on 140 images).
- That the failure matters on real long-focal cameras rather than synthetic zooms (crops change context as well as focal); FoundationGeo's published focal-coverage result is the external evidence that it does.
- Anything about Depth Pro / Depth Pro 2 or Metric3D v2 (not audited).
- How much of the inconsistency is learnable (teacher excess) versus ambiguous (Bayes residual); only a training experiment at realistic data diversity can separate them.
