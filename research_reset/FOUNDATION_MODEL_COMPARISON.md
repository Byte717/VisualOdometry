# Foundation model comparison

Three evidence sources are kept separate and never mixed in one ranking:

| Tag | Source | Hardware | Data |
|---|---|---|---|
| **[LAMBDA]** | Historical V4/V5 records, `DepthModelMax_Research/benchmarks/` (per-image JSON re-analysed in H001) | RTX 3090 | exposed benchmarks (HAMMER 775 images / 29 scenes; DDAD 1,000 images) |
| **[V6]** | V6 campaign records (archive) | Apple M5 | 2,816 train/dev views, 5 adequately sampled families (ARKitScenes, AV2, SUN kv1/kv2/RealSense) |
| **[MAC-NEW]** | This session, E001 (`experiments/E001_foundation_diagnostics/`) | Apple M5, MPS fp32 | V5 macOS cohort minus 9 ETH3D images in V6-locked scenes (`manifests/LOCKED_PARTITION_DISCLOSURE.md`): **191 exposed images**; scene groups NYU 40, DIODE-in 3, ETH3D 10, KITTI 28, DIODE-out 3 |

Protocol unless stated: common input (short side 384), raw metric AbsRel, mean over images within a domain, *composite* = geometric mean of per-domain means. U = unknown intrinsics (model's own focal), K = known focal supplied. All these datasets are on the AGENTS.md exposed list; nothing here is a zero-shot claim, and no research_reset candidate is ranked on these numbers.

## 1. Locally runnable models (no downloads were made)
| Model | Local weights | Status |
|---|---|---|
| MoGe-2 ViT-L (normal) | `models/v5_continuation/hf_cache/.../model.pt` (1.32 GB) | runs; reproduced V5 numbers |
| MoGe-2 ViT-B (normal) | `models/v4_a1/pretrained/model.pt` (419 MB) | runs |
| V4-A1, V5 exports | `models/v4_a1/export`, `models/v5_continuation/exports` | available, not re-run |
| FoundationGeo-1.1, Depth Pro 2, GeoCalib | deleted at V6 closeout (checksums in the archive's `DELETION_LEDGER.json`) | **not runnable without re-download** |
| DA3-Metric, UniDepthV2, Metric3Dv2, MoGe-3 | never stored locally | historical Lambda records only |
| MetricAnything | never evaluated by the project | **unknown / not measured** |

## 2. New MacBook measurements (E001) [MAC-NEW]
| Model | Composite raw U | Composite raw K | Oracle global scalar (U) | Median-aligned (U) | Latency 1800 tok (MPS fp32, median) | MPS driver memory (max) |
|---|---|---|---|---|---|---|
| MoGe-2 ViT-B | 0.1403 | 0.1264 | 0.0474 | 0.0519 | 0.37 s | 2.9 GB |
| MoGe-2 ViT-L | **0.1216** | **0.1012** | 0.0418 | 0.0454 | 0.80 s | 3.8 GB |

Reproduction against the V5 macOS D001 run on the same 200 images and protocol (all 200 used here only because D001 used them; on all 200, ViT-L composite U 0.1184, K 0.0997): per-image median |ΔAbsRel| 0.0007 (ViT-L) / 0.0009 (ViT-B); V5 composites 0.1186 (U) / 0.1000 (K) for ViT-L. Latency includes the focal/shift solve; it is MacBook latency and is not comparable with A100/3090 numbers.

Per-domain (ViT-L, U, 191 images): NYU 0.068, DIODE-in 0.195, ETH3D 0.125, KITTI 0.103, DIODE-out 0.156. Under K: 0.056, 0.142, 0.110, 0.089, 0.137 (`experiments/E001_foundation_diagnostics/summary.txt`).

## 3. Historical cross-family comparison (H001 re-analysis of Lambda per-image records) [LAMBDA]
`experiments/H001_historical_crossmodel/summary.txt`, `figures/fig_model_error_correlation.png`, `figures/fig_scale_vs_shape.png`.

**HAMMER, known K (775 images, 29 scenes)**
| Model | Raw AbsRel | Median-aligned | mean \|log-scale err\| | mean log-scale bias | Share removed by median scale |
|---|---|---|---|---|---|
| MoGe-2 ViT-B | **0.187** | 0.050 | **0.143** | +0.103 | 0.73 |
| MoGe-2 ViT-L | 0.259 | 0.044 | 0.175 | +0.160 | 0.83 |
| MoGe-3 ViT-L | 0.244 | 0.043 | 0.173 | +0.157 | 0.82 |
| MoGe-3 ViT-G | 0.322 | 0.037 | 0.225 | +0.217 | 0.89 |
| UniDepthV2-L | 0.378 | **0.036** | 0.292 | +0.292 | 0.90 |
| DA3-Metric-L | 0.199 | 0.045 | 0.159 | +0.154 | 0.77 |
| Metric3Dv2-L | 0.327 | 0.045 | 0.261 | +0.261 | 0.86 |

**DDAD, known K (1,000 images; no scene grouping available)**
| Model | Raw | Aligned | \|log-scale\| | Share removed |
|---|---|---|---|---|
| MoGe-2 ViT-L | 0.128 | 0.110 | 0.077 | 0.14 |
| MoGe-3 ViT-G | 0.121 | 0.102 | 0.078 | 0.16 |
| UniDepthV2-L | 0.137 | 0.118 | 0.070 | 0.14 |
| DA3-Metric-L | 0.125 | 0.126 | **0.052** | −0.01 |
| Metric3Dv2-L | **0.092** | **0.082** | 0.055 | 0.11 |

DA3-Metric was trained on DDAD **[P]** and Metric3D's mixture includes driving data that may include DDAD **[K]**; their DDAD advantage is therefore not a zero-shot advantage.

**Earlier consolidated table** (strategic review §2.9, raw AbsRel, common protocol): no model dominates — KITTI-K best Metric3Dv2 (0.052), ETH3D-K best MoGe-3 L (0.095), iBims-K best DA3 (0.073), DIODE-out-K best Metric3Dv2 (0.220), HAMMER-K best DA3 (0.199; MoGe-2 ViT-B 0.187 even better).

## 4. Are the models complementary? (measured, not assumed)
| Question | Evidence | Answer |
|---|---|---|
| Do scale errors correlate across *architecture families*? | HAMMER: pairwise Pearson of per-image log-scale error median **0.84 (K) / 0.85 (U)**, min 0.65 / 0.79; within-scene median 0.64–0.69 [LAMBDA] | Strongly shared indoors |
| Outdoors? | DDAD-K: median 0.36 (min 0.27) [LAMBDA] | More complementary, but confounded by DDAD training exposure of DA3/Metric3D |
| ViT-B vs ViT-L (same family) | corr of y\* 0.72 pooled (0.62–0.82 per domain; 191 images) [MAC-NEW] | Shared |
| ViT-L vs FoundationGeo | 0.68 (U) / 0.72 (K) [V6] | Shared |
| Scale-good vs shape-good specialisation | HAMMER: UniDepthV2 has the best shape (0.036) and the worst scale; MoGe-2 ViT-B the best scale and a mediocre shape [LAMBDA] | **Yes, specialisation exists**, but shape error is 5–10× smaller than scale error indoors, so shape specialisation has little leverage on raw AbsRel |
| Does averaging all models help scale? | HAMMER-K all-member committee \|log-scale\| **+35 % worse** than the best single model (shared positive bias); best post-hoc pair −2.4 %; U regime best post-hoc triple −25 % (selected on the same data — optimistic) [LAMBDA] | Committee gains are small and unstable; selection on the test set is not a valid estimate |
| Oracle per-image routing | HAMMER-K 0.088 vs best single 0.143 [LAMBDA] | Large but not deployable; V6 showed routers do not learn it |

**Conclusion.** Complementarity is weak where scale dominates (indoor) and partly confounded by training exposure outdoors. Teacher specialisation exists mainly for *shape*, the smaller error component. Candidate C (multi-teacher distillation) is therefore not the primary direction (see ARCHITECTURE_CANDIDATES.md).

## 5. Choice of base model
| Criterion | MoGe-2 ViT-L | FoundationGeo | MetricAnything (MoGe-2 init) | DA3-Metric | UniDepthV2 |
|---|---|---|---|---|---|
| Open weights | yes | yes (MIT) | yes (licence not verified) | yes (Apache-2.0, project record) | yes (licence not verified) |
| Open **training code** for an identically trained baseline | **yes** (pinned copy contains `train_moge12.py`, losses, dataloader) | not verified | not verified | partial | yes [K] |
| RGB-only metric inference | yes | yes | yes | no (needs K) | yes |
| Locally runnable now | **yes** | needs 1.2 GB re-download | needs download | needs download | needs download |
| Measured V6 LOFO composite (U) | **0.1009** | 0.1088 | not measured | — | — |
| Published 7-benchmark mean AbsRel | 15.7 | **14.8** | not read | — | — |
| Architecture transfer | reference | MoGe-like (same insertion point) | MoGe-2 derivative | different | different |

**Decision:** build on **MoGe-2 ViT-L** (with ViT-B for ablations, exactly as MoGe-2's own ablations), because it has the complete public training recipe needed for an identically trained baseline, is reproduced locally, and was the best single model on the V6 LOFO cohort. **FoundationGeo-1.1** is the designated transfer target for the second stage of the pilot: the modification is inserted at the same point (fused encoder map / scale readout), so the result can be checked on the strongest published MoGe-family model.
