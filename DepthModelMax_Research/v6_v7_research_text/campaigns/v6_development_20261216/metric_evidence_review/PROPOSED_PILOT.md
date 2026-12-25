# Proposed pilots: additional sources of metric evidence for V6

**Status: proposal only.** Nothing here has been implemented, launched or downloaded. Every pilot needs explicit authorisation (downloads, any installs, MPS use) and must not run alongside another compute-intensive job (AGENTS §3).
Background, evidence labels, the exposure matrix and the physical-evidence specification are in `METRIC_EVIDENCE_REPORT.md`; model facts in `MODEL_FEASIBILITY.csv`. IDs below (`PA`, `PB`, `PC`) are new and cannot collide with `V6xx`, `V6S2-xx` or `ITR-xx`.

Purpose: an alternative V6 development path if the primary session establishes that calibration, focal consensus and consistency training are insufficient. It preserves V6 (the head, `D = D0·e^ŷ` and `V6Estimator` are unchanged; evidence enters as a decision-layer prior) and proposes no new generation.

## 0. Summary

| Rank (potential accuracy × transfer) | Pilot | Source of information | New downloads | Compute (estimate) | Execution order |
|---|---|---|---|---|---|
| 1 | **PB: object-size physical evidence** | external size priors + image-derived extents (GroundingDINO, SAM 2.1, Qwen3-VL-2B, foundation point maps) | 6.1 GB (7.0 GB with the optional floor segmenter; +4.6 GB if the 4B VLM replaces the 2B) | ≈ 4–6 h of compute over its arms (estimate), plus reruns | 2nd (gate after the audit) |
| 2 | **PA: independent perspective calibration + gravity** | GeoCalib, AnyCalib (+ Depth Pro 2 focal already cached) | 1.40 GB | 1–2 h | **1st** (cheapest; prerequisite for PB in unknown-camera mode) |
| 3 | **PC: independent metric lineage** | Depth Pro 2 (cached), Depth Anything V2 Metric; conditional MapAnything / UniDepthV2 / DA3 | 2.68 GB (+4.9 GB conditional) | 0.5–1 h (+ decision) | 3rd (the free part first) |

Ledger arithmetic [estimate]: PA 1.40 + PB 6.1–7.0 + PC 2.68 = **10.2–11.1 GB** against 14.68 GB remaining in `download_ledger.json` at its last write (30 GB campaign limit; the primary session may consume some of it). The 4B VLM (+4.6 GB) and the conditional MapAnything arm (+4.9 GB) do not both fit; neither is requested now.
If a single authorisation is granted, I would ask for: GeoCalib + AnyCalib (1.4 GB), GroundingDINO-base + SAM 2.1-large (1.8 GB), Depth Anything V2 Metric (2.7 GB): **5.9 GB**, enough to run PA, PC1 and the audit gate of PB.

Expected effects are small individually (see report §1). The pilots exist to find out which, if any, source carries transferable metric information; a failed pilot is a valid result.

---

## 1. Shared protocol (identical for all three)

**P0 — before anything runs (no GPU, no download):**
1. Write the hypotheses, thresholds (this document's criteria tables) and the vocabulary/priors table to `pilot_<id>/PREREG.md`; record SHA-256. Nothing may be changed after the first dev result is seen.
2. Snapshot or commit the code used (`code_identity()` of the V6 package must be recorded; the V6 working tree currently has uncommitted modules — they must be committed or snapshotted first, by the owner or the primary session, not by this review).
3. Compute the baselines B0–B3 out-of-fold by family (report §5 T0) from the primary session's saved per-view LOFO predictions; do not retrain anything inside the pilot.
4. Run the analysis-power check: re-run `src/a04_power_sim.py` style injection with the pilot's *actual* availability mask; if the planned gate has power < 0.5 for the target effect (ρ = 0.4), say so in PREREG and make the partial-correlation test the primary gate.
5. Partitions: train+dev buckets only. `confirm` never; `final` never. Group = scene group (ARKit visit, SUN proxy session, AV2 log, TUM sequence) as in the session-2 pre-registration. Adequate families: ARKit, SUN kv1, SUN kv2, AV2 ring, SUN RealSense. Unresolved (descriptive only): Xtion, TUM fr1/fr2/fr3.
6. Regimes: **U (unknown intrinsics) primary, K secondary**; raw (no alignment). State the protocol beside every number.
7. Foundations: ViT-L and FoundationGeo are the gate; ViT-B reported (session-2 gate rule 7).

**Tests (report §5):** T1 partial correlation (cluster bootstrap, 2,000 resamples) → T2 frozen-feature control with negative controls → T3 LOFO/LODO → T4 matched scene-disjoint comparisons → T5 full-map metrics on 150 dev views → T6 recognition-vs-transfer decomposition, with the global rejection rules R-A…R-F.

**Logging (each pilot):** `config.json`, per-view records (`view_id, family, group, regime, cue, cue_sd, flags, …`), `results.csv`, stdout/stderr streamed to files, ledger entries appended for every download, `events.jsonl` lines, and a note of CPU/MPS fallbacks and numerical comparisons (CPU vs MPS on 20 views) before any MPS-based number is used (AGENTS §3).

**Exposure stratification (report §3.1):** results are always split into (i) all families, (ii) families *clean for the foundations* (SUN RGB-D, TUM), (iii) families exposed to the foundations (AV2, ARKit). A source is credited on a family only if the source itself is not exposed to it.

---

## 2. Pilot PB (rank 1): object-size physical evidence

### 2.1 Question and hypotheses

Do object sizes measured on the foundation's own point map, combined with *external* size priors, predict the oracle log scale of frames where the V6 features and the V6 head cannot?

- **HB1 (reliable dimensions)**: ≥ 6 vocabulary categories pass the GT-measured audit gate on training families (|bias| ≤ 0.10, log-sd ≤ 0.20, ≥ 30 instances, cross-family bias spread ≤ 0.08).
- **HB2 (availability)**: ≥ 50 % of indoor (ARKit/SUN/TUM) views have ≥ 1 valid anchor, ≥ 25 % have anchors from ≥ 2 categories.
- **HB3 (information)**: in the K regime, the within-family partial correlation ρ(m̂, y*_K | B) on cue-available views has lower CI ≥ 0.15 and point value ≥ 0.30 in ≥ 3 of the 4 adequate indoor families (ARKit, kv1, kv2, RealSense), for ViT-L and FoundationGeo; and the cue's total error τ_tot (sd of m̂ − y*_K on available training views) ≤ 0.18 (ViT-L) / ≤ 0.27 (ViT-B, FoundationGeo). *Basis:* report §1 item 4 and `data/a07_cue_noise_budget.csv`.
- **HB4 (transfer)**: with all parameters fitted on the other families, the LOFO aggregate change (all views, fallback to baseline where no cue) is ≤ −5 % versus the foundation **and** ≤ −3 % versus max(B1, B2) with a CI excluding 0; ≥ 60 % of adequate families improve; none regresses by more than +3 %. U-regime numbers are secondary until PA has passed or the solver-only joint model is used.
- **HB5 (not recognition)**: R-C does not fire (family-demeaned ρ ≥ 0.5× pooled; the shuffled and other-frame controls keep < 50 % of the gain).

### 2.2 Rejection criteria (frozen)

Reject the size cue as a metric source on these data if any holds: fewer than 4 categories pass the audit; τ_g (irreducible common error) > 0.18; HB3 fails in ≥ 2 adequate families; the other-frame-same-visit control reproduces ≥ 50 % of the gain (the cue is a visit-level prior, not frame evidence). Keep it as a diagnostic only.

### 2.3 Arms

| Arm | Description | Regime | Needs |
|---|---|---|---|
| PB-0 | **Prior audit with GT geometry** (diagnostic, training families only): measured category sizes vs table values (report §6.2) | – | detector + segmenter |
| PB-1 | Table priors (P-ext), foundation point maps, closed vocabulary (~35 phrases), Tier T1–T3 | K | + dense point maps |
| PB-2 | PB-1 with unknown intrinsics: joint (ℓ, δ) per report §6.9 using solver bias/variance; later with PA's consensus | U | + PA outputs (optional) |
| PB-3 | P-emp: priors re-fitted on training-family measurements (shows how much of a pass is dataset-fitted) | K, U | PB-0 |
| PB-4 | VLM arm on a 600-view subset: (a) elicit priors for the vocabulary and compare with the table; (b) open-vocabulary anchor proposals + verification of endpoints; (c) a *direct* VLM query "distance to the nearest/farthest wall, camera height, room size in metres" logged as a scalar cue (hypothesis: weak) | K, U | Qwen3-VL-2B |
| PB-5 | Camera-height/support-plane sub-arm: gravity (GeoCalib or floor normal) + floor mask → h_c cue with τ_c ≥ 0.2 | K, U | PA gravity or Mask2Former |

Subsets: indoor = all ARKit (669), SUN (651), TUM (221) train+dev views; AV2 = 300 views stratified by slot and log (secondary because of its support dependence and low headroom); VLM subset 600 = ARKit 240, SUN 200 (kv1 50, kv2 90, RealSense 40, Xtion 20), TUM 60, AV2 100.

### 2.4 Implementation steps (files under `metric_evidence_review/pilots/pb/`, to be created at execution time)

1. `b01_prereg_vocab.py`: emit the frozen vocabulary, dimension tags (height/horizontal), tiers, (μ_c, τ_c, π_c) with citations → `vocab.json` + SHA-256. Table values come from standards/anthropometrics (report §6.2), not from the datasets.
2. `b02_dense_geometry.py`: re-run ViT-L and FoundationGeo with batch size 1 on the pilot views (the session-1 cache holds only the 2,048 GT-sampled pixels), store a half-resolution point map (float16), the solver focal, and depth at f_u·e^{±0.03} (the existing 1-D shift re-solve). Use the existing foundation/solver wrappers read-only; log MPS fallbacks.
3. `b03_detect_segment.py`: GroundingDINO-base boxes for the vocabulary (three prompts of ≤ 256 tokens), SAM 2.1-large masks; keep masks as bit-packed arrays; record counts and confidences. Optional Mask2Former floor mask.
4. `b04_audit.py`: PB-0. Category statistics on training families with GT depth and K; apply the gate; write `audit.csv` and the decision.
5. `b05_measure.py`: extents per report §6.4; elasticities a_j; per-object JSONL.
6. `b06_fuse.py`: robust joint solver (report §6.9) with leave-one-family-out parameter fitting; per-view records (report §6.11 schema).
7. `b07_evaluate.py`: T0–T6, CIs, tables, figures (data saved beside each figure).
8. `b08_vlm_arm.py`: Qwen3-VL-2B prompts (JSON output, temperature 0), response caching, parsing failure counts reported (not silently dropped).

Engineering size [estimate]: 700–900 lines, 4–6 working days including tests (synthetic scenes with known object sizes for the extent code; regression tests for any defect found).

### 2.5 Resources [estimate unless marked]

| Item | Amount | Basis |
|---|---|---|
| Downloads | GroundingDINO-base 0.93 GB, SAM 2.1-large 0.90 GB, Qwen3-VL-2B 4.26 GB (+ optional Mask2Former 0.87 GB) = 6.1–7.0 GB | HF metadata [verified-web] |
| Disk | ≈ 8–9 GB scratch (weights + 0.6–1 GB point maps) | – |
| Dense geometry | 2 foundations × ≈ 1,840 views × 1–1.5 s ≈ 1.0–1.5 h | campaign measured ViT-L at 0.85 s/image (MPS, 1,800 tokens) |
| Detect + segment | ≈ 3 s/view × 1,840 ≈ 1.5 h | no measurement; MPS speed of GroundingDINO/SAM 2.1 untested |
| VLM arm | 600 views × 6–12 s ≈ 1–2 h | no measurement; 2.1 B bf16 on MPS |
| Peak memory | ≤ 12 GB | 32 GB machine |
| Installs | none expected (transformers 4.57.6 has all classes); confirm that `Sam2Model`/`GroundingDinoForObjectDetection` run on MPS with CPU fallback | import test done; execution untested |
| Authorisation needed | downloads; MPS jobs | – |

### 2.6 What it decides

Pass → V6 gets an *external-information* prior that is independent of the dataset mixture (the only source with that property); fusion is decision-layer, ~20 fitted scalars. Fail at the audit gate → "reliable object dimensions cannot be obtained at the needed precision with these tools on these data" (a clean negative). Fail at HB3/HB4 → cue is present but not strong enough; record τ_g and availability for the future multi-camera GPU campaign.

---

## 3. Pilot PA (rank 2): independent perspective calibration and gravity

### 3.1 Question and hypotheses

Do calibrators that use perspective cues (no metric-depth supervision, camera-agnostic training) supply focal evidence that is independent of, and more transferable than, the foundations' point-map solvers; and do they supply gravity for PB?

- **HA1 (independence)**: |corr(δ_cal, δ_solver)| ≤ 0.5 for both solvers (ViT-L, FoundationGeo) in ≥ 4 of the 5 adequate families, and each calibrator's per-family bias spread ≤ 0.05 (log f). δ = log f_est − log f_true on original views, converted to the MoGe normalised-focal convention.
- **HA2 (accuracy)**: with bias and weights fitted on the training families (inverse-variance with the full error covariance), the LOFO consensus has log-focal RMSE ≤ 0.8× the best single estimator in ≥ 4/5 families (existing data point: ViT-L/FG solver errors correlate 0.04; consensus RMS 0.053 vs 0.062 [measured-V6]).
- **HA3 (metric payoff)**: recomposing the base depth at the consensus focal improves raw U-regime AbsRel by ≥ 3 % aggregate versus each foundation's own solver (ViT-L, FoundationGeo), CI excluding 0, ≥ 60 % of adequate families improving, none regressing > 3 %; and ρ(ê_cam, y*_U − B1) lower CI ≥ 0.10 on ARKit. *Expectation* −1…−4 %; ceiling with perfect focal −15 % (ViT-B), −18 % (ViT-L), −22 % (FoundationGeo) on ARKit [re-analysis, A02].
- **HA4 (gravity)**: gravity uncertainty < 3° on ≥ 85 % of indoor views; if it holds, gravity is released to PB.
- **HA5 (zoom)**: under centred crops with scale factor k ∈ {0.75, 0.6} on 300 dev views, the calibrator's focal change tracks log(1/k) with RMSE ≤ 0.08, versus the MoGe solver's reported RMSE ≈ 0.20 under zoom [measured-V6 V603].

### 3.2 Rejection

HA1 fails → the calibrators are redundant; do not fuse. HA2 or HA3 fails for both foundations → retire them as a *metric* source; keep gravity only if HA4 holds. If the primary session's ITR-05 already shows a consensus gain ≥ 3 % for the existing models, restrict PA to GeoCalib gravity and one independent focal estimate.

### 3.3 Arms

- **PA-0 (free, CPU only)**: Depth Pro 2's focal (`manifests/dp2focal.jsonl`, 581 dev AV2/SUN views) as a third estimator; evaluate HA1/HA2 on those views. No download, no inference.
- **PA-1** GeoCalib (pinhole variant) on all 2,816 train+dev views; **PA-2** AnyCalib (`anycalib_pinhole`; `anycalib_gen` for the crops); **PA-3** fusion; **PA-4** zoom test (HA5); **PA-5** gravity audit.

### 3.4 Implementation steps (files under `pilots/pa/`)

1. `a01_extract_calibrators.py`: run each calibrator on the *original* image in the orientation the foundations saw; store pixel focal, image size, normalised-focal conversion (using the repo's `moge_focal` convention read-only), gravity, uncertainty; JSONL, incremental, with failures listed.
2. `a02_focal_consensus.py`: per-LOFO-fold bias, covariance and weights from training units only (report §6 / theory-review formulation G).
3. `a03_recompose_eval.py`: base depth at the consensus focal from the cached `logD_grid` (±0.3 log), **reporting and excluding clipped views** as ITR-05 prescribes; paired cluster bootstrap versus the own-solver baselines and B1.
4. `a04_zoom_test.py`: centred crops via a thin new centred-crop helper (the existing session-1 crop utility uses random offsets, which misspecifies MoGe's centred-principal-point solver; theory review §3.4); calibrator focal change vs log(1/k).
5. `a05_stats.py`: T1–T6.

Engineering [estimate]: 300–450 lines, 1.5–2 days.

### 3.5 Resources [estimate unless marked]

| Item | Amount | Basis |
|---|---|---|
| Downloads | GeoCalib pinhole 116 MB + AnyCalib `anycalib_pinhole` 1.28 GB = 1.40 GB (+1.28 GB if `anycalib_gen` is also needed) | GitHub release assets [verified-web] |
| Compute | GeoCalib ≈ 0.3–1.5 s/view (CPU or MPS); AnyCalib ViT-L at ~320² ≈ 0.2–0.6 s/view → 1–2 h for 2,816 views | no measurement; paper reports 25 ms on an RTX 4090 for AnyCalib |
| Memory / disk | < 8 GB; +1.5 GB | – |
| Installs | **`kornia`** (GeoCalib dependency, absent from the shared env) needs authorisation or vendoring; AnyCalib needs a `from __future__ import annotations` patch (as done for FoundationGeo in session 1) | pyproject/requirements [verified-web] |

### 3.6 What it decides

Pass → a camera-agnostic focal and gravity source; likely modest gain, but it also makes PB's unknown-camera form well-posed. Fail (redundancy or no payoff) → evidence that focal error is not the transferable bottleneck and that effort belongs in scale evidence (PB) or in data diversity.

---

## 4. Pilot PC (rank 3): independent metric lineage

### 4.1 Question and hypotheses

Does a metric-depth estimator with a different training mix and objective provide implied scale corrections whose errors are independent enough of ViT-L + FoundationGeo to improve the unlearned ensemble, with coefficients that transfer?

Existing evidence (free, [re-analysis, A03], in-domain head, 581 dev views): Depth Pro 2's implied correction has partial ρ 0.34 [0.19, 0.46] given the ViT-L head, CV ΔAbsRel −1.0 %; its leave-one-domain-out coefficient fusion gives −3.3 % geometric mean (4/5 domains), together with FoundationGeo −4.2 %. This is hypothesis-generating only (3–5 groups in several domains).

- **HC1 (independence/accuracy)**: on clean strata, κ = corr(y*_B, y*_ens) ≤ 0.4 and sd(y*_B) ≤ 2× sd(y*_ens), where ens = ViT-L + FoundationGeo log-mean. (Combination table `data/a01_cue_combination_table.csv`: at κ = 0.3 a cue with error 2× the existing one gives only 2 % sd reduction; at κ = 0 it gives 11 %.)
- **HC2 (information)**: ρ(c_B, y* | ens, B1) lower CI ≥ 0.15 in ≥ 3/5 adequate families.
- **HC3 (transfer)**: LOFO coefficient fusion into the ensemble improves the aggregate by ≥ 3 % versus the ensemble, CI excluding 0, ≥ 60 % of families improving, none regressing > 3 %.

Reject if HC1 or HC3 fails on the clean strata (SUN RGB-D and TUM for any source exposed on AV2/ARKit; all families for sources with no exposure).

### 4.2 Arms

- **PC-0 (free, CPU only; partly done as A03)**: extend A03 to the ensemble baseline and report HC1–HC3 for Depth Pro 2 on its 581 cached dev views.
- **PC-1 (runs in the shared env)**: Depth Anything V2 Metric Indoor-Large for ARKit/SUN/TUM, Outdoor-Large for AV2, via transformers `DepthAnythingForDepthEstimation`; cue = median of (log D_DAv2 − log D_ens) at the cached 2,048 pixel locations (bilinear sampling of the dense output). The indoor weights' licence must be confirmed first (the HF API response had no licence field).
- **PC-2 (conditional, requires an owner decision on environment)**: MapAnything-Apache (Python ≥ 3.10 + uniception etc.) on a 1,200-view subset, also giving independent intrinsics for PA. The shared env is Python 3.9 and no new venv is permitted; so either a separate approved environment, or a Linux/CUDA machine.
- **PC-3 (conditional)**: UniDepthV2-L and DA3-Metric on SUN RGB-D and TUM only (clean strata), paired with PA's focal for DA3 (it needs a focal).

### 4.3 Implementation steps (`pilots/pc/`)

1. `c01_free_dp2_ensemble.py` (CPU): PC-0.
2. `c02_extract_dav2.py`: dense depth, sampled at cached `yx`; fixed 518-px short side; incremental output.
3. `c03_cue_stats.py`: T1–T6 with κ and the optimal-combination check.
Engineering [estimate]: 200–350 lines, 0.5–1 day for PC-0/PC-1.

### 4.4 Resources [estimate unless marked]

PC-1: 2 × 1.34 GB = 2.68 GB download; ~0.5–1.0 s/view → 25–50 min for 2,816 views; < 6 GB memory. PC-2: 4.91 GB + environment + unknown speed (not estimated). PC-0: none.

### 4.5 What it decides

Pass → a parameter-light unlearned fusion path (the best-transferring mechanism in V6 so far) gains a third member. Fail → the ViT-L + FoundationGeo ensemble is the practical limit of lineage averaging; remaining headroom needs external information (PB).

---

## 5. Decision logic across the pilots

| Outcome | Consequence for V6 |
|---|---|
| PB passes HB1–HB4 | adopt decision-layer size evidence as the transferable component; the V6 head, if retained, becomes the prior with an LOFO-calibrated amplitude; run a one-shot confirmation only after freezing |
| PB fails at the audit | stop size evidence; keep PA/PC findings; the data-diversity blocker remains the main limit |
| PA passes, PB fails | ship a calibrated focal-consensus + ensemble + amplitude path; modest, transferable |
| PA fails (redundant) | drop calibrators as a metric source; gravity only |
| PC passes | add the lineage member to the unlearned ensemble before any learned step |
| All fail | recommended deployable system remains the unlearned ViT-L + FoundationGeo ensemble (with LOFO-calibrated constant/amplitude); metric evidence beyond the foundations is **not** supported by these data and tools; larger or newer frozen encoders are not recommended |
| Any pass on exposed families only | label "exposed-family evidence"; no cross-domain claim; needs a new cohort with group ids and a pre-registered protocol (AGENTS §10) |

## 6. Authorisations and prerequisites

1. Downloads (ledger-tracked): PA 1.40 GB; PB 6.1 GB (7.0 GB with Mask2Former); PC 2.68 GB. The 4B VLM (+4.6 GB) and MapAnything-Apache (4.91 GB) are not requested.
2. Installs: `kornia` for GeoCalib (or approval to vendor it); no other new package expected for PA/PB/PC-1. AnyCalib needs a source patch recorded in a manifest.
3. MPS workloads, one at a time, with CPU-vs-MPS numerical checks on 20 views per model.
4. Licence confirmations before use: Depth Anything V2 Metric Indoor (not shown by the API), GeoCalib weights (repo licence assumed), Mask2Former weights ("other").
5. Committed or snapshotted V6 source (the working tree has uncommitted `robust.py`, `s2cohort.py` and edits to `cache.py`/`pipeline.py`).
6. A decision, by the owner, on MapAnything/UniDepthV2/DA3 (environment) and on SAM 3 / gated weights (manual HF approval; not to be bypassed).

## 7. Explicitly not proposed

- Larger/newer frozen encoders as feature probes (DINOv3, VGGT tokens): V6 already shows token features act as camera-family and dataset recognition; the control arm T2 can include the tokens of any model that is run anyway, at no extra cost.
- SAM 3 locally (Python ≥ 3.12, CUDA, gated), MoGe-3 (same lineage; unsupported on macOS), Metric-from-Human (A100 + inpainting + needs K), human-mesh models (coverage), Perspective Fields and WildCamera (redundant or heavy stack), a V7.
