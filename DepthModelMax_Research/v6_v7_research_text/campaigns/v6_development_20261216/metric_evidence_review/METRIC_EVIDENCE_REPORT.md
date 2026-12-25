# V6 — Independent Metric Evidence Feasibility Study

Written 2026-12-17 by an independent reviewer, in parallel with the active experimental session. Everything here is new and lives in `metric_evidence_review/`.

**What I did.** I read the V6 records (development report, session-2 state, pre-registration, the Opus theory review and its `ITR-xx` proposals, session-2 result tables) and re-analysed *saved per-view outputs*. I checked candidate models against their official repositories, Hugging Face metadata, licences and papers, **without downloading any weights**.
**What I did not do.** I did not edit any V6 source, cache, manifest or shared state file. I did not train or run a neural network, use MPS, install a package, download a dataset or weights, commit, or touch `confirm`/`final` data. All Python was CPU-only NumPy/pandas/SciPy/Matplotlib (`python -B`, so no bytecode was written next to shared code). Nothing in this folder has been run on a new model.

| Label | Meaning |
|---|---|
| **[measured-V6]** | A number from the session-1/2 records (CSV/JSON/log), quoted as found. |
| **[re-analysis]** | A new CPU computation in this folder on existing saved outputs (scripts `src/a01`–`a07`; data in `data/`). Dev/train buckets only. |
| **[verified-web]** | A fact read from a primary source (GitHub API, Hugging Face API, arXiv text, README, LICENSE) on 2026-12-17. |
| **[inference]** | A deduction from verified facts; the deduction is shown. |
| **[estimate]** | A planning number (runtime, effect size) with its basis; not a measurement. |
| **[hypothesis]** | Not established. |

Deliverables: this report, `MODEL_FEASIBILITY.csv` (29 rows, 26 columns), `PROPOSED_PILOT.md`. Figure: `figures/f1_headroom_and_power.png` (data: `data/a04_power_sim_arkit.csv`, `data/a01_headroom_by_family.csv`).

---

## 1. Executive summary

1. **There is a lot of scale error to find, but the current features cannot find it.** On ARKitScenes (669 train+dev views, 223 visits) the oracle global scale cuts AbsRel from 0.107 to 0.028 (ViT-B, unknown camera), from 0.073 to 0.021 (ViT-L) and from 0.131 to 0.026 (FoundationGeo). That is 71–80 % of the error [re-analysis, A01]. The session-1 head's within-family correlation with the oracle is 0.04–0.13 here [re-analysis]. So the missing ingredient is information, not capacity.

2. **Verified fact the campaign records list as "unknown": both MoGe-2 and FoundationGeo were trained on Argoverse 2 *and* ARKitScenes.** MoGe-2's training table lists Argoverse2 (7.1 % weight, metric) and ARKitScenes (8.3 %, metric); FoundationGeo's Table 1 lists Argoverse2 (1.5 M frames) and ARKitScenes (441 K). Neither lists SUN RGB-D or TUM [verified-web]. So AV2 and ARKit are *exposed* datasets for the foundations (SUN RGB-D and TUM look unexposed). Consequences: (a) the large ARKit scale scatter (sd of y* 0.08–0.14 log) is error on a dataset whose images the foundations were trained on, so it is unlikely to be removed by more of the same kind of supervision (caveat: V6 scores against FARO-based depth, which may differ from the labels used in the foundations' training; MoGe-2's table tags ARKitScenes as SfM-derived, FoundationGeo's as metric); (b) any new source whose training data is *disjoint* from the foundations' is genuinely independent evidence on AV2 and ARKit, and a source that shares that exposure (UniDepthV2, Depth Anything 3 both train on AV2 and ARKit) is not; (c) cross-domain claims must be stratified by exposure (Section 5).

3. **The scale error is frame-level, not scene-level.** Only 13–26 % of the variance of y* on ARKit lies between visits (ICC by visit 0.13–0.26 U, 0.14–0.24 K); 74–87 % is frame-to-frame inside a visit [re-analysis, A01]. Capture orientation (portrait/landscape, ARKit `sky_direction`) explains ≤ 1.8 % [re-analysis, A05]. Therefore a *per-visit* cue (a typical camera height, a room-type prior) cannot explain more than about ρ ≈ √ICC ≈ 0.36–0.5 of y*, whereas *per-frame visible evidence* (what objects are in this frame, at what pixel size) matches the structure of the error.

4. **What a new cue must achieve is now quantified** [re-analysis, A03/A04/A07]:
   - Anchor from existing outputs: a cue with pooled partial correlation 0.35 given the in-domain ViT-L head (FoundationGeo's or Depth Pro 2's implied correction) gives only **−1.1 % / −1.0 %** cross-validated AbsRel versus the head.
   - ARKit power study (cross-validated linear cue, baseline = identity): a cue with correlation ρ to y* gives −1.3 / −2.8 / −5.3 / −9.2 % for ViT-L at ρ = 0.3 / 0.4 / 0.5 / 0.6 (ViT-B −2.0 / −4.2 / −7.2 / −11.5 %; FoundationGeo −1.3 / −2.7 / −4.9 / −7.7 %). The power of the AbsRel-level gate (95 % cluster CI excludes 0) is 0.12–0.44 at ρ = 0.3, 0.55–0.94 at ρ = 0.4, ≥ 0.98 at ρ = 0.5 (0.90–1.00 if the cue's error is shared within a visit). The *partial-correlation* test is much more sensitive (minimum detectable ρ ≈ 0.12–0.13 on ARKit).
   - Noise budget: an unbiased scale cue (c = y* + e) needs a total scale error of about ±24 % (ViT-L, ρ = 0.4) or ±18 % (ρ = 0.5) to matter on ARKit. A cue with total error ±15 % (log 0.14) would reach ρ = 0.56 (ViT-L) to 0.70 (ViT-B, FoundationGeo), before availability dilution.
   - Where the foundation is already good (AV2: sd of y* 0.05–0.09; FoundationGeo 0.052) no realistic size cue helps; the evidence will live in indoor families.
   - The bar to beat is not the raw foundation: constant calibration already gives −3.8 % (ViT-B U, LOFO) and a transfer-calibrated amplitude about −2…−4 % [measured-V6].

5. **Recommendation: three additional sources, ranked by potential accuracy and cross-domain generalisation** (details and numbers in `PROPOSED_PILOT.md`):

   | Rank | Source | Why | Realistic expectation [estimate] | Main risk |
   |---|---|---|---|---|
   | **1** | **Object-size physical evidence** (closed-vocabulary size table + GroundingDINO + SAM 2.1 measured on the foundation's own point map; Qwen3-VL for priors/verification) | The only source that injects *external* information (world sizes); frame-level; matches the structure of y*; ARKit/SUN are rich in anchors; all components are Apache-2.0 and transformers-native (run in the shared Python 3.9 env). | If τ_total ≤ 0.18, ρ ≥ 0.4–0.5 on cue-available views → −3…−5 % on those views (ViT-L), more for ViT-B/FG. | Prior width of furniture, atypical objects, availability; outdoor AV2 has too little headroom. |
   | **2** | **Independent perspective calibration + gravity** (GeoCalib primary; AnyCalib second opinion; Depth Pro 2 focal free on 581 cached views) | Camera-agnostic by construction (trained on synthetic crops of panoramas; none of the four datasets). Ceiling is measured: perfect focal would give −15/−18/−22 % on ARKit (ViT-B/L/FG). Also supplies gravity for source 1. | Realistic −1…−4 % on ARKit; focal-RMSE reduction ≈ 15–30 % if errors are as uncorrelated as the solvers' (r = 0.04; consensus RMS 0.053 vs 0.062). | Calibrator focal error may be as large as the solver's; gain is limited by the camera share (14–31 % of var y*_U). |
   | **3** | **Independent metric-lineage scale** (Depth Anything V2 Metric Indoor/Outdoor, transformers-native; Depth Pro 2 on cached dev views; MapAnything/UniDepthV2/DA3 conditional) | Unlearned fusion has the best transfer record in V6 (ViT-L + FoundationGeo raw −9.5 %). Zero-cost anchor: Depth Pro 2 cue coefficient fitted leave-one-domain-out gives −3.3 % (4/5 domains). | −2…−4 % beyond the two-model ensemble if error correlation ≤ 0.4. | Shared exposure (UniDepthV2/DA3), shared training biases; gains bounded by error correlation. |

   Execution order is **2 → 1 → 3** (cheapest and prerequisite first), not the rank order; Section 7 explains why. No source is expected to be transformative alone. My expectation (a hypothesis, not additive in general) is a single-digit percentage gain beyond what constant/amplitude calibration already gives; whether even that is real must be shown by the pilots.

6. **What I recommend not funding:** larger or newer frozen encoders as probes (DINOv3, VGGT tokens), SAM 3 (needs Python ≥ 3.12 + CUDA + gated approval), MoGe-3 (same lineage; unsupported on macOS), Metric-from-Human (A100 + generative inpainting + needs K), human-mesh models (coverage too low), Perspective Fields/WildCamera (redundant with GeoCalib / need mmcv).

---

## 2. What the existing evidence says about where metric information could come from

All numbers are on train+dev buckets only. Source tables: `data/a01_headroom_by_family.csv`, `data/a02_camera_ceiling.csv`.

### 2.1 Headroom and structure of the scale error (ARKit, 669 views, 223 visits)

| Foundation | AbsRel U | AbsRel K | Oracle-scale AbsRel (U) | Scale share of error (U) | sd y*_U | sd y*_K | ICC of y*_U by visit | Head–oracle ρ (session-1 head, zero-shot) |
|---|---|---|---|---|---|---|---|---|
| ViT-B | 0.107 | 0.090 | 0.028 | 74 % | 0.137 | 0.118 | 0.20 | 0.11 |
| ViT-L | 0.073 | 0.059 | 0.021 | 71 % | 0.095 | 0.079 | 0.13 | 0.13 |
| FoundationGeo | 0.131 | 0.102 | 0.026 | 80 % | 0.138 | 0.130 | 0.26 | 0.04 |

Reading: even with the *true* focal the K-regime oracle scale scatter is 0.08–0.13 log (8–14 %). Most of it (70–85 %) is not camera-related (Section 2.2), and most of it varies frame to frame.

On TUM (4+2+4 sequences) y* has means up to +0.49 and sd up to 0.43 (ViT-L fr3); with 2–4 groups per unit these families stay **unresolved** under the pre-registered ≥ 20-group rule. On the 5 adequately sampled families (ARKit 223 groups, SUN kv1 137, SUN kv2 94, AV2 ring 66, SUN RealSense 22) every pilot below must report per-family results.

### 2.2 Ceiling of any improved camera cue

Table (ARKit, `a02`): AbsRel with the solver focal (U) versus with the true focal (K) is the most any focal estimate can recover through the camera pathway.

| Foundation | Perfect-focal ceiling on ARKit | sd of e_cam = y*_U − y*_K | Share of var(y*_U) that is camera |
|---|---|---|---|
| ViT-B | −15.4 % | 0.071 | 27 % |
| ViT-L | −18.2 % | 0.052 | 31 % |
| FoundationGeo | −21.9 % | 0.055 | 14 % |

A *realistic* focal improvement removes a fraction of that. If an independent calibrator had solver-sized error and uncorrelated errors, the consensus error variance halves, which removes ~50 % of the camera variance, i.e. 7–15 % of var(y*_U), i.e. a cue with ρ ≈ 0.26–0.39 to y* and roughly **−1…−4 %** (A04 curve: ViT-L −0.9…−2.6 %, ViT-B −1.4…−3.9 % at ρ = 0.26…0.39). So the camera route is a modest, cheap gain, not a rescue.

New empirical detail (not in the theory review): the elasticity of e_cam to the solver's log-focal error depends strongly on the domain. In AV2 the slope is −0.29/−0.29/−0.35 (ViT-B/ViT-L/FG, n = 384); in SUN RGB-D sensors it is −0.87…−1.01 (n = 31–97 per sensor) [re-analysis, A02]. The pooled 0.45–0.60 in the theory review is a mixture. Indoors the focal error passes almost one-for-one into the scale error; outdoors the point-map shift re-solve absorbs most of it. Consequence: calibration evidence matters most where object-size evidence is also strongest (indoor).

### 2.3 Calibration of "partial correlation → AbsRel" on this cohort

Positive/negative controls on session-1 dev (581 views, AV2 + SUN, ViT-L, in-domain head) [re-analysis, A03]:

| Cue (implied correction of B relative to ViT-L) | Pooled partial ρ given head [95 % cluster CI] | CV ΔAbsRel vs head [95 % CI] |
|---|---|---|
| FoundationGeo (known partial complement) | 0.35 [0.22, 0.45] | −1.1 % [−2.4, −0.2] |
| Depth Pro 2 L (independent lineage) | 0.34 [0.19, 0.46] | −1.0 % [−2.3, +0.2] |
| ViT-B (same lineage, negative control) | 0.15 [0.04, 0.30] | +0.0 % [−0.8, +1.2] |

Leave-one-domain-out transfer of the *cue coefficient* (β and centring mean fitted on the other 4 domains, applied to the held-out one; geometric mean of the relative change vs head over 5 domains): Depth Pro 2 −3.3 % (4/5 improved), FoundationGeo −2.5 % (3/5), both −4.2 % (4/5), ViT-B +1.5 %. AV2 as held-out domain regresses (+1.0…+1.4 %); several SUN units have 3–5 groups [re-analysis, A03]. These are in-domain-head, dev-only, tiny-group results: they establish that the *test protocol works* and give scale for what "informative" means, nothing more.

Two lessons: (i) a partial correlation of 0.35 is worth only about −1 % AbsRel here, because the shape floor (oracle-scale AbsRel ≈ 0.05) and the head's remaining sd (0.057) are both small; (ii) ARKit is different: sd(y*) is 0.08–0.14, the baseline is *not* a good head, so the same ρ buys more (A04).

### 2.4 Power of the analysis

On ARKit (223 independent visits) the minimum detectable partial correlation at 80 % power is 0.12–0.13 (single test), 0.16–0.18 after a Bonferroni factor of 12 [re-analysis, A01]. The AbsRel-level gate is far less sensitive (Section 1 item 4, figure `f1`). So pilots decide on partial correlations first and on AbsRel second, and should pre-declare that a real but sub-threshold cue is reported as "informative, not deployable".

### 2.5 Other facts that constrain the design

- **Label support matters on AV2.** The session-2 ITR-07 result (not mine) shows y* on AV2 shifts with the pixel support (sd of the change 0.107 U for dense-uniform support, 0.185 for a 10 m cap, ViT-L), versus 0.007–0.014 on the dense indoor sensors [measured-V6, `session2/experiments/ITR-07_08`]. Treat AV2 as a secondary family for scale-cue evidence.
- **Orientation is not the cause** (A05, η² ≤ 0.018).
- **Within-lineage models cannot supply independent evidence.** ViT-B's implied-correction cue for ViT-L has partial ρ 0.15 and no gain (A03). V616 found the learned complement adds ≤ 1.5 % [measured-V6].

---

## 3. Source landscape and screening

Full per-model facts, with each cell either verified or marked "not verified", are in `MODEL_FEASIBILITY.csv`. Summary of verdicts:

| Category | Candidates checked | Verdict |
|---|---|---|
| Single-image calibration + gravity | **GeoCalib**, **AnyCalib**, Perspective Fields, WildCamera, Depth Pro 2 focal | GeoCalib (Apache-2.0, py ≥ 3.9, 116 MB, needs `kornia`) is the primary; AnyCalib (Apache-2.0, py ≥ 3.10 syntax, 1.28 GB, DINOv2-L) second opinion; Perspective Fields redundant and older stack; WildCamera needs mmcv. |
| Metric/physical encoders and independent metric lineages | MapAnything, UniDepthV2, DA3-Metric, Metric3Dv2, **Depth Anything V2 Metric**, ZoeDepth, Depth Pro 2, VGGT, DINOv3, MoGe-3 | Only DAv2-Metric (HF-native) and the cached Depth Pro 2 run in the current environment. MapAnything declares Python ≥ 3.10 plus heavy dependencies (uniception, hydra, rerun); UniDepthV2's README says Python 3.10+ (not hard, untested otherwise); DA3's extras declare ≥ 3.10 (core not verified). The shared env is Python 3.9 and no new venv is allowed. UniDepthV2 and DA3 are exposed on AV2/ARKit. VGGT is not metric. DINOv3 is gated and adds recognition, not metric evidence. |
| Vision-language models | **Qwen3-VL 2B/4B/8B**, Florence-2, SmolVLM2 | Qwen3-VL is transformers-native (the class imports in the installed 4.57.6 on Python 3.9.6), Apache-2.0. Size-knowledge accuracy of small VLMs is **unmeasured**; treat it as the thing to measure. |
| Detection / segmentation / recognition | **GroundingDINO**, OWLv2, **SAM 2.1**, Mask2Former-ADE20K, SAM 3 | HF-native, Apache-2.0 stack works in the shared env. SAM 3 needs Python ≥ 3.12, CUDA ≥ 12.6 and gated approval: not usable here. |
| Human-body metric cues | SAM 3D Body, CameraHMR, Metric-from-Human | Gated or unlicensed, heavy, and people are rare in ARKit/SUN/TUM frames. Use "person" as one row of the size table instead. |
| Published size-prior systems (idea, not code) | MAGE (arXiv 2612.17342, 2026-12-10), UniMetric (arXiv 2610.16945) | MAGE's "Code" link is a placeholder and it relies on a proprietary VLM agent with web search; UniMetric ships code for Linux + CUDA + Python 3.11 with a proprietary VLM API and a pending licence. Re-implement the estimators (robust log-size posterior; convex interval objective) on local components. |

Environment facts that decide feasibility [verified-web / local]: Python 3.9.6, torch 2.8.0 (MPS built), transformers 4.57.6, `kornia` **not** installed, macOS M5 / 32 GB unified memory; the ledger had 14.68 GB of the 30 GB campaign budget left at the time of the last ledger write.

### 3.1 Exposure matrix (training data versus the four V6 datasets)

| Source | AV2 | SUN RGB-D | ARKitScenes | TUM | Basis |
|---|---|---|---|---|---|
| MoGe-2 (existing) | **trained** | not listed | **trained** | not listed | paper table, 24 datasets [verified-web] |
| FoundationGeo (existing) | **trained** | not listed | **trained** | not listed | paper Table 1 [verified-web] |
| UniDepthV2 | **trained** | test set only | **trained** | qualitative figure only | paper dataset list [verified-web] |
| Depth Anything 3 | **trained** (Argoverse) | eval set only | **trained** | not listed | paper table [verified-web] |
| MapAnything | none found | none found | none found | none found | keyword scan of the HTML (not an exhaustive audit) |
| GeoCalib / AnyCalib | none | none | none | none | panorama-crop training sets [verified-web] |
| Depth Anything V2 Metric | synthetic fine-tuning only [inference from recollection; verify] | | | | |
| ZoeDepth | – | sibling sensor of NYU (soft) | – | – | NYU/KITTI heads |
| Qwen3-VL, GroundingDINO, SAM 2.1 | web-scale, no metric labels | | | | exposure matters little for recognition |
| Depth Pro 2 | not verified | | | | – |

Rules that follow: evidence from a source exposed on a dataset is reported but never counted towards a pass; a family counts as "clean for source S" only if S is not exposed to it. For the existing foundations, SUN RGB-D and TUM are the clean families, so pilot gates must also be reported on SUN-only.

---

## 4. Implementation feasibility (condensed)

Complexity 1 (a day or less) to 5 (not realistic here). Complete matrix: `MODEL_FEASIBILITY.csv`.

| ID | Model | Licence (code / weights) | Params / download | Py 3.9 shared env | CPU / MPS | Intrinsics needed? | Features accessible | Complexity |
|---|---|---|---|---|---|---|---|---|
| C1 | GeoCalib | Apache-2.0 / not separately stated | ~29 M (inferred) / 116 MB | yes (≥ 3.9); `kornia` missing | CPU documented; MPS untested | no | perspective field, gravity, focal, uncertainty | 2 |
| C2 | AnyCalib | Apache-2.0 / Apache-2.0 | ~320 M (inferred) / 1.28 GB | needs a PEP-604 annotation patch (≥ 3.10 declared); torch only | untested | no | FoV field, intrinsics | 2–3 |
| M4 | DAv2-Metric Indoor/Outdoor | see repo / outdoor Apache-2.0; indoor licence to verify | 335 M / 1.34 GB each | class imports in the env | CPU expected; MPS untested | no | depth, hidden states | 1–2 |
| M6 | Depth Pro 2 (cached) | Apple AMLR research / same | 357 M / 1.43 GB (deleted) | patched in session 1 | MPS worked | no | cached on 581 dev views | 1 |
| M1 | MapAnything | Apache-2.0 / Apache-2.0 (apache variant) | 1.23 B / 4.91 GB | **no** (≥ 3.10, uniception, hydra) | untested | optional | depth, intrinsics, tokens | 4 |
| M2 | UniDepthV2-L | CC BY-NC 4.0 / not stated | 354 M / 1.42 GB | not verified (3.10+) | untested | optional | depth, intrinsics | 3 |
| S1 | Qwen3-VL-2B / 4B | Apache-2.0 / Apache-2.0 | 2.1 B / 4.3 GB; 4.4 B / 8.9 GB | yes (class imports) | MPS plausible, untested | no | text/JSON, hidden states | 3 |
| S2 | GroundingDINO base | Apache-2.0 / Apache-2.0 | 233 M / 0.93 GB | yes | untested | no | boxes | 2 |
| S4 | SAM 2.1 large | Apache-2.0 / Apache-2.0 | 224 M / 0.90 GB | yes | untested | no | masks | 2 |
| S5 | SAM 3 | SAM License / gated | 860 M / 3.4 GB | **no** (≥ 3.12, CUDA) | no | no | masks | 5 |

Not claimed: MPS speed or memory of any new model (not measured); numerical equivalence of CPU and MPS (to be validated per AGENTS §3 before the pilot). Runtime and memory figures in `PROPOSED_PILOT.md` are estimates with stated bases.

---

## 5. Experimental design shared by all pilots (the cheapest decisive tests)

The pilots reuse the session-2 units (`PREREGISTRATION.md`), metrics and bootstrap. I add the tests that separate recognition from transferable information. Source cue = `c` (per-view, deployable, no GT); target y* = oracle log scale (U or K regime, ORACLE for training/evaluation only).

**Data (existing only, no new acquisition).** train+dev buckets of AV2 (1,275 views, 66 logs), SUN RGB-D (651 views; kv1 137, kv2 278, RealSense 164, Xtion 72), ARKitScenes (669, 223 visits), TUM (221, 10 sequences) [measured-V6 manifests]. Adequate families: ARKit, SUN kv1, SUN kv2, AV2 ring, SUN RealSense; unresolved: Xtion, TUM fr1/fr2/fr3. `confirm` and `final` are never read.

| # | Test | Definition | What it separates |
|---|---|---|---|
| T0 | Baselines B (all out-of-fold by family) | B0 identity; B1 LOFO constant; B2 V6 head trained on train-bucket views of the other families (session-2 R0 recipe, plus its amplitude-calibrated variant if the primary session adopts one); B3 focal consensus (ITR-05) when relevant | the bar the cue must clear |
| T1 | Conditional/partial correlation | cluster-bootstrap (scene group) ρ(c, y* \| B) within each adequate family; pooled value reported with the within-family demeaned version | within-family evidence vs between-family means |
| T2 | Frozen-feature regression control | ridge of y* on [F0 = the V6 head's inputs (16-d geometry vector G + pooled tokens, as in the session-2 R0 recipe)] vs [F0 + c], group-CV; ΔMSE(log) and ΔAbsRel; plus **negative controls**: c shuffled within family; c from a *different frame of the same visit*; family one-hot only | whether c adds anything beyond what F0 can learn, and whether the gain is recognition |
| T3 | Leave-one-camera-family-out and leave-one-dataset-out | all coefficients, scalers, tier thresholds, category weights fitted on the train-bucket views of the other units; evaluate on all train+dev views of the held-out unit; aggregate = exp(mean log(1+r)) − 1 over adequate units | transfer |
| T4 | Matched scene-disjoint comparison | arms evaluated on the *identical* views and the same 2,048 pixels; fit/eval scene groups disjoint; paired cluster bootstrap; additionally a cue-available-only and an availability-matched random subset report | coverage effects vs cue effects |
| T5 | Full-map metric evaluation | dense maps on a pre-declared 150-view dev subset (ARKit 50, SUN 50, AV2 30, TUM 20) with the session-2 full-map code (`s2_09_fullmap.py`, read-only): AbsRel, δ1, RMSE-log, invalid-pixel and AbsRel>1 rates; global scale correction must leave shape metrics unchanged | sparse-pixel optimism |
| T6 | Recognition vs transfer decomposition | (a) family-demeaned cue, target and baseline (fixed-effects) ρ; (b) coefficient-transfer ratio β_train / β_oracle-on-heldout ∈ [0.5, 2]; (c) family-decodability probe of c (if AUC > 0.9 *and* within-family ρ < 0.1, the cue is an identifier); (d) results by exposure stratum (Section 3.1) | genuinely transferable vs in-domain recognition |

**Global rejection rules (pre-registered for every pilot, frozen before running):**
- R-A: reject as a metric source if the lower 95 % CI bound of the within-family partial ρ is ≤ 0.10 in more than 2 of the 5 adequate families (or in the relevant clean strata).
- R-B: reject deployability if LOFO aggregate change versus the best of {B1, B2} is > −2 %, or its CI includes 0, or fewer than 60 % of adequate families improve, or any adequate family regresses by more than +3 %.
- R-C: label a gain "recognition" if the family-demeaned (T6a) partial ρ is < 0.5× the pooled one, or the shuffled/other-frame control retains > 50 % of the gain.
- R-D: label a pass "single-foundation" unless it holds for both ViT-L and FoundationGeo (the session-2 gate rule 7), with ViT-B reported.
- R-E: Holm correction across the three sources for the T1 tests; one pre-declared primary regime (U) and one secondary (K).
- R-F: no threshold is changed after seeing dev results; a failed pilot is a result (Section 9 of AGENTS).

---

## 6. Physical constraints: implementation-ready specification

This builds on the joint focal/scale formulation (theory review §3.6, formulations B and F): m_S = ℓ + (1 − ε)δ + e. I do not re-derive it. The additions are the **operational definitions**: where each quantity comes from, how objects are measured, which noise terms exist, how correlated evidence is handled, what is fitted where, and when to refuse.

### 6.1 Evidence taxonomy (image-derived versus external versus dataset-fitted)

| Quantity | Origin | Needs training-family data? | Notes |
|---|---|---|---|
| Point map P, base depth D0(f), scale s | image + frozen foundation | no | existing |
| Object category, instance mask | image + recognition model (learned from web data, no metric labels) | no | Qwen3-VL / GroundingDINO / SAM 2.1 |
| Extent ĥ_j in model units | image + point map + gravity | no | measured per Section 6.4 |
| Gravity g, camera roll/pitch, independent focal f_k | image + calibrator (perspective cues) | bias b_k per calibrator | GeoCalib/AnyCalib |
| Size prior (μ_c, τ_c, π_atyp,c) | **external**: anthropometric/standards tables or VLM knowledge | **no** (frozen before evaluation) | the only metric information not already in the images or foundations |
| Category reliability α_c, common-error scales τ_g, τ_cat, solver bias, elasticity ε_v | geometry (ε_v computed per view) and **training-family calibration** (α_c, τ's, biases) | yes, train units only | label as dataset-fitted |
| Camera-height prior | platform assumption (external) | no | weak, optional; not a generic prior |

Two variants are run and compared: **P-ext** (all priors external, frozen) and **P-emp** (priors re-fitted on the training families' GT-measured sizes). The difference shows how much of a pass is dataset-fitted.

### 6.2 Reliable object dimensions: acquisition, audit, tiers

Three acquisition channels, in order of trust: (1) *standards and anthropometrics*: ISO 216 paper, door heights, car width, counter and desk heights, adult stature; (2) *VLM elicitation* (Qwen3-VL answers "typical real height/width of a {category} in metres, with a plausible range"), validated against channel 1 and used only for categories without a standard; (3) *empirical measurement on training families* (GT depth + GT K + SAM 2.1 mask, diagnostic only).

Starter vocabulary (all values are **[assumption — cite and freeze before use]**, in the order of magnitude used by the theory review): door height μ ≈ 2.0 m, τ ≈ 0.04–0.05; adult person height μ ≈ 1.7 m, τ ≈ 0.06 (children and toys handled by the atypical component); passenger-car width μ ≈ 1.8 m, τ ≈ 0.05; desk/table height μ ≈ 0.75 m, τ ≈ 0.06 (coffee tables are a separate class); chair total height τ ≈ 0.12; kitchen counter height μ ≈ 0.9 m, τ ≈ 0.05; bed length μ ≈ 2.0 m, τ ≈ 0.07; refrigerator height τ ≈ 0.08; monitor/TV width τ ≈ 0.2; A4/Letter sheet exact ISO/ANSI dimensions (usable only when the sheet is fronto-parallel and fully visible). Tiers: T1 standardised (door, paper, car width), T2 anthropometric (person), T3 furniture, T4 weakly constrained (TV, plants, bags) which are not used in the first pilot.

**Prior audit (GT-measured, diagnostic).** On training families only, measure each category's extents with GT depth and K inside SAM masks; report per category the median bias to the table value, log-sd, instance count, and the cross-family spread of the bias. A category enters the aggregator only if |bias| ≤ 0.10, log-sd ≤ 0.20, ≥ 30 instances, and the cross-family bias spread ≤ 0.08. This separates *prior error* from *reconstruction error* and gives each category its τ_c and α_c without touching held-out families.

### 6.3 Cue availability

Availability is measured, not assumed: per view and per family, report the fraction with ≥ 1 valid anchor and with ≥ 2 anchors of different categories, the distribution of n_eff, and the share of views whose correction is actually applied. Sources of unavailability: no object of the vocabulary, truncation by the image border, occlusion of the support contact, mask too small (< 400 px or < 4 % of the image side), low detector confidence. Expected (hypothesis): high for ARKit/SUN/TUM indoor scenes (doors, chairs, tables, monitors), moderate for AV2 (cars, pedestrians, but sparse LiDAR support); both must be measured on the dev views in the first step.

### 6.4 Measuring extents from reconstructed geometry

Per view and per accepted object j (detector box → SAM 2.1 mask, eroded by 2 px to remove flying pixels):
1. Back-project the mask pixels with the point map at the *assumed* focal (U) or the true focal (K) to camera-frame points X_i = D0(u_i)·r(u_i; f).
2. **Vertical axis**: g from the calibrator (or, as a fallback, the floor-plane normal fitted to the point map by RANSAC with the Mask2Former `floor` mask; accept only if within 15° of g where both exist).
3. **Height** (upright objects: door, person, chair, table, counter, fridge): ĥ_j = q_98 − q_02 of (g·X_i) over the mask, divided by the expected quantile coverage (0.96 for a uniformly sampled extent; calibrated on training-family GT-measured masks). Require the lower endpoint to lie within 0.1·ĥ_j of the support plane (floor or ground) when the category stands on it.
4. **Width/length** (car width, bed length, door width): extent along the dominant horizontal principal axis of the points projected onto the plane ⟂ g; used only for categories whose table entry is tagged "horizontal".
5. Reject if the mask touches the image border (truncation), has < 400 px, has median point-map confidence below the training-family 10th percentile, or the extent in pixels is < 30 px.
6. Elasticity: re-solve the shift at f_u·e^{±0.03} (no network pass, as in the V6 solver wrapper) and compute ε_j = ∂ log D0 / ∂δ at the mask pixels, giving a_j = 1 − ε_j. In K regime a_j is unused.

### 6.5 Observation model

For object j: m_j = log μ_{c(j)} − log ĥ_j, and
 m_j = ℓ + a_j·δ + g_0 + u_{c(j)} + v_j,  v_j ~ (1 − π_c)·t_ν(0, s_j²) + π_c·N(0, S_atyp²).

- ℓ = y*_K-equivalent log scale at the true focal; δ = log f_u − log f_true (zero in K); target t = ℓ − ε_v δ with ε_v = ∂ log D0 / ∂δ of the image median.
- s_j² = τ_c² + σ_meas,j² with σ_meas,j² = σ_edge² + σ_shape², σ_edge ≈ √2·(2 px)/(extent in px), σ_shape = the training-family sd of log(ĥ_j/h_j^{GT}) (≈ 0.03–0.08 [assumption]).
- g_0 ~ N(0, τ_g²): common reconstruction/scale-convention error shared by all objects of the view (irreducible by averaging); u_c ~ N(0, τ_cat²): category-level prior bias (regional style).
- t_ν with ν = 3; S_atyp = log 2; π_c = 0.1–0.2 (training-fitted, per tier).
- Focal evidence from calibrator k (independent of the point map): z_k = log f_u − log f_k = δ − b_k + e_k, e_k ~ N(0, r_k²), with b_k the training-family bias of that calibrator.
- Priors: ℓ ~ N(ℓ_0, σ_ℓ²) with ℓ_0 = baseline B1/B2 and σ_ℓ² its LOFO residual variance; δ ~ N(b_f, σ_f²) from the solver.

### 6.6 Atypical objects and agreement-is-not-proof

- The π_c outlier component and Student-t tails handle toys, models and children. A hard consensus pass (RANSAC over the 1-D likelihood grid) precedes the final IRLS.
- Agreement is not proof (MAGE's reported KITTI failure: three signs share the same wrong retrieved size). Cap each category's contribution at n_eff,cat ≤ 2 and require ≥ 2 independent *categories* before the cue may move the estimate by more than 0.10 log; a single-category correction is capped at ±0.10.
- Cross-category consistency: Cochran-type test on the per-category medians of m_j; if inconsistent at p < 0.01, flag "scene-scale anomaly" (miniature scene, screen, photo of a photo) and refuse.

### 6.7 Correlated evidence

Σ_e = diag(s_j²) + τ_cat²·B + τ_g²·11ᵀ, with B the category-membership matrix. The GLS posterior precision of (ℓ, δ) is Σ_j a_jaᵀ with the *Σ_e⁻¹* weighting (Woodbury form, O(N) per view), plus prior precisions, plus focal evidence. N_eff = (1ᵀΣ_e⁻¹1)·s̄² is reported. τ_g is a hard floor on the cue's precision: it is estimated on the training families as the sd of (view mean of m_j − y*_K) after removing the instance-noise part, and **pilot B stops if τ_g > 0.18** (the budget for ρ ≥ 0.4 on ARKit, ViT-L, Section 1 item 4).

### 6.8 Gravity and support plane

Gravity from GeoCalib (roll, pitch with LM uncertainty); accept if its pitch/roll uncertainty is below 3° and the angle to the point-map floor normal is below 15° when a floor is found; otherwise use the floor normal only (indoor) or refuse (outdoor). Camera height h_c above the support plane is an *optional weak cue*: prior N(log h̄_platform, τ_c²) with τ_c ≥ 0.2 unless the platform is recognised; given the ICC result (13–26 % between visits) its ceiling is ρ ≲ 0.4 and it is tested only as a sub-arm.

### 6.9 Robust optimisation (CPU, milliseconds per view)

```
input : cues {m_j, a_j, s_j, cat_j}, focal cues {z_k, b_k, r_k}, priors (ℓ0, σℓ, b_f, σ_f), regime (U/K)
grid  : ℓ ∈ [−0.6, 0.6] step 0.005, δ ∈ [−0.4, 0.4] step 0.01 (δ ≡ 0 in K)
1. RANSAC pre-screen: for each category median m_c, keep objects within 2.5·s_j of the best-supported ℓ(δ = b_f)
2. IRLS: weights w_j = (ν+1)/(ν + r_j²/s_j²) × reliability α_{c(j)}; solve the 2×2 GLS normal equations; repeat 10×
3. posterior (ℓ̂, δ̂, Σ_post); t̂ = ℓ̂ − ε_v δ̂ ; var_t = (1, −ε_v) Σ_post (1, −ε_v)ᵀ
4. decision: a* = t̂ − κ·(var_t + s_pix²)   (AbsRel tilt, κ fitted on train units, theory review §2.6)
5. shrink: w = min(1, (σ_base² − var_t)/(σ_base² − var_min)) ; ŷ_final = (1 − w)·ŷ_base + w·a*
output: ŷ_final, var_t, N_eff, flags
```

Parameters fitted on training families only: τ_g, τ_cat per tier, π_c per tier, α_c, solver bias b_f, calibrator biases b_k, r_k, κ, var_min, σ_base per baseline (≈ 20 numbers). The size table is **not** fitted in P-ext.

### 6.10 Failure detection and fallbacks

| Check | Trigger (to be calibrated on training units, then frozen) | Action |
|---|---|---|
| No anchor | N_valid = 0 | ŷ_final = baseline |
| Single category | one category only | cap |a* − ŷ_base| ≤ 0.10 |
| Inconsistency | Cochran p < 0.01 or inlier fraction < 0.5 | refuse (baseline), flag "scale anomaly" |
| Disagreement with baseline | |t̂ − ŷ_base| > 3·√(var_t + σ_base²) | refuse |
| Weak evidence | var_t ≥ σ_base² (no precision gain) | refuse |
| Gravity | calibrator σ_pitch/roll > 3°, or |g·floor normal| < cos 15° | drop vertical-extent cues |
| Focal conflict | spread of {f_u, f_k} > 0.25 log | treat δ as unknown and widen σ_f |
| Truncation / border | mask touches border | drop the object |

Coverage, applied fraction, mean |ŷ_final − ŷ_base|, number of corrections above 0.2 log, and catastrophic (AbsRel > 1) counts are reported for every run.

### 6.11 Integration with V6 (preserving the head)

Primary route: **decision-layer fusion**, not feature concatenation. The cue never enters the learned head; it replaces the head's *prior* ŷ_base in a Bayesian combination with ~20 fitted scalars, so there is no capacity to memorise datasets. Control route (to expose recognition): the scalars {t̂, √var_t, N_eff, availability flag, focal disagreement} appended to F0 in the T2 regression; if this control gains more than the fusion, the gain is recognition and must not be credited to physics. `D = D0 e^{ŷ_final}`; `V6Estimator` is unchanged except for an optional evidence hook.

Per-view output record (JSONL; one line per view, written incrementally): `view_id, family, group, regime, n_candidates, n_valid, n_cat, t_hat, sd_t, ell_hat, delta_hat, a_star, y_base, y_final, applied, flags, objects:[{cat, tier, h_hat, mu, tau, a_j, s_j, inlier, area_px, source}]`.

---

## 7. Why the execution order differs from the ranking

- Pilot A (calibration) is cheapest (≈ 1.4 GB, CPU/MPS, 1–2 h) and **is a prerequisite for the unknown-camera form of pilot B** (size cues carry elasticity 1 − ε on the focal error). Its failure still leaves gravity, which B needs.
- Pilot B (size evidence) has the highest ceiling and the highest uncertainty; its Tier-A arm (closed vocabulary, table priors) needs no VLM at test time. The prior audit gate (6.2) is the first thing run, because it can kill the idea cheaply.
- Pilot C reuses cached Depth Pro 2 outputs at zero cost before any download.
- If the primary session's ITR-05 (focal consensus of existing models) already succeeds, pilot A's incremental value drops and only GeoCalib's gravity and a single independent focal estimate remain justified.

## 8. Limitations of this review

- All new quantitative statements use the *session-1 head applied zero-shot* or the *in-domain* head on dev data; none concerns a LOFO-retrained head, which the primary session is producing. The anchors (A03/A04) calibrate a protocol, not a model.
- A04 is a synthetic-cue power study with a fitted AbsRel model (floor + b|log error|, r² ≈ 0.86); it assumes an unbiased linear cue.
- Several verification cells are marked "not verified" (e.g., MPS behaviour, Perspective Fields/WildCamera checkpoint sizes, Metric3Dv2 licence, SAM 3D Body environment). Paper IDs not re-fetched are labelled as such.
- The exposure statements rest on text scans of the papers; an absence of a dataset name is evidence, not proof, of no exposure.
- Small-group families (Xtion 3–6, TUM 2–4 groups) are descriptive only.
- I measured nothing about VLM size-knowledge accuracy, detector recall on these datasets, or GeoCalib/AnyCalib focal accuracy on these cameras. These are exactly what the pilots measure.

## Appendix A. Artifact index

| File | Content |
|---|---|
| `src/a01_headroom_power.py` → `data/a01_*.csv` | headroom, ICC, minimum detectable ρ, AbsRel-vs-log-error fit, cue-combination table (theoretical; A04 supersedes its AbsRel conversion) |
| `src/a02_camera_ceiling.py` → `data/a02_camera_ceiling.csv` | perfect-focal ceiling, e_cam shares, elasticity by domain |
| `src/a03_partial_corr_anchor.py` → `data/a03_*.csv` | partial-correlation protocol controls on existing caches (FG, ViT-B, Depth Pro 2 as cues) |
| `src/a04_power_sim.py` → `data/a04_power_sim_arkit.csv` | synthetic-cue power/gain curves on real y* |
| `src/a05_arkit_orientation_check.py` → `data/a05_*.csv` | orientation negative control |
| `src/a07_cue_noise_budget.py` → `data/a07_cue_noise_budget.csv` | cue-noise budget |
| `src/a06_figures.py` → `figures/f1_headroom_and_power.png` | figure |
| `src/build_feasibility_csv.py` → `MODEL_FEASIBILITY.csv` | curated feasibility matrix |
| `logs/` | stdout of each script (NumPy-Accelerate printed spurious matmul warnings in A03; outputs contain no NaN) |

Reproduce: `source /Users/Shared/Code/Globals/globalEnv/bin/activate && cd DepthModelMax_Research/campaigns/v6_development_20261216/metric_evidence_review && for s in a01_headroom_power a02_camera_ceiling a03_partial_corr_anchor a04_power_sim a05_arkit_orientation_check a07_cue_noise_budget a06_figures build_feasibility_csv; do python -B src/$s.py; done` (CPU, < 10 s each; the build script needs no network).
