# Reasoned Ideas — living document

Analysis only: nothing in this file was executed. Every gain is a **derived estimate, not a measurement**. Unless stated otherwise, the protocol is common-mask, unknown intrinsics (U), raw AbsRel, MoGe-2 ViT-L. Each round is appended below; earlier rounds are not rewritten, only corrected in later rounds.

New readers: start with §0. It explains the project, the jargon, the internal experiment names and the idea nicknames used in every later round.

---

## 0. Context for new readers

*Added 2026-12-23. This section only adds context. It changes no number, verdict, gain or conclusion in the rounds below. Where a name could not be traced to a repo file, it says so.*

### 0.1 What the project is and what these rounds attack

- **Task.** Single-image monocular **metric** depth estimation: given one RGB photo and nothing else, predict each pixel's distance in metres (planar z, not Euclidean range). The repository (`/Users/Shared/Code/Projects/VisualOdometry`) is named after visual odometry, but this work is scoped to single-image depth only (AGENTS.md §2). SLAM, flow and pose are out of scope unless the owner approves, which is why multi-frame ideas below are flagged as needing a separate protocol.
- **Base model.** MoGe-2 ViT-L (Microsoft; arXiv 2507.02546). It predicts two things:
  - an **affine-invariant point map**: the 3-D shape of the scene, correct only up to an unknown scale and shift; and
  - **one global metric scale per image**, from a small MLP on the ViT's CLS token (the "CLS head" or "scale head").

  When the camera intrinsics are not supplied, a solver recovers the focal length and shift from the point map. Metric depth = scale × shape.
- **Problem 1: metric scale error.** The shape is nearly right, but the single per-image scale number is often wrong. On the V5 200-image cohort, raw AbsRel is 0.1186. Rescaling each image by its best ("oracle") scalar, which uses the ground truth, gives 0.0417. So about 65% of the error is that one number (§1.1). Most rounds below ask where new information about that number could come from.
- **Problem 2: zoom/crop inconsistency.** Take a photo, centre-crop it by a factor k (for example 1.5×) and resize it back. Physically, the depth of the same pixels has not changed, but the model's prediction moves: about 0.105 in log median depth (≈11%) at k = 1.5 (experiment E020, §2.1). The owner raised this as "zooming in a frame gives different results".
- **How this file was made.** Over four rounds on 2026-12-23, the owner asked questions in a chat. Each round, many AI agents (analysts and independent "hostile reviewers") read the archive, did arithmetic and wrote verdicts. They ran **no** experiments; other agents do the execution. Some ideas came from the owner (including a friend's list of LLM techniques) and others from the agents; §0.5 says which.

### 0.2 Where the evidence lives

All paths are relative to the repo root.

| Path | What it holds |
|---|---|
| `research_reset/` | The current research line. Top-level reports from sessions 1–4: `E020_AUDIT_REPORT.md` (zoom audit), `FAILURE_MODE_ANALYSIS.md`, `PREVIOUS_RESEARCH_REVIEW.md` (summary of V5/V6/V7 history), `LOCAL_EXPERIMENT_REPORT.md` (E0xx experiments), `FOUNDATION_MODEL_COMPARISON.md`, `ARCHITECTURE_CANDIDATES.md`, `CURRENT_STATE.md` |
| `research_reset/architecture_v1/s6` … `s12/` | Sessions S6–S12, each with a report (`SESSION7_REPORT.md`, `s9/FINAL_REPORT.md`, `SESSION11_REPORT.md`, `SESSION12_REPORT.md`, …) and `results/per_image.csv` style tables |
| `research_reset/extended/` | Later synthetic studies E028–E042 (`CURRENT_STATE.md`, `RESEARCH_JOURNAL.md`) |
| `research_reset/experiments/` | Raw records of E001, E010–E014, E020–E022 (for example `E020_camera_consistency/records_moge2_vitl.jsonl`) |
| `DepthModelMax_Research/campaigns/v5_macos_20261216/` | The V5 macOS campaign: `INVESTIGATION_REPORT.md`, `report_tables/`, experiments D000–D009, the cohort manifest `manifests/cohort_v1.json` |
| `DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz` | The archived V6/V7 campaign evidence (E0, V7 X0, PB pilot results). The V6 source code is still in `DepthModelMax_Research/campaigns/v6_development_20261216/` |
| `research_pmcn/` | PMCN ("Physical Metric Compatibility Network"): `PMCN_REPORT.md`, plus `continuation/` (`MEASURED_STATUS.md`, `PROGRESS.md`, `BACKLOG.md`) for hypotheses H01–H68 |
| `depthModelMax/v2`, `v5` | Model code (for example `v2/camera.py`, which holds the DIODE intrinsics discussed in Round 4) |

### 0.3 Protocol and metric glossary

- **AbsRel.** Mean of |predicted − true| / true over valid pixels. Lower is better; 0.10 means 10% average relative error.
- **Raw vs aligned.** *Raw* scores the metric prediction as it comes out. *Aligned* (or median-aligned) first rescales each image so its median matches the ground truth. That uses the ground truth, so it is an **oracle diagnostic** that measures shape only, never a deployable result.
- **Oracle scalar (best scalar).** The single per-image multiplier that minimises AbsRel, found with the ground truth. "Raw minus oracle-scalar" is the part of the error that one number per image could fix.
- **U vs K.** U = unknown intrinsics (the model gets only RGB). K = known intrinsics (the true focal length, and sometimes the principal point, are supplied). "Known-K" uses dataset-supplied calibration, not deployment EXIF. `K_metric` (S12) applies H14's fixed log-scale response on top of U.
- **Common mask / common protocol.** Comparisons use only pixels valid for every compared arm (paired support). In V5 the common protocol also fixes the input (short side 384 px, 1,800 tokens, FP32, batch 1). *Native* means each model's own resolution and support.
- **Token counts (1,200 / 1,728 / 1,800 / 2,400 / 3,600).** MoGe-2 cuts the image into ViT patch tokens, and the count is set by its resolution level. More tokens means a finer input. 3,600 is MoGe-2's default (`resolution_level=9`). Names like "L3600" or "R158@1728" give the token count used at inference.
- **Composite.** This depends on the campaign:
  - V5 / **geo5**: the geometric mean, over the five domains NYU, DIODE-indoor, DIODE-outdoor, KITTI and ETH3D (40 images each), of each domain's mean AbsRel.
  - The research_reset composite on **191 images** is the same cohort minus 9 ETH3D images from V6-locked scenes.
  - S7: the geometric mean of the two family means.
  - S12 development: half raw plus half median-log-aligned AbsRel, with a missing-pixel penalty, over eight dev scenes.
- **Boundary F1.** F1 score of predicted depth discontinuities against ground-truth ones, on dense labels. In S12 it uses a 0.1 log-depth jump and a 2-pixel tolerance. It measures edge sharpness, not metric accuracy.
- **Careful: "F0/F1/F2/F-B1" in Rounds 3–4 are falsifier stages, not boundary F1.** Examples: "F1 only" in the §4.5 Verdict column, and "F2 gate". Context tells them apart.
- **LOFO / LODO.** Leave-one-family-out / leave-one-dataset-out validation: fit on all families but one, test on the held-out one. It is the main guard against tricks that only memorise dataset identity.
- **Family.** A dataset/camera family (ARKitScenes, AV2, DIODE-indoor, KITTI, …). **Group/scene/visit** are finer units inside a family.
- **ICC.** Intraclass correlation: the share of a quantity's variance that is shared within a group (a camera, a visit, a scene). High ICC means a per-group constant would explain the quantity. Low ICC means it is mostly per-image noise.
- **Notation.**
  - ρ: a correlation. Which one depends on the sentence: between two models' errors, between frames, or between a cue's error and the network's error.
  - σ: SD of the log-scale error. σ_U and σ_K are without and with K, σ_n is the network, σ_c a cue, σ_x a focal estimator's error.
  - μ: mean bias.
  - y or y*: per-image oracle log correction, −log(median pred / median gt); positive means the model under-predicts depth. S7's "signed log" ℓ is median log(pred/gt), which has the opposite sign.
  - k: crop/zoom factor. Δ: change in log median depth on identical pixels under zoom; the ideal is 0.
  - β: focal response, the actual divided by the ideal log change in the estimated focal under zoom. 1 is perfect.
  - f, f̂, f_px: true, estimated and pixel focal length.
  - N, N_eff: number of frames or views, and the effective number after correlation.
  - w*: the optimal fusion weight.
- **Exposed / diagnostic datasets.** Datasets already seen in earlier campaigns (AGENTS.md §10: KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU, DIODE, Hypersim, Virtual KITTI 2, TartanAir), plus panels reused across sessions (Middlebury, Boreas, DSEC, TUM). Results on them are diagnostic only. A generalisation claim needs a fresh, pre-registered cohort.
- **dev / confirmation / final.** Development splits rank candidates. Confirmation can only gate them. Final is scored once.
- **Evidence labels used in this file.** MEASURED (from a repo path or a located paper), DERIVED (reviewer arithmetic), SPEC/SPECULATIVE (assumed). Verdicts are KEEP, WEAKEN (keep a smaller claim), KILL and PARK.
- **"The digest"** (Round 2) is an internal summary the agents wrote for one another. It is not a repo file (definition not found in the repo).

### 0.4 Internal experiment, arm, dataset and model names

| Name | Meaning | Source |
|---|---|---|
| E001 | MoGe-2 ViT-B/L diagnostics: reproduction of V5 D001, first zoom-consistency measurement, coupling test | `research_reset/LOCAL_EXPERIMENT_REPORT.md:9`; `research_reset/experiments/E001_foundation_diagnostics/` |
| E012 / E013 / E014 | Zoom-consistency loss screens: E012 a 3-seed screen, E013 a dose-response with frozen encoder, E014 end-to-end with the last 4 ViT-B blocks trained. No accuracy gain | `research_reset/LOCAL_EXPERIMENT_REPORT.md` |
| C4 | The zoom-consistency arm (symmetric, weight 0.5) of that screen; candidate "E" in the architecture shortlist | `research_reset/LOCAL_EXPERIMENT_REPORT.md:39`; `research_reset/ARCHITECTURE_CANDIDATES.md:115` |
| E020 (zoom audit) | Camera/zoom-consistency audit of 6 models on 191 images: centre-crop by k, resize back, measure Δ | `research_reset/E020_AUDIT_REPORT.md`; `research_reset/experiments/E020_camera_consistency/` |
| E034 / E035 | Synthetic studies. E034 separates mean log-depth from dense shape; E035 learns an angular-footprint (extent) metric representation. Neither advanced | `research_reset/extended/CURRENT_STATE.md:25`; `extended/RESEARCH_JOURNAL.md:150–160` |
| E040–E042 | A camera solver driven by projective line (vanishing-direction) evidence. Exact data recover focal; noisy lines fail the joint gate | `research_reset/extended/CURRENT_STATE.md:28` |
| E0 | V6 S5 multi-view consensus-label audit on 142 ARKitScenes scenes. Inconclusive at 21% coverage, with point estimates on the failure side. Also the "metric-pose arm +244%" | `research_reset/PREVIOUS_RESEARCH_REVIEW.md:70`; `research_reset/ARCHITECTURE_CANDIDATES.md:78` |
| D001 / D002 / D004 / D007 | V5 experiments: baselines, scale/focal decomposition (`focal_shrinkage.json`), token sweep, oracle distribution (folder `D007_D008`) | `DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/` |
| A.vitl | V5's ID for MoGe-2 ViT-L | `.../v5_macos_20261216/INVESTIGATION_REPORT.md` |
| V7 X0 (X0-b) | Explicit object rulers with oracle localisation; noisier than the implicit scale. Per-object X0-b records are not archived | `research_reset/PREVIOUS_RESEARCH_REVIEW.md:69`; originals only in the V6/V7 archive tar |
| PB pilot | V6 "metric evidence" pilot B, which turns objects into rulers. GroundingDINO + SAM 2.1 detect objects, a size-prior table supplies sizes, and the ruler cues are measured and fused per view. Source of the 3.7% availability figure | code `DepthModelMax_Research/campaigns/v6_development_20261216/metric_evidence_review/pilots/pb/`; results only in the V6/V7 archive tar (`pilots/runs/pb_*`) |
| PA pilot / GeoCalib | V6 pilot A: single-image camera calibration (GeoCalib) and focal pipelines | `.../metric_evidence_review/pilots/pa/` |
| PMCN, H01–H68 | Physical Metric Compatibility Network and its continuation hypotheses | `research_pmcn/PMCN_REPORT.md`; `research_pmcn/continuation/MEASURED_STATUS.md`, `PROGRESS.md` |
| H14 | Frozen factorized camera rule (a known-K gate), confirmed on 40 views at 1,800 tokens | `research_pmcn/continuation/PROGRESS.md:22` |
| H17 | 2.52M-parameter dense RGB CNN trained from scratch on synthetic renders | `research_pmcn/continuation/PROGRESS.md:61` |
| H20 / H24 | Crop/token ensembles with linked crop focal: H20 on DSEC, H24 on TUM (both ViT-B) | `research_pmcn/continuation/PROGRESS.md:64, 98` |
| H22 | TUM, frozen ViT-L at 1,800 tokens: RGB-only vs known focal | `research_pmcn/continuation/PROGRESS.md:96` |
| H27 | Paired-crop fine-tuning loss vs an ordinary fine-tune, replayed on DSEC/TUM | `research_pmcn/continuation/PROGRESS.md:107` |
| H61 | Frozen factorized gate with supplied focal on new DrivingStereo routes | `research_pmcn/continuation/PROGRESS.md:272–274` |
| H62 | RGB-only focal transfer (ViT-B focal fed to the ViT-L solve) on DrivingStereo and TransCG | `research_pmcn/continuation/PROGRESS.md:282–284`; `MEASURED_STATUS.md:8–9` |
| H66 / H68 | H66 is MPS timing of focal transfer. H68 is focal-reliability gating (null) | `research_pmcn/continuation/MEASURED_STATUS.md:14–16` |
| S6 | 1,728-token ordinary adaptation of MoGe-2 ViT-L (.09885 vs .10998 untouched) | `research_reset/CURRENT_STATE.md`; `architecture_v1/s6/` |
| S7 arms | `L1200/L1728/L3600` = untouched model at that token count. `cal` = one global log-scale offset (+0.0719). `cal_family` = per-dataset offset. `CLS` = pretrained scale MLP retrained on cached CLS tokens. `DMC` (`DMC_ce`, `DMC_U`, `DMC_W`) = dense metric consensus, a 64-bin per-pixel log-depth head plus an aggregator; rejected. `FT_lo` / `FT_hi` = decoder fine-tune with the full upstream objective at learning rate 2.5e−6 / 2.5e−5. Splits are `dev` (ARKitScenes + AV2), `s6_dev` and `sun` | `research_reset/architecture_v1/s7/SESSION7_REPORT.md` (arm table) |
| S8 4×4 grid | Oracle low-frequency spatial correction field (held-block −15.4% beyond depth-only) | `research_reset/architecture_v1/s8/SESSION8_REPORT.md` |
| S9 ridge | Grouped residual ridge probes (depth-only, RGB, token features); none improved held families | `research_reset/architecture_v1/s9/FINAL_REPORT.md` |
| R50L11 (R32L11) | S11 fine-tuning arm with 50 (or 32) real training groups, late adaptation and alternating 1,200/1,728 tokens. `@256` is its dev-selected checkpoint | `research_reset/architecture_v1/s11/SESSION11_REPORT.md` |
| R50 / R130 / R158 / S164 | S12's four matched fine-tuning arms: 50, 130 or 158 real training groups, and S164 = 164 groups with synthetic substitution. 384 updates each. `R158@320` was dev-selected | `research_reset/architecture_v1/s12/SESSION12_REPORT.md:13–18` |
| SPECTRA | Outdoor driving dataset (v1.0) with measured LiDAR depth; S12 final panel only | `research_reset/architecture_v1/s12/DATA_PLAN.md:14, 32` |
| Booster | Indoor stereo dataset rich in transparent and reflective objects; S12 confirmation/final panels | `research_reset/architecture_v1/s12/DATA_PLAN.md:13, 31` |
| Middlebury | Middlebury 2021 stereo scenes (7 indoor scenes); S9/S11 diagnostic panel | `research_reset/architecture_v1/s9/FINAL_REPORT.md:8` |
| Boreas | Boreas Road Trip (5 outdoor routes); S9/S11 diagnostic panel | `research_reset/architecture_v1/s9/FINAL_REPORT.md:8` |
| SUN | SUN RGB-D, S7's independent transfer set | `research_reset/architecture_v1/s7/SESSION7_REPORT.md` |
| DSEC, TUM, DrivingStereo, TransCG, T-LESS | Cohorts used by the PMCN continuation hypotheses | `research_pmcn/continuation/PROGRESS.md` |
| ARKitScenes, AV2 | ARKitScenes (indoor phone) and Argoverse 2 (driving): training and dev families of research_reset | `research_reset/architecture_v1/s7/SESSION7_REPORT.md` |
| geo5 cohort | V5's 200-image cohort: 40 each of NYU, DIODE-in, DIODE-out, KITTI and ETH3D, with stored K | `.../v5_macos_20261216/manifests/cohort_v1.json`; `INVESTIGATION_REPORT.md:86` |
| DA3-Metric, UniDepthV2, FoundationGeo, MetricAnything, Depth Pro, Metric3D v2 | Other published metric-depth models used as comparisons (E020 audited the first four with MoGe-2) | `research_reset/E020_AUDIT_REPORT.md`; `research_reset/FOUNDATION_MODEL_COMPARISON.md` |
| BACKLOG item 3 | The unrun PMCN ground-plane/camera-height item | `research_pmcn/continuation/BACKLOG.md` |
| E-ρ, F0, F1, F-B1, F-A1, P1, P2, P5, idea A/B/C | Labels defined inside this file (Rounds 2–3) | this file |

### 0.5 Ideas index

"Proposer" says who first raised the idea in the chat: the **owner**, or the **agents** (some came from the literature). "Status" is the latest verdict in this file; see the cited section for the numbers.

| Short name used in the doc | Plain-language description | Proposer | Round | Current status |
|---|---|---|---|---|
| LLM-alignment techniques → depth | Translate RLVR, deliberative alignment, DPO/IPO/ORPO/SimPO, red-teaming, RepE/steering, probe monitors, instruction hierarchy and constrained decoding (a friend's list) to depth | owner | 1 | Mostly killed. Pieces survive as the zoom-Δ verifier, WiSE-FT, the ground plane and selective prediction (§1.3) |
| Ego-motion sequence scale | In video with known metric camera motion (for example from a phone's tracker), pick the depth scale that makes consecutive frames reproject consistently | agents | 1 | WEAKEN: −10 to −20% on posed frames, ≈0.4. Needs a separate "metric-pose" protocol and owner approval (§2.7, §4.7 #5) |
| Token-count fusion | Take the global scale from a 1,728-token run and the sharper shape from a 3,600-token run | agents | 1 | Pre-registered kill fired; survives only as a Booster-only Pareto note (§2.7, §2.9 #14) |
| WiSE-FT | Weight-space interpolation between the untouched model and the fine-tuned R158 (possibly per module), to win back boundary sharpness lost by fine-tuning | agents | 1 | KEEP with a smaller claim: F1 recovery, raw ±3% (§2.7, §4.7 #12) |
| Zoom-Δ verifier | Use how much the prediction moves under a synthetic zoom as a signal of how wrong its scale is | agents | 1 | KEEP as reanalysis only, 1.5–3%, 20–30% likely (§2.7, §4.7 #18) |
| Ground-plane / rig height | Fit the road or floor plane in the predicted 3-D map; a known camera mounting height then fixes metric scale | agents (= PMCN BACKLOG item 3) | 1 | KEEP, top driving cue: about −14% beyond a per-rig constant (§4.6C, §4.7 #4) |
| Radial/axial correction | A 2–3-parameter spatial correction of depth across the image | agents | 1 | WEAKEN to a headroom diagnostic, 0–2% (§2.7) |
| CLS + FT blend | Fixed-weight average of the CLS-head and fine-tuned scales | agents | 1 | 0.3–1.5%, low priority (§2.9 #17) |
| Camera-standardizing encoder | A front end that normalises every camera to a standard one before depth estimation | owner | 2 | KILL as a zoom fix. The P5 constant-rad/px test and P2 de-shrinkage survive as diagnostics (§2.2) |
| Separate intrinsics network + rewarp | A second network predicts K from the image; the image is warped to a standard camera | owner | 2 | Image-only version KILL. External K (EXIF/metadata), gated per family, is KEEP (§2.3, §4.7 #2) |
| LLM hand-editing weights | An LLM inspects weights and edits them by numerical analysis | owner | 2 | Mostly KILL; only the rank-1 zoom edit survives (§2.4) |
| Rank-1 zoom edit | A closed-form, ROME-style rank-1 change to the scale head so its output responds correctly to zoom | agents | 2 | WEAKEN, ≈25% for a consistency gain (§2.4, §2.9 #13) |
| Huge CNN | A very large convolutional network trained for depth | owner | 2 | From scratch KILL. A frozen ConvNeXt probe is a 1-h stop-test. A CNN edge decoder is KEEP for edges only (§2.5) |
| Transformer / LSTM / looped layers | Swap layer types; "looped" means one block re-applied T times | owner | 2 | KILL for scale; only the looped input warp survives (§2.6) |
| Looped input warp | Repeatedly warp the image toward a canonical focal length using the model's own focal estimate, then re-predict | agents (from the owner's looped-layer idea) | 2 | KEEP as a consistency tool only (§2.6, §2.9 #9) |
| Family-oracle variance decomposition (idea A) | Measure how much scale error is a per-family constant; that bounds every "recognise the camera" method | agents | 2 | KEEP, top diagnostic (§2.8) |
| Selective prediction (idea B) | Abstain or flag when two unlike models disagree on scale | agents | 2 | KEEP, deployment value (§2.8, §4.7 #11) |
| Cue fusion (idea C) | Precision-weighted fusion of independent metric cues with the network's estimate | agents | 2 | KEEP as a framework, once two cues pass (§2.8, §4.4 S6) |
| Camera-session system | The owner's "learn this camera from its first few frames": self-calibrate K and pool scale across a session's frames | owner | 3 | Per-camera constant KILL. Self-calibrated K + session pooling: −8 to −13% on sequences, 0 on stills. Zoom is fixed exactly only when the system owns the crop (§3.0, §4.7 #3) |
| Run full frame, then crop | Deployment rule: predict on the uncropped image and crop the output (or update K algebraically) | agents | 3 | KEEP, very high confidence where the app controls the zoom (§3, feasibility review) |
| Relative/metric split | Treat "perfect relative depth" and "one metric number" as separate problems | owner | 4 | Correct, and already how MoGe-2 works; relative depth is essentially solved indoors (§4.0, §4.1) |
| Civic idea | If relative depth were perfect, separate models recognise objects of known size (for example a 2015 Honda Civic) and use them as rulers to convert relative depth to metres | owner | 4 | Literal per-image form KILL: 3.7% availability, ruler error correlated with network error, negative optimal weight. Survives only in the FUMET/MAGE forms (§4.2, §4.8) |
| FUMET / MAGE form | FUMET: pool object rulers over many frames of one fixed camera into a camera-height constant. MAGE: use rulers as training labels at corpus scale | agents (from the literature) | 4 | FUMET KEEP, conditional on a per-category bias calibration. MAGE KEEP but needs a GPU campaign (§4.0 item 3, §4.6E, §4.7 #8) |
| Humans as rulers | Use people's known stature as a ruler | agents | 4 | K/deployment only; benchmarks have almost no people (§4.2, §4.7 #15) |
| VLM size answers | Ask a vision-language model for object sizes | agents | 4 | KILL at inference (§4.5, §4.8) |
| Range compression | Hypothesis from the Middlebury forensics: the scale head squeezes far rooms toward typical training depths (predicted ∝ GT^0.52 across scenes) | agents | 4 | Untested hypothesis, ≈35% (§4.6B, §4.7 #6) |
| DIODE K provenance | DIODE is evaluated with fx = 1321.38 but trained with the devkit's 886.81, a 0.40 log mismatch | agents | 4 | Mismatch CONFIRMED (§4.11); which value is right is unresolved. Queue item 1 (§4.6A, §4.10) |
| Indoor floor + ceiling priors (#5b) | Camera-height and ceiling-height priors indoors under known K | agents | 4 | −1 to −6% geo5-K, ≈30% (§4.6D, §4.7 #9) |
| Lane width | Lane width as a ruler refining the rig-height cue | agents | 4 | ≈40% to pass (§4.7 #10) |
| Flip-TTA floor | Average predictions over a horizontal flip to measure the head's noise floor | agents | 4 | Diagnostic (§4.6F, §4.7 #13) |
| E-ρ | Cheapest test of session pooling, run from the cached S7 per-image CSV | agents | 3 | Not yet run (§3.1) |

---

## Round 1 (2026-12-23): archive scan + LLM-technique translation

*Context: the owner asked for a scan of the research archive and a brainstorm of what is mathematically likely to improve metric depth, noting that nothing creative had worked so far. He also passed on a friend's list of LLM techniques (RLVR, deliberative alignment, DPO variants, red-teaming/adversarial RL, RepE/steering, constitutional classifiers/probes, instruction hierarchy, constrained decoding) and asked whether any apply here. Terms and names are defined in §0.*

Method: 31 agents read the archive (V5, V6, research_reset S1–S12), proposed about 50 ideas over 14 lenses, and an independent hostile reviewer redid the math, grepped for prior attempts and gave a verdict for each.

### 1.1 Error budget (why creative ideas keep failing)
Decomposition: log(pred/gt) = global scale + low-frequency field + shape.

| Term | Measured evidence | Size |
|---|---|---|
| Global per-image scale | oracle scalar (§0.3) 0.1186 → 0.0417 | ≈65% of raw error |
| Spatial field after scale | 4×4 grid oracle 12–15% beyond depth-only | ≤0.006 AbsRel (~13× smaller) |
| Shape | aligned ≈0.042, unmoved by every method | near floor |

Three binding facts:
1. **The scale error is a shared bias.** Cross-model log-scale correlation is ≈0.84; 62–80% of the variance lies between views of the same scene. Averaging gives Var = σ²(ρ + (1−ρ)/N) ≥ ρσ². Dense metric consensus realised 20–60× its nominal SE.
2. **Few-family corrections do not transfer.** A calibration offset gains +11.6% in-domain and loses 9.1% on SUN (SUN RGB-D; §0.4).
3. **Known intrinsics leave about 75% of the scale variance** (−15% on average) and hurt Middlebury and Booster (datasets: §0.4).

⇒ The remaining gap needs **new per-image metric information**. Re-pooling frozen-feature knowledge cannot supply it.

### 1.2 Ranked survivors
| # | Idea | Expected gain | Confidence | Cheapest falsifier |
|---|---|---|---|---|
| 1 | Sequence-level scale from known metric ego-motion (reprojection grid over s, pooled across frames); separate "metric-pose" protocol | 5–12% composite on sequence data | medium | Residual frame-to-frame correlation of log(s*/s_CLS) on AV2/ARKit dev < 0.25 → kill |
| 2 | Scale from 1,728 tokens + shape from 3,600 tokens (weighted median of the ratio, weights D⁻¹; scale source fixed on dev) | boundary F1 ≈ +0.07 at raw ≈ R158@1728 (S12 arm at 1,728 tokens; §0.4) | moderate | cached outputs only |
| 3 | WiSE-FT (weight-space interpolation; §0.5) per-module interpolation (α_scale = 1, α_shape ≈ 0.3–0.5) | +0.02–0.04 F1, keeps ~90% of raw; 0–3% raw | medium | 5 α on dev; check that the weights exist |
| 4 | Zoom-pathway disagreement Δ as a regressor of scale error | 3–8% raw if r ≈ 0.3–0.45 | ≈35% to exceed 3% | dev CV \|r\| < 0.2 → kill |
| 5 | Ground plane + camera-height prior ("U+H" protocol) | driving per-rig −25 to −35%; mixed −5 to −12%; indoor ≈0 | medium-low | std of implied height > 0.18 or ρ > 0.4 → kill; never take the prior from KITTI |
| 6 | Radial/axial + tilt parametric spatial correction (3 params) | 20–50% of the grid headroom | 35% pass, 90% informative | < 25% of grid gain → close the spatial programme |
| 7 | Fixed-weight CLS + FT blend | 0.3–1.5% | medium | ρ > 0.9 → stop |

Free diagnostics first:
- (a) ρ between CLS and FT residuals, and between frames
- (b) per-group bias/MAD of CLS errors
- (c) a CLS + patch-token probe vs a family-one-hot baseline
- (d) seed variance on the R158 −7.3% result

### 1.3 LLM techniques → depth (verdicts)
| Technique | Verdict | Reason |
|---|---|---|
| RLVR | only the verifier survives (#1) | depth is differentiable; LiDAR rewards are just supervision; epipolar rewards are scale-blind |
| Deliberative alignment | view averaging dead; disagreement-as-verifier kept (#4) | C4 (§0.4) shows view-specific error is small (ρ ≥ 0.9); E013/E014 cost 2–12% |
| DPO/IPO/ORPO/SimPO | preference part killed; anchor → WiSE-FT (#3) | the verifier ceiling is ≤13%; a KL anchor preserves the bias |
| Red-teaming / adversarial RL | mostly killed | DRO protects only seen groups; crops were already tried |
| RepE / steering | diagnostic only | contained within what the retrained CLS head can represent |
| Probe monitors / constitutional classifiers | deployment flag + conformal intervals | redistributes risk, adds no information |
| Instruction hierarchy | N/A | — |
| Constrained decoding | only the ground plane survives (#5) | object sizes usable in 3.7% of images; vanishing points failed E040–E042 (§0.4); ordinal constraints are scale-invariant |
| MoE router, STaR/ReST self-training, SAE, per-image TTT | killed | shared bias defeats filters; regime not seen in training |

### 1.4 Takeaways
- Single-image frozen-feature tricks have a combined ceiling of about 0–8%.
- Big gains need new metric evidence (ego-motion, camera height, outdoor K) or broader metric supervision over depth range and field of view.
- #2 and #3 are cheap and fix the recurring boundary-F1 regression.
- Caveat: reviewers disagree on the size of the scale term (E|log err| ≈ 0.13 vs the 0.077 gap), so treat percentages as ±30% relative.

---

## Round 2 (2026-12-23): camera canonicalization, architectures, looped layers, LLM weight editing, deeper development

*Context: the owner asked about the zoom/crop problem (zooming into a frame changes the predicted depth). Would an encoder that first standardises for camera type help, or a separate network that predicts the camera intrinsic matrix so the image can be transformed to a standard camera? He also asked whether a smart LLM could tweak weights by hand through numerical analysis, whether a huge CNN would help, and about transformer, LSTM and looped layers (one block re-applied a fixed number of times). Survivors from Round 1 were developed further.*

Method: this round is analysis only. Nothing was executed and no file other than this one was changed. Twelve hostile reviewers redid the arithmetic, grepped the repo for prior attempts and assigned verdicts, and a completeness critic then cross-checked the sections against each other. No web search was run, so the literature named below is recalled from memory and **unverified**.

Labels: **MEASURED** numbers carry a source path relative to the repo root. Every gain is **DERIVED** or **SPECULATIVE**. Unless a line says otherwise, the protocol is MoGe-2 ViT-L, raw AbsRel, unknown intrinsics (U).

### 2.0 What changed since Round 1

**PMCN was missing from Round 1.** research_pmcn/, the "Physical Metric Compatibility Network" in commit 45be3fd, ran a spectral "statistical ruler" and then a continuation campaign covering H01–H68 (MEASURED, research_pmcn/PMCN_REPORT.md, research_pmcn/continuation/MEASURED_STATUS.md):
- **Texture rulers failed.** With frozen MoGe-2 geometry, PMCN scored 0.157 (0.147 after recalibration) against 0.118 for plain MoGe-2. With oracle geometry it scored 1.287 against 1.175 for texture regression.
- **Known K works, but only on some families.**
  - TUM (H22): known focal 0.11225 vs RGB-only 0.20172.
  - DrivingStereo (H61): the gate with focal 0.08819 vs 0.09606.
  - H14 frozen camera rule: 0.08579 vs 0.08870 for calibrated MoGe-2.
- **Every learned or derived focal flips sign across families.**
  - H62: −34% on DrivingStereo, +52% on TransCG.
  - H68: reliability gating was null (0.12246 → 0.12029).
  - H27: a paired-crop loss scored 0.17123 against 0.16848 for an ordinary fine-tune on DSEC, and fine-tuning hurt TUM (0.16722 frozen → 0.22047).
- **Small CNNs trained from scratch are poor.** H17 (2.52M parameters, synthetic data) reached 0.40006 raw on held-out data.

**Session 12 known-K split** (S12 arms and the SPECTRA/Booster datasets: §0.4) (MEASURED, research_reset/architecture_v1/s12/SESSION12_REPORT.md, R158 weights, 1,728 tokens):
- SPECTRA raw: 0.28157 (U) → 0.16990 (K), which is −39.7%.
- Booster raw: 0.22081 → 0.24921, which is +12.9%, so K hurts here. Booster aligned improves, 0.04440 → 0.03030.

**No new sessions exist.** There is no s13 directory and no newer campaign.

### 2.1 Zoom inconsistency, decomposed (the central fact for every camera question)

E020 setup (MEASURED, research_reset/E020_AUDIT_REPORT.md): 191 images. Each image is centre-cropped by a factor k and resized back to a 384 short side, so the token count stays fixed. Δ is the change in log median depth on identical GT pixels; the ideal is 0.

| ViT-L | k=1.5 \|Δ\| | k=2 \|Δ\| | Focal response (actual / ideal log k) |
|---|---|---|---|
| U | 0.105 [0.085, 0.124], mean Δ −0.054 | 0.169 | 0.335/0.405 = **β 0.827**; 0.551/0.693 = **0.795** |
| K (true focal) | 0.063 [0.049, 0.072], mean +0.018 | 0.107 | (focal supplied) |
| Interpolation control | 0.009–0.029 (report text; the digest's (an internal agent summary, §0.3) 0.004 is superseded) | | |

Two components:
- **(i) Context fluctuation.** Near zero mean, about 0.06 at k=1.5. It survives true K in every model family: DA3-Metric with K scores 0.070, MoGe-2 with K scores 0.063.
- **(ii) Systematic focal under-response.** It contributes −(1−β)·log k = −0.070 nats at k=1.5 and −0.142 at k=2 (DERIVED).

The governing rule, which reconciles conflicting statements in the reviews:

> **A fix that preserves full-view context cannot get |Δ| below about 0.063 (k=1.5).** Going below that requires discarding the wider view's context, and the archive measures roughly 50% more scale error at narrower FoV (FAILURE_MODE_ANALYSIS §3).

So the ceiling for anything that repairs component (ii) is a 40% reduction in |Δ| at k=1.5 (0.105 → 0.063) and 37% at k=2 (0.169 → 0.107), DERIVED.

Zoom consistency and k=1 accuracy are separate quantities. True K improved k=1 AbsRel (0.127 → 0.105) because it corrects **absolute** focal error, not β. Absolute focal bias is family-dependent: mean log(f̂/f) is −0.188 on DIODE-in, −0.113 on DIODE-out and −0.016 on KITTI (MEASURED, FAILURE_MODE_ANALYSIS §3).

**Open blocker, resolve before any decomposition experiment.** The aggregate "CLS ΔS" is −0.118 under both U and K. But the per-image records field `delta_S` reads +0.406 ≈ log 1.5 under K for nyu_000 (research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl). That means either two different quantities share a name, or the aggregate is mislabelled. The coupling null, the rank-1 edit and the canonical gain g all depend on which reading is correct.

**Open question: is β Bayes shrinkage or a defect?** Regress log f_true on log f̂ across images.
- Bayes shrinkage predicts a slope of about 1, so inverting β would hurt k=1 accuracy.
- A learned defect predicts a slope of about 1/β ≈ 1.2.

This test uses the same cached focals as §2.7, step 1, and has not been run.

### 2.2 Owner question: "an encoder that first standardizes for camera type?"

**Opinion: it will not fix the zoom problem, and the version with a camera estimator is already measured as failing.**

**Why it fails.**
1. **"Equivariant by construction" is false in practice.** A canonicalizing encoder is equivariant only if its camera estimate f̂ is exactly equivariant. Every measured U estimator under-responds (β 0.37–0.89 across families), so canonicalization moves the −(1−β)·log k error into the focal estimate rather than removing it.
2. **It already exists and stays inconsistent.**
   - DA3-Metric (canonical f=300; external models: §0.4) with true K: |Δ| 0.070, scale error +12%.
   - UniDepthV2's explicit camera module is the least consistent model, with a 37% focal response.
   - FoundationGeo, despite focal-diverse training, is the worst under U: 0.149 at k=1.5, 0.232 at k=2.
   - MoGe-2 already trains with FoV-crop augmentation (relative FoV 0.5–1.0).

   All of these are MEASURED, E020.
3. **Resampling to a standard camera confounds two effects.** It changes the token count, and at fixed weights the token count alone moves raw error about 10% in a family-dependent direction:
   - Booster: 0.22081 → 0.24377.
   - SPECTRA: 0.28157 → 0.30562.
   - H20 DSEC improved while H24 TUM worsened.

   All MEASURED. Any camera-canonical test must hold the token budget fixed.

**Surviving pieces.**
- **P5 constant-rad/px diagnostic (KEEP, top diagnostic).** With true K, downscale the zoomed view by k so it reproduces the original crop at the original px/rad. If the crop-at-native-resolution |Δ| stays near 0.06, component (i) is context loss and nothing in the encoder can fix it. If it falls below 0.04, the backbone's resolution sensitivity is responsible. Cost: 191 cheaper forwards. Confidence that the result is informative: high.
- **P2 global de-shrinkage, f_corr = f̂·k^(1/β−1) applied when k is known (KEEP, diagnostic).**
  - Noise is amplified by 1/β = 1.21–1.26.
  - Expected: |Δ| −15 to −35% (ceiling −40%), k=1 AbsRel +1 to +5% (SPECULATIVE).
  - Kill if the per-family β spread exceeds ±0.1, or if k=1 worsens by more than 2%.
- **P1 multi-zoom test-time fusion (WEAKEN).** Averaging log f̂(Z_k I) − log k over k ∈ {1, 1.25, 1.5} gives a bias of −(1−β)·mean(log k) ≈ −0.173 × 0.209 ≈ **−0.036**. Over k ∈ {1, 1.5, 2} the bias is −0.073.

  This pulls focal **low**, and a low focal means depth that is too near (corr −0.37 to −0.78, MEASURED). Expected k=1 change: 0 to +3% (worse).
- **Ray-map conditioning (KILL).** UniDepthV2 has it and is the least consistent model.

### 2.3 Owner question: "a separate network to predict K, then transform to a standard camera?"

**Opinion: no. Feed accurate external K (EXIF, metadata or calibration) as conditioning, gated per family. Do not build an image-only estimator.**

**Math (corrected; DERIVED unless marked).** Let σ_U and σ_K be the log-scale error SDs without and with true K, and σ_x the focal error of the estimator. A two-stage system beats U only if

  σ_x² < σ_U² − σ_K²

evaluated **per family**:

| Family | σ_U, σ_K (MEASURED raw as proxy) | Break-even σ_x |
|---|---|---|
| TUM (H22) | 0.2017, 0.1123 | √(0.2017² − 0.1123²) ≈ **0.17** |
| SPECTRA (S12) | 0.2816, 0.1699 | ≈ **0.22** |
| Booster (S12) | 0.2208, 0.2492 | **none**: K is worse at σ_x = 0 |
| Pooled | 0.127, 0.110 | ≈ 0.06 |

GeoCalib's (single-image calibrator, §0.4) implied focal noise: σ_x² = σ_tot² − σ_η² = (0.168–0.184)² − 0.0121 ⇒ **σ_x ≈ 0.13–0.15**. That is roughly 2× the pooled break-even, which is consistent with the measured +32 to +45% AbsRel loss (MEASURED, PREVIOUS_RESEARCH_REVIEW §2.8–2.9).

**Bias correction is capped and already captured.** The mean |focal bias| over the five families is 0.077. If it transferred fully to depth, removing it would give −21%. The measured consensus gain is only −6.3%, matching a constant-bias control at −6.0% (MEASURED). Back-solving, only ≈0.043 of log bias reaches depth, about 0.56× the focal bias. The remaining bias-removal headroom is about 0.

**Pooled gain for external K with error σ_x:** gain ≈ 1 − √(σ_K² + σ_x²)/σ_U.
- σ_x = 0.03: √(0.110² + 0.03²) = 0.114 → **−10%**.
- σ_x = 0.05: 0.121 → **−5%**.

The information argument holds: I(D; I_canon, f̂) ≤ I(D; I) when f̂ is computed from I. Only EXIF or metadata adds new information.

**Verdicts.**
- **Image-only intrinsics network plus pixel rewarp: KILL.**
  - Image-only K estimators fail leave-one-dataset-out, since dataset identity is decodable at 0.98.
  - GeoCalib is far above break-even.
  - DA3 and UniDepthV2 contain this design and remain zoom-inconsistent.
- **External K as gated conditioning: KEEP.**
  - Expected: −5 to −10% pooled where EXIF is accurate (medium confidence).
  - Up to −40% on TUM, SPECTRA and driving-like families (medium-high; the known-K arm is MEASURED).
  - Harmful on Booster and Middlebury-like families without a gate. H14 is the existing factorized gate.
  - With availability p and correctness c: gain ≈ p·[c·G − (1−c)·L_bad]. At p=0.6, c=0.9, G=0.15, L_bad≈0.3: ≈ **6%**.
  - Protocol: dataset-supplied K is "known-K", not deployment EXIF. Report the two separately.
- **Shrinkage-weighted focal fusion: WEAKEN.** Expected 0 to −3% over the constant-bias control. Kill below 1%.
- **Canonical fine-tune with focal-noise augmentation: WEAKEN.** Expected 0 ± 5%, low confidence. Run it only if the noise curve below shows a steep, family-consistent slope.
- **Decisive cheap test: per-family focal-noise injection curve.**
  - Cached ViT-L in K-mode, log-normal noise σ ∈ {0, 0.02, 0.05, 0.10, 0.15, 0.20}, fixed token budget, ≈191×6 forwards (≈20 min on MPS, DERIVED from the H66 ≈1.1 s/view).
  - Predicted: pooled crossover ≈ 0.06; TUM and SPECTRA crossovers ≥ 0.15; Booster never crosses.
  - Falsifier: pooled crossover above 0.10, or TUM crossover below 0.08.
  - This curve is the acceptance bar for any future calibrator.

### 2.4 Owner question: "a smart LLM tweaking weights by numerical analysis?"

**Opinion: it will almost certainly not improve held-out metric accuracy. One rank-1 edit is a defensible consistency experiment.**

**Bandwidth.** An LLM can meaningfully inspect about 10⁴–10⁵ numbers, against about 3×10⁸ ViT-L parameters. Hand edits are therefore limited to scalar, vector or rank-1 changes. Where a closed form exists, a solver computes it exactly, so the LLM's only distinct contribution is choosing **constraints**: anchors, invariances, and which symbolic term to try.

**The binding limit is data.** There are about 4–10 families, and scale errors correlate across model families at a median of about 0.84 (MEASURED on HAMMER only, PREVIOUS_RESEARCH_REVIEW line 60).

**Verdicts.**
- **Closed-form ridge refit of CLS→scale: KILL.**
  - With N=191 and d≈1024 the problem is underdetermined.
  - The nearest prior is the S9 ridge (§0.4). Against the untouched held-family U raw of **0.12154** (MEASURED, research_reset/architecture_v1/s9/FINAL_REPORT.md), its arms scored 0.12252 to 0.12451, which is **0.8–2.4% worse**.
- **Rank-1 "zoom-equivariance" edit, ROME form: WEAKEN, but the best of this family.**
  - Edit: W′ = W + a·vᵀ, with v = C⁻¹Δū / (ΔūᵀC⁻¹Δū) and a = log k − W·Δū. Here Δū is the average feature change under zoom.
  - Target: add (1−β)·log k, which is 0.070 at k=1.5 and 0.142 at k=2.
  - Bound: |Δ| ≥ 0.063 / 0.107, the K arm.
  - The prior coupling fix moved |Δ| only 0.105 → 0.103 (MEASURED, p3_coupling_check.txt), which is within parity noise. So the CLS head does not simply follow f̂.
  - C needs shrinkage, because 191 samples in 1024 dimensions make it singular. Anchors must be family-split, or the edit will shift DIODE-in's −0.188 focal bias.
  - Expected (SPECULATIVE): |Δ| −0.01 to −0.03; k=1 AbsRel 0 ± 1%. About 25% chance of a consistency gain and under 10% for an accuracy gain.
  - Cost: about 573 forwards (≈11 min on MPS) plus a closed-form fit.
  - Kill if |Δ| improves by less than 0.01, or k=1 worsens by more than 1%.
- **Physics-tied multi-crop regression: WEAKEN, because of a math error.**
  - Fitting log f̂_j = a + α·log k_j gives an intercept equal to the k=1 estimate, so it still carries the full bias.
  - The "consensus" estimator is biased toward a low focal: −0.073 over k ∈ {1, 1.5, 2}.
  - What survives is scale-only, variance-weighted averaging on shared pixels, essentially H20/H24 (DSEC −28%, TUM +16%, MEASURED).
- **LLM reads residuals and proposes symbolic terms: WEAKEN to hypothesis generation.** Every proposed term must pass leave-one-family-out (LOFO).

  A recurring error: a correlation was used as a slope. The correct form is **slope = r·σ_y/σ_x**, with both SDs measured.
- **Pruning and BitFit/bias edits: KILL.** They have no mechanism for scale or zoom.

### 2.5 Owner question: "a HUGE convolutional network?"

**Opinion: capacity is not the bottleneck. A large CNN is not a scale fix, but a CNN decoder for edges is defensible.**

**Data-processing inequality.** For any head g on a frozen encoder z = E(x), I(s*; g(z)) ≤ I(s*; z). The archive has already exhausted head capacity: more than 9 head classes failed LOFO (MEASURED, §F of the digest).

**Two-point scaling toy (very low confidence).**
- ViT-B (≈86M parameters, |Δ| 0.126) → ViT-L (≈304M, 0.105).
- α = ln(0.126/0.105)/ln(3.5) ≈ 0.15.
- At 10× parameters: |Δ| ≈ 0.105·10^−0.15 ≈ **0.074**, which is still not better than known K (0.063). DERIVED.

**Corrections.**
- The digest's "ViT-B vs ViT-L ρ 0.72" is actually **ViT-L vs FoundationGeo, 0.68 (U) / 0.72 (K)**, with a measured unlike-pair ensemble floor of **0.82σ** (PREVIOUS_RESEARCH_REVIEW line 59).
- Ensembling formula: σ_avg/σ = √((1+ρ)/2), which is 0.959 at ρ=0.84 and 0.866 at ρ=0.5. Unlike-model ensembles are therefore not useless. The real question is whether a CNN decorrelates more than FoundationGeo does.
- The claim that "Metric3D's ConvNeXt shares the 0.84 bias" has no evidence: Metric3D v1 was never audited here.

**Verdicts.**
- **From-scratch giant CNN (ConvNeXt-XL, InternImage-H, RepLKNet-XL): KILL.**
  - It would have about 2.6×10⁵ parameters per training frame on the 1,365-frame S7 set.
  - The H17 precedent scored 0.40006 raw.
  - No GPU is authorized, and the 30 GB cap rules out the data.
- **Frozen pretrained ConvNeXt probe: WEAKEN to a 1-hour stop-test.**
  - Measure the LOFO residual correlation against MoGe-2, not y* directly.
  - Kill if ρ_LOFO > 0.6, or if it does not beat the MoGe+FoundationGeo pair.
  - About 75% likely to show no gain.
- **CNN refinement decoder on frozen ViT-L, aligned-only loss, scale frozen: KEEP (edges only).**
  - Motivation (MEASURED, S12): more tokens raised Booster boundary F1 from 0.4955 to 0.5705 but worsened raw error.
  - Worked example: if 10% of pixels are boundaries at 2× mean error, they carry 0.2/1.1 = 18% of aligned error. Halving that gives about **−9% aligned** and about 0% raw.
  - Expected: 3–9% aligned, about +0.05 F1, raw ±1%. Confidence about 45%.
- **Scale-equivariant CNN head (SESN/scale-space): WEAKEN.**
  - Capped at the known-K |Δ|.
  - Equivariance gives only relative consistency; absolute focal still comes from a learned prior.
  - About 25% likely to beat the crop ensemble.

### 2.6 Owner question: "transformers, LSTMs, looped layers?"

**Rule (DERIVED).** For raw metric error, a layer matters only if it adds information about the global scale s. Shape is movable, as S12 shows with tokens moving F1, but raw AbsRel is insensitive to it.

| Layer idea | Verdict | Math / evidence |
|---|---|---|
| Bigger ViT, Swin, Mamba, more tokens | KILL for scale | More tokens worsened raw error: Booster 0.22081→0.24377, SPECTRA 0.28157→0.30562 (MEASURED) |
| FiLM / camera cross-attention with **known** K | KEEP (narrow) | Ceiling is the K arm: TUM −44.4%, SPECTRA −39.7%, Booster +12.9%. Needs a gate (H14, H61) |
| FiLM with **estimated** K | KILL | Inherits β < 1; GeoCalib +32–45% |
| LSTM / ConvGRU loop over depth (RAFT-style) | KILL | No correlation volume, so iterations add no evidence. RAFT/IGEV loops work because each step re-queries stereo cost. Metric3Dv2 already has a ConvGRU and sits in the ρ≈0.84 cluster |
| GRU over multi-zoom crop scale estimates | WEAKEN | Upper reference is the H20 crop ensemble: DSEC −6.6% (0.11699→0.10926), reversed on TUM +15.8%. Test a LOFO linear combiner first; if it fails, a GRU will too |
| Looped/DEQ/ACT head on frozen tokens | KILL for scale; keep a closure test | Same Bayes risk as an untied head of equal capacity (DPI). Test T ∈ {1…16} against a FLOP-matched untied control. ≈85% chance all T fall within the T=1 CI |
| **Loop through the input warp** (iterated canonicalization) | KEEP, as a consistency tool only | See below |
| Scale-free ConvGRU shape refiner | WEAKEN | Up to +0.02 F1, no scale gain, ≈30% |
| CRF / deformable / graph post-process | WEAKEN → boundary tool | Shift-invariant, so raw gain is about 0. Target: recover R158's edge precision 0.734→0.674 (that loss is measured against R50) |

**Looped input warp, worked math (DERIVED).** Model the focal response as log f̂(ℓ) = b + rℓ + (1−r)μ. Warp the image toward a canonical f_c, then re-estimate. The error evolves as

  e_{t+1} = (1−r)·e_t + b + (1−r)(μ − log f_c)

This contracts at rate |1−r|, which is 0.17–0.20 for ViT-L and 0.11–0.63 across families. For ViT-L, the differential error goes 0.070 → 0.012 → 0.002 nats. The fixed point e* = [b + (1−r)(μ − log f_c)]/r does not depend on ℓ, so the result is zoom-consistent.

There are two costs:
1. With crop-in canonicalization (f_c ≥ every view's focal), both views converge to the same physical crop. Δ can then approach resampling noise, about **0.03**, which is below the 0.063 ceiling, but only by discarding context. Zoom-out plus padding reintroduces Δ and makes inputs out-of-distribution.
2. The absolute bias is amplified by 1/r: DIODE-in −0.188/0.83 ≈ −0.23, DIODE-out −0.14.

Expected:
- |Δ| at k=1.5: 0.105 → 0.03–0.063 (≈60% chance of at least a 30% drop).
- Raw: neutral to −10% on driving, TUM and DSEC-like families; worse on DIODE, Booster and Middlebury.

Kill if the empirical contraction ratio is ≥0.9, if |Δ| is ≥0.095, or if raw worsens on at least 2 of 4 families. Cost: about 4,600 forwards, 2–3 h.

This is the only place a "looped layer" idea plausibly helps, and it buys consistency, not accuracy.

**Canonical warp plus focal gain g (WEAKEN).**
- D = D_c·(f̂/f₀)^g with g = 1/β ≈ 1.21 multiplies focal error by g.
- DIODE-in gains about 0.21×0.188 ≈ 0.04 nats of extra bias at k=1, and the variance scales by g² ≈ 1.46.
- Report the g=1 arm; it is the real candidate.

### 2.7 Development of Round-1 survivors

- **#1 Ego-motion sequence scale: WEAKEN** (the corrected gain still ranks high).
  - **Prior attempt exists.** E0 consensus labels on 142 ARKitScenes scenes were inconclusive at 21% coverage, with all point estimates on the failure side (+3.9% / +8.5%). A triangulation study was interrupted (PREVIOUS_RESEARCH_REVIEW.md:70).
  - PTC-Depth is already cited (s8/SESSION8_REPORT.md:40) and is the baseline to compare against.
  - Corrected: the H14 baseline √(0.08579² − 0.06²) = 0.0613 implies a current log-scale noise of about 0.077. The method helps only if σ_eff < 0.077, a margin of about 1.5–2×, not 4–6×.
  - With σ_eff 0.04–0.06: H14 raw 0.0685–0.0768 (**−10 to −20%**); TUM about −27% at σ_eff = 0.05.
  - The extra error term is pixel-subset bias, guessed at 0.02–0.05 (SPECULATIVE).
  - Stereo-only runs are a math check only: an SGM-median baseline is needed, and GT may be circular.
  - It bypasses E020 component (i) rather than fixing it.
  - Scope: a "metric-pose" protocol needs owner approval under AGENTS §2.
- **#2 Token-count scale/shape fusion: its kill criterion has already fired on per-image means** (MEASURED, research_reset/architecture_v1/s12/results/per_image.csv).
  - The pre-registered kill condition is "aligned at 3600 tokens > aligned at 1728 tokens", and it holds in U on both families: Booster +0.00135, SPECTRA +0.00643.
  - SPECTRA's first-order fused raw change (+0.0064) exceeds the +0.005 margin.
  - What survives: a Booster-only Pareto note (raw about equal, F1 +0.109 on per-image means), plus a LOFO λ blend recorded as a null (70% confidence it is null).
  - The weighted-median variant is killed. Reweighting a lognormal by 1/t gives c* = e^(−σ²)·median, so it is a −2.2 to −6.1% hidden near-bias anchored on L-vs-H disagreement rather than truth.
  - Name one aggregation (per-image mean or report pooled) in pre-registration.
- **#3 WiSE-FT: KEEP, with a smaller claim.**
  - The baseline was wrong: 0.734→0.674 edge precision is R158 vs **R50**, not vs untouched.
  - Against untouched (MEASURED, SESSION12_REPORT.md:42–43):
    - Booster confirmation: raw −0.02877 and F1 −0.21955.
    - Booster final: raw +0.00068 (CI spans 0) and F1 −0.07445.
  - So R158 costs boundary quality and buys no raw gain on final, which strengthens the case for partial reversion.
  - Plan: run the diagonal θ₀ + α(θ_R158 − θ₀), α ∈ {0, 0.25, 0.5, 0.75, 1}, plus an LMC barrier check, then a 3×3 head/trunk grid. Watch head/trunk co-adaptation.
  - Expected: 30–60% F1-gap recovery at +3–10% composite cost. About 0.5 chance of an interior Pareto point.
  - Cost: about 1.5 h on MPS.
- **#4 Zoom-Δ verifier: KEEP, reanalysis only.** Records already exist with delta_med, delta_S, delta_Z, focal_ratio_log and e_* for all 6 models, so this needs zero inference.
  - **Coupling artefact.** Δ = e_z − e implies corr(Δ, e) ≈ −0.71 even with no information. Only out-of-family prediction counts.
  - **Corrected variance budget.** The measured mean|Δ| 0.105 implies SD_Δ ≈ 0.13, so r ≤ 0.052/0.13 ≈ **0.40** (not 0.55). Expected within-family r: 0.15–0.35.
  - Gain: at r = 0.25, residual SD × √(1 − 0.0625) → about **3%** log-error cut, or 1.5–3% raw.
  - Under K, delta_S contains the injected log k, so cross-mode pathway features are killed.
  - About 20–30% likely to pass.
- **#5 Ground plane: KEEP, with an inverted kill rule fixed.** It is also the unrun BACKLOG item 3 in research_pmcn/continuation/BACKLOG.md.
  - Derivation: ĥ = s·h*(1+ε)/a, so the global scale s cancels, and U-mode retains +log a.
  - **High ρ(log ĥ/h*, log s) means success**, so Round 1's "ρ > 0.4 → kill" was backwards. The new kill: RMS(residual) ≥ 0.6·RMS(log s), or availability below 50% of driving frames. Also kill if SD(log h*) > 0.05 per rig.
  - h0 must be the dev-split median from GT plane fits, labelled as rig metadata.
  - Zoom: E|Δ| = 1.13σ_ε ≈ 0.034–0.056 for independent crops, lower if correlated. Availability likely collapses at k ≥ 2.
  - Expected: K+H on driving rigs −5 to −12% raw (≈60% confidence). U+H depends on focal bias: little gain at DIODE-out-like bias (0.113).
  - Use non-exposed rigs only: AV2, DSEC, DrivingStereo, Boreas.
- **#6 Radial/axial/tilt: WEAKEN to a headroom diagnostic.**
  - Radial term at the image edge (φ=31°, a=e^0.113): ≈2.96%; image mean ≈1.5%. At KITTI bias: 0.47%. It is about 0 if the network predicts z rather than range.
  - Use an axial γ₂·(1/D − mean(1/D)), not the log form.
  - Drop tilt; it is the P1 plane normal.
  - Expected: 0–2%, ≈15%.
- **Data-scaling exponent (α=0.066, "11.7×", "220×"): KILL.**
  - S12 arms had only 384 updates, so R158 sees each group ≈2.4 times and R50 ≈7.7 times. That makes it compute-limited, not data-limited.
  - The dev composite is half aligned error.
  - A third point exists (S11 R32L11), but under a different protocol.

### 2.8 New ideas this round

- **A. Family-oracle variance decomposition (KEEP, top priority, diagnostic).**
  - Var(e) = Var_f(E[e|f]) + E_f[Var(e|f)]. The residual SD √E[Var(e|f)] bounds every method that only recognizes camera or dataset type: learned K, ridge, LoRA heads.
  - Worked example (SPECULATIVE): a 40% between-family share gives 0.127·√0.6 ≈ 0.098, a −23% ceiling.
  - If the share is below 20%, close the head/LoRA program and invest only in per-image new information.
  - Use a group bootstrap; 4–10 families make the CIs wide.
- **B. Selective prediction from unlike-model disagreement (KEEP, deployment value).**
  - d = log s₁ − log s₂, Var(d) = 2σ²(1−ρ), corr(d, e₁) = √((1−ρ)/2) ≈ 0.39 at ρ = 0.70.
  - Abstaining on the top 20% of |d| plausibly cuts retained mean |e| by 10–15% (SPECULATIVE). Combine with the zoom Δ.
  - Report risk-coverage curves under LOFO and count abstentions (AGENTS §6). Full-coverage AbsRel is unchanged.
  - About 55%.
- **C. Precision-weighted fusion of metric cues (KEEP as framework).**
  - Backbone prior N(μ, s²) with s ≈ 0.08 (from the calibration audit below). Cues are known K, ground height and ego-motion.
  - Posterior SD = (1/s² + Σ1/σ_c²)^(−1/2). With s = 0.08 and σ_c = 0.05: **0.042**, which is −47% vs −37% for hard replacement.
  - It replaces ad-hoc gates automatically, but cannot remove bias (Booster K may be bias). Use the full covariance, because the U-mode ground cue shares log a.
  - About 40% to beat the best single cue by ≥3%. Build it only once two cues pass.
- **D. EXIF focus distance as a one-point metric anchor (WEAKEN, parked).** Expected σ_c 0.1–0.3 indoors, giving a fusion weight of only 7–40%. Count availability first. About 15%.
- **Calibrated scalar-scale uncertainty (KEEP).** Factor log D = a + b.
  - From E|Δ| = 0.105 with mean −0.054: SD_Δ ≈ 0.11, so s ≈ 0.11/√2 ≈ **0.08**.
  - That is wider than the measured implicit SD of 0.050–0.067, so honesty costs 20–60% sharpness.
  - The −0.054 mean is a bias that s cannot absorb.
  - About 60% chance of nominal per-family coverage.

### 2.9 Merged ranked table (Round 1 + Round 2 survivors; all gains DERIVED/SPECULATIVE)

| # | Idea | Expected gain | Confidence | Cheapest falsifier |
|---|---|---|---|---|
| 1 | **Merged E020 analysis**: family decomposition (A) + per-family β + reverse-regression Bayes/defect test + LOFO slope/intercept (merges de-shrinkage, shrinkage inversion, the g fit and the multi-k verifier) | Decides 5 proposals. Zoom \|Δ\| −15 to −35% (ceiling −40%); k=1 0 to +5% | high that it is informative | k=1 worse >1% on any held-out family, or \|Δ\| reduction <0.02 → kill all slope fixes |
| 2 | External K (EXIF/metadata), gated per family; preceded by the focal-noise curve | −5 to −10% pooled if accurate; up to −40% TUM/SPECTRA-like; harmful on Booster without a gate | medium / medium-high | Pooled crossover >0.10 or TUM crossover <0.08 |
| 3 | Ground plane + rig height (K+H), driving | −5 to −12% raw | ≈60% | SD(log h*) >0.05; RMS residual ≥0.6·RMS(log s); availability <50% |
| 4 | Ego-motion sequence scale (metric-pose protocol; owner approval) | −10 to −20% raw on posed frames | ≈0.4 for ≥10% | σ_eff ≥0.077, gain <3%, or coverage <50% |
| 5 | Constant rad/px crop test (P5) | diagnostic: separates context from resolution | high | \|Δ\| ≥0.06 → component (i) is irreducible |
| 6 | WiSE-FT diagonal, then head/trunk grid | 30–60% of the F1 gap recovered at +3–10% composite | ≈0.5 | No interior Pareto point outside the paired CI |
| 7 | Selective prediction (B) | −10 to −15% mean \|e\| at 80% coverage | ≈55% | Flat LOFO risk-coverage curve |
| 8 | CNN refinement decoder (aligned loss, frozen scale) | −3 to −9% aligned, +0.05 F1, raw ±1% | ≈45% | Raw worse than CI, or F1 gain <0.02 |
| 9 | Looped input-warp canonicalization | \|Δ\| → 0.03–0.063; raw −10% to worse by family | ≈60% for \|Δ\| drop ≥30% | Contraction ≥0.9, \|Δ\| ≥0.095, raw worse on ≥2/4 families |
| 10 | Cue fusion (C) | ≥3% over best single cue | ≈40% | Run only after 2 cues pass |
| 11 | Scale-uncertainty calibration | 0 raw; enables 7, 10 | ≈60% | Per-family coverage off nominal |
| 12 | Zoom-Δ verifier (reanalysis) | 1.5–3% raw (U) | 20–30% | Within-family \|r\| <0.2 or LOFO gain <2% |
| 13 | Rank-1 zoom-equivariance edit | \|Δ\| −0.01 to −0.03; k=1 0±1% | ≈25% | \|Δ\| gain <0.01 or k=1 worse >1% |
| 14 | Token fusion, Booster-only Pareto + LOFO λ | raw ≈0, F1 +0.07–0.11 on Booster only | 40% Booster, <15% cross-family | Paired cluster bootstrap |
| 15 | CRF/graph boundary post-process | boundary F1 only | medium-small | No F1 gain on cached R158 |
| 16 | Radial/axial (1/D) headroom | 0–2% | ≈15% | <25% of grid headroom |
| 17 | Fixed CLS+FT blend (Round-1 #7) | 0.3–1.5% | medium | ρ >0.9 |
| 18 | Stratum (depth × FoV) coverage analysis | <3% at the current budget | ≈15% for >5% | Per-bin R50→R158 gain unrelated to added groups |
| 19 | ConvNeXt frozen probe (stop-test) | 0–5% | ≈25% | ρ_LOFO >0.6 |
| 20 | Scale-only multi-crop averaging | ≈0% on average, sign site-dependent | ≈30% | Held-out family loss > its CI |
| 21 | Looped-head closure test | null expected | 85% null | All T within the T=1 CI |

### 2.10 Kills (one line each)

- Image-only intrinsics network + rewarp: break-even σ_x ≈ 0.06 pooled vs GeoCalib 0.13–0.15, and DA3/UniDepthV2 are already zoom-inconsistent.
- "Canonicalization is equivariant by construction": only if f̂ is equivariant, and every measured f̂ under-responds.
- Ray-map conditioning: UniDepthV2 has it and is the least consistent.
- Multi-crop zoom TTA for focal: with ρσ₂/σ₁ = 0.7×0.19/0.127 ≈ 1.05 > 1, the optimal crop weight is ≤0, so the variance reduction is 0.
- Resize-pyramid "equivariant focal" wrapper: an FoV-preserving resize is a near-identity for a normalized-focal head.
- Log-polar foveal network; SESN or scale-equivariant backbone from scratch: no pretrained base, no GPU, and the H17 precedent scored 0.40.
- From-scratch giant CNN: 2.6×10⁵ parameters per frame, no GPU, 30 GB cap.
- "Capacity fixes scale": the two-point fit predicts |Δ| ≈ 0.074 at 10× parameters.
- Bigger ViT, Swin or Mamba, and more tokens, as scale fixes: more tokens measured worse raw error.
- LSTM/ConvGRU loop over depth: no correlation volume to re-query.
- Looped/DEQ/ACT heads on frozen tokens for scale: DPI plus the 9 failed head classes.
- FiLM with estimated K: inherits β < 1; GeoCalib +32–45%.
- CLS→scale ridge refit: S9 was 0.8–2.4% worse than untouched.
- Pruning and BitFit/bias edits: no mechanism.
- Relabelled-crop / paired-crop fine-tuning: H27 and E013/E014 already falsified it.
- Token fusion's weighted-median variant and the "1728 scale + 3600 decoder" step: the kill criterion fired.
- Data-scaling exponent α = 0.066: confounded by the 384-update cap.
- U/K pathway split as a cross-mode verifier feature: delta_S contains the injected log k under K.
- Radial log-form axial term and the separate tilt parameter; CLS-regressed β/γ: 9+ LOFO failures.

### 2.11 Corrections to Round 1

1. **#1:** "No prior attempt" is wrong. E0 and an interrupted triangulation study exist (PREVIOUS_RESEARCH_REVIEW.md:70). The gain is now −10 to −20% on posed frames, and "fixes E020 (i)" should read "bypasses (i)".
2. **#2:** Its own pre-registered kill fired on the S12 per-image means. It survives only as a Booster Pareto note.
3. **#3:** The 0.734→0.674 edge-precision figure is R158 vs R50, not vs untouched. On Booster final R158 has no raw gain (+0.00068, CI spans 0), so the problem is boundary loss, not raw harm. The "0–5% raw on hurt families" claim is withdrawn.
4. **#4:** The expected r drops from 0.3–0.45 to 0.15–0.35 (upper bound ≈ 0.40). The expected gain drops from 3–8% to 1.5–3%. The raw correlation is coupling-biased toward −0.71.
5. **#5:** The kill criterion "ρ > 0.4" was inverted. The new criterion is residual RMS. The height-SD threshold tightens from 0.18 to 0.05 (log, per rig). This is also backlog item 3, not a new idea.
6. **#6:** The axial term should be 1/D, not log; tilt is redundant; the radial term is ≤1.5% on image mean.
7. **§1.1:** "Cross-model correlation ≈ 0.84" is a HAMMER-only median. The unlike pair ViT-L/FoundationGeo is 0.68–0.72 with an ensemble floor of 0.82σ. "75% of scale variance persists under known K" is strong evidence of irreducibility, not proof; a shared training shortcut would look the same.
8. **§1.4:** The "new metric information" conclusion stands. Whether that information must target **family offsets** or **within-family noise** is the open question that idea A decides.

### 2.12 Recommended experiment queue (for the execution agents; in order)

1. **Resolve the delta_S / CLS-ΔS definition** in research_reset/experiments/E020_camera_consistency/ (reading only). Also confirm that per-image f̂ (not only focal_ratio_log) is stored.
2. **Merged E020 analysis (CPU, minutes, no inference):**
   - Family variance decomposition (idea A).
   - Per-family β and the reverse-regression Bayes-vs-defect test.
   - LOFO slope/intercept fit.
   - Zoom-Δ verifier with a within-family permutation null and delta_blur controls.
   - One pre-registered kill rule (row 1 of §2.9).
3. **S12 per_image.csv analyses (CPU):** paired cluster bootstrap for token fusion (formal kill); depth × FoV stratum bins.
4. **Recover the E0 and interrupted-triangulation artefacts** before writing any ego-motion code.
5. **Per-family focal-noise injection curve** (≈20 min MPS). This sets the bar for every K route.
6. **P5 constant rad/px crop test** (191 forwards).
7. **WiSE-FT diagonal plus LMC barrier** (≈1.5 h MPS). Rank on dev; never touch Booster/SPECTRA final.
8. **Rank-1 zoom edit** (≈11 min extraction + closed-form fit), only if step 2 shows a family-consistent β.
9. **Ground-plane σ_h per rig** on AV2/DSEC/DrivingStereo/Boreas GT (CPU), then the prediction-plane residual.
10. **Selective prediction (B)** on cached ViT-L + FoundationGeo outputs, if both exist on identical frames.
11. **Looped input-warp** (2–3 h), only if consistency is a product requirement.
12. **CNN edge decoder**, only if boundary F1 becomes an explicit goal.

**Bottom line for the owner.**
- A camera-standardizing encoder, a separate K network, a huge CNN, LSTMs and looped heads do not add metric information. The repo's own numbers bound their best case at the known-K zoom level (|Δ| 0.063) and at roughly 0 to −6% raw.
- The only levers with large measured effects are **real external evidence**: true or EXIF K (gated), rig height and ego-motion.
- The cheapest next step is a CPU-minutes reanalysis of data that already exists.

---

## Round 3 (2026-12-23): camera-session system ("learn this camera from a few frames")

*Context: the owner asked whether, instead of one model that handles one image at a time, a system could look at the first few images from a specific camera, adapt to that camera, and become more accurate from then on. Would it have merit, could it solve the zoom/crop problem, and is it feasible? The four reviewed analyses in §3.2 keep their original headings, some at "##" level, but they all belong to Round 3.*

Owner idea: instead of one model and one image, a system sees the first few frames from a camera, does camera-specific work, and is more accurate afterwards. 8 agents: 4 analysts and 4 hostile reviewers. Analysis only; gains are DERIVED unless marked.

### 3.0 Summary
- **The key measured fact (it cuts both ways):** for the per-image oracle log-scale, the share of variance is 3–12% between camera families, 19–28% between scenes and **62–80% between views of the same scene**. The within-visit ICC (§0.3) on ARKit is 0.13–0.26 (MEASURED, `research_reset/PREVIOUS_RESEARCH_REVIEW.md:52`). Across models the correlation is 0.68–0.85.
  - So **a learned per-camera constant is nearly worthless:** ≤ about 2.5–5% after K. The labelled oracle per-domain correction is −13% (MEASURED, V5 report finding 3). Unlabelled per-camera TTA or LoRA is scale-blind (KILL).
  - But **pooling estimates across views works far better than pooling across models.** Views decorrelate the scale error where models do not. With up-to-scale SfM tying all frames to one unknown scale, the oracle pooled bound is −18% to −32% at N_eff 4–20. Realistic indoor gain is −10% to −25%.
- **Self-calibrating K per camera (KEEP, deployment wrapper):** known-K is −15 to −17% composite (MEASURED); up to −40% SPECTRA-like; can be worse on Middlebury/Booster. With 3–5% focal error the gain is −13 to −15% where calibration succeeds, and about −8 to −13% in expectation over sequences. Single stills: 0. Error propagation: rms ≈ √(0.134² + (0.8·ε_f)²), so 10% focal error keeps only about 48% of the gain.
- **Zoom/crop:** solved exactly **if the system owns the crop**. Run on the full frame and crop the output, or update K deterministically (f′ = r·f, c′ = r(c − x₀)). Known K cuts |Δ| by 30–45% (MEASURED analogue, E020). With unknown crops (user crops, digital zoom without EXIF), a stale K does nothing or harms.
- **Prior attempt:** E0 consensus labels and a metric-pose arm leaned negative and were unexplained. Explain them before building.
- **Feasibility:** high for moving cameras with parallax (COLMAP, MASt3R-SfM, VGGT; seconds of bundle adjustment on a Mac). It fails for static cameras, pure forward motion (often degenerate) and single photos. **Scope:** a system-level extension beyond single-image V5; needs owner approval (AGENTS §2).

### 3.1 Falsifier queue (cheapest first)
1. **E-ρ (minutes, cached):** from `research_reset/architecture_v1/s7/results/per_image.csv`, per-family ICC of the log-scale error and the oracle pooled AbsRel against group size. **Kill if ICC > 0.5 or the pooled gain at N = 4 is below 8% indoors.** Note: the original "|r| large → kill" falsifier was inverted; low ICC is the good case.
2. **Leave-out median focal** over 5–10 other frames per single-camera dataset, with a constant-focal-bias control. Kill pure averaging if it closes less than 20% of the U→K gap.
3. **Geometric K accuracy:** COLMAP/MASt3R shared-K on 10-frame clips. Kill if median |log f_est/f| > 0.03–0.06 or failures exceed 40%. Report forward-motion clips separately.
4. **Explain E0**, then Stage 2 end to end, with a constant-bias control and an unexposed sequence cohort.

### 3.2 Full reviewed analyses
#### Self-calibration of intrinsics from a few unlabeled frames
### Hostile review: per-camera self-calibration ("a system that learns your camera from a few frames")

**Overall verdict: WEAKEN.** The core recommendation survives: calibrate K once per camera, then run known-K inference with exact crop bookkeeping. The review changes three things:
1. **Zoom/crop is only partly fixed.** It is solved only when the pipeline knows the crop, and even then the fix is 30–45 %, not "halves".
2. **The "shared bias" argument used the wrong correlation.** The within-camera and within-visit correlation *was* measured, and it is low. That caps any per-camera metric correction, labelled or not.
3. **Expected gains must be discounted** by how often calibration succeeds and by how many cameras produce sequences at all.

#### 1. Fact check against the repo

**KEEP (verified):**
- Elasticity 0.74–0.87.
- Solver focal bias −19 % (DIODE-in) and −11 % (DIODE-out).
- Scale rms 0.176 (U) vs 0.134 (K).
- KITTI keeps −0.080 with the true K.

All MEASURED, `DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md` (findings 3–4, §E.2, §H1).

**E020 zoom table (`research_reset/E020_AUDIT_REPORT.md` lines 30–46):**
- ViT-L |Δ| 0.105 → 0.063 and mean Δ −0.054 → +0.018: correct.
- **Mislabelled:** "+54 % → +26 %" is the **AbsRel growth from the full view to the 1.5× zoomed view** (0.127→0.196 and 0.095→0.119). It is not a "zoomed-view scale error". The DA3 "+12 %" is the same quantity (0.129→0.143).
- **Corrected U→K |Δ| reductions:**

| Model | |Δ| U → K | Reduction |
|---|---|---|
| ViT-L | 0.105 → 0.063 | −40 % |
| FoundationGeo | 0.149 → 0.083 | −44 % |
| MetricAnything | 0.107 → 0.075 | −30 % |
| UniDepthV2 | 0.218 → 0.121 | −45 % |

- The range is **30–45 %**, not 40–45 %.

**MISSED evidence on within-sequence correlation.** It was measured: `research_reset/PREVIOUS_RESEARCH_REVIEW.md:52` [V, R1]. Variance of the per-image oracle log-scale y*:

| Component | Share of y* variance |
|---|---|
| Between camera families | 3–12 % |
| Between scenes | 19–28 % |
| Between views of the same scene | 62–80 % |
| ICC within ARKit visits | 0.13–0.26 |

**Also missed: a per-camera oracle offset was measured directly.** `INVESTIGATION_REPORT.md` finding 3: a prior-only correction with the domain known recovers only **13 %** of AbsRel (0.1266 → 0.1100, U, common, raw). This is the labelled ceiling of "learn a constant per-camera correction".

#### 2. Claim-by-claim verdicts

**(a) Deterministic K for crops.** Verdict **KEEP the math, WEAKEN the claim**. The formulas f' = r·f and c' = r(c − x₀) are exact.
- **Hostile point:** they need the crop parameters (x₀, y₀, r). In E020 the crop is synthetic and known. In deployment, user crops, screenshots and phone digital zoom do not change the sensor. The K calibrated from earlier frames is then **wrong** for the cropped image unless one of these supplies the crop:
  - the pipeline makes the crop itself;
  - EXIF DigitalZoomRatio or FocalLengthIn35mmFilm is present and trustworthy;
  - the crop can be registered to calibration frames (possible only for the same scene).
- Without crop knowledge, self-calibration does nothing for the zoom/crop problem.
- **Corrected claim:** with a known crop, it removes the systematic drift. Mean Δ goes to about 0 (MEASURED: +0.006 to +0.020), and |Δ| falls 30–45 %. The per-image context remainder (|Δ| 0.063–0.121) is untouched.

**(b) Observability of K from unlabeled frames.** Verdict **KEEP**. Focal is recoverable from general motion or pure rotation via the infinite homography. Pure translation and planar scenes are critical motions (Sturm 1997, from memory). The 1–5 % accuracy figure is NOT MEASURED in this repo.
- **Addition:** a static camera's frames have near-identical content, so per-frame focal estimates are highly correlated. Averaging them does **not** give σ/√N; the gain is about 0.

**(c) Error propagation.** Verdict **KEEP (DERIVED, arithmetic re-done)**. The quadrature model √(0.134² + (0.8ε)²) gives:

| ε_f | Scale rms | Share of the U→K gap kept |
|---|---|---|
| 2 % | 0.135 | ≈ 98 % |
| 5 % | 0.140 | 86 % |
| 10 % | 0.156 | 48 % |

- Caveats: it assumes the focal error is independent of the residual, and a gain in rms is not the same as a gain in AbsRel.
- With elasticity 0.87 instead of 0.8, 10 % focal error keeps about 41 %.

**(c′) Focal averaging only.** Verdict **WEAKEN (DERIVED, low confidence)**.
- Removing per-frame noise variance of 0.0016–0.0077 from 0.0310 gives rms 0.171–0.153, a 3–13 % gain in scale rms. The 2–8 % raw AbsRel estimate is plausible.
- **Hostile points:**
  - The within-dataset focal sd of 5–11 % is not purely noise. KITTI spans several calibration days and crops.
  - The per-frame focal error is partly compensated jointly with the solver shift.
  - On low-diversity clips the noise is correlated.
- Keep the free falsifier (§4.1).

**(d) Cannot fix metric bias.** Verdict **KEEP the conclusion, KILL the argument**.
- The draft's Var ≥ ρσ² used **cross-model** ρ = 0.84 (HAMMER only). That is irrelevant to averaging across **frames** of one camera.
- The relevant measured number is frame-to-frame ICC 0.13–0.26. This cuts both ways:
  - **Per-camera learned scale offsets are capped.** Even a labelled oracle per-visit constant removes only 13–26 % of y* variance, which is rms −7 % to −14% (DERIVED: 1 − √(1−ICC)). A per-domain constant gives AbsRel −13 % (MEASURED, U).
  - Under K, most of that per-camera component is the focal bias itself: DIODE-in −0.179 → −0.006 with true K. So **after self-calibration, the remaining per-camera constant is small** except KITTI-type scale-head bias (−0.080). Unlabeled per-camera TTT or offset learning: **KILL** (scale-ambiguous, and little to capture).
  - **Metric anchors pooled across frames work well.** Examples are camera height on a rigid mount, metric ego-motion, and one measured distance. The per-frame errors are mostly independent (low ICC), so the median over N frames shrinks noise by about √N. The target constant is truly constant only for a rigid mount; handheld height is not constant.
- **"Becomes suddenly accurate" is ruled out.** 62–80 % of y* variance is view-level, so no per-camera mechanism touches it.

#### 3. Corrected predicted gains

All DERIVED, protocol: common mask, raw AbsRel, MoGe-2 ViT-L, U → self-calibrated K.

| Scenario | Corrected gain | Confidence |
|---|---|---|
| Upper bound (perfect K, sequence data) | −15 to −17 % composite (MEASURED known-K gain); about −40 % SPECTRA-like; can be **positive** on Middlebury/Booster | high that this is the ceiling |
| Geometric self-cal at 3–5 % focal, where calibration succeeds | −13 to −15 % | moderate |
| Expected over sequence data | p_success × (−13 to −15 %); with p of about 0.6–0.9 (NOT MEASURED; forward-driving clips fail), about −8 to −13 % | low–moderate |
| Isolated single photos | 0 | high |
| Focal-median averaging only | −2 to −8 % | low |
| Zoom/crop, crop known | \|Δ\| −30 to −45 %; mean drift about 0 | high (MEASURED analogue) |
| Zoom/crop, crop unknown | about 0, or harmful if a stale K is applied | moderate |
| Extra gain from a per-camera learned scale offset after K | ≤ about 5 %, KITTI-like only, needs a metric anchor | low |

#### 4. Falsifiers, in order

1. **Free, from cached outputs.** Leave-out median focal over N = 5 or 10 other frames per single-camera dataset, then re-solve.
   - Kill pure averaging if it closes less than 20 % of the U→K gap.
   - Also run the constant-focal-bias control (the GeoCalib trap: −6.3 % vs −6.0 %).
2. **Geometric K accuracy.** Run COLMAP or MASt3R-SfM with shared K on 10-frame clips (KITTI, ETH3D, SPECTRA).
   - Measure median |log f_est/f_true| and the failure rate on forward-motion clips.
   - Kill if the median exceeds 0.06 or failures exceed 40 %.
3. **End to end on E020 with crop known vs crop unknown.** Confirm that |Δ| tracks 0.063 (ViT-L K) when the crop is known. Quantify the damage from a stale K when the crop is unknown.
4. **Middlebury/Booster.** Explain why the true K hurts there (principal point, rectification, or training prior) before shipping.
5. **Per-camera offset idea: already pre-falsified.** ICC 0.13–0.26 and the 13 % domain-prior ceiling. Do not spend compute on unlabeled per-camera scale learning.

#### 5. Answers to the owner's questions

- **Merit:** yes, as a deployment wrapper that calibrates K per camera/session and per zoom state. It is the best-evidenced per-camera lever (known-K −15 to −17 %, MEASURED).
- **Does it solve zoom/crop?** Only partly, and only when the system knows the crop. It removes systematic drift (30–45 % of |Δ|), not the context loss.
- **Feasible:** yes, for moving cameras with parallax or rotation, at about seconds of BA once per camera. It does not work for static cameras or single photos.
- **What it cannot do:** fix metric scale. Unlabeled frames carry none. The measured within-camera correlation of scale error is low (ICC 0.13–0.26), so there is little per-camera bias left to learn after K, and most of the error is per-view.
- **Natural extension:** pool a metric anchor (camera height or ego-motion) across frames. Its value depends on a rigid mount.

#### Sources

**Repo (MEASURED):**
- `/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/E020_AUDIT_REPORT.md`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/PREVIOUS_RESEARCH_REVIEW.md` (line 52)
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/FAILURE_MODE_ANALYSIS.md` (lines 16–19)
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/FOUNDATION_MODEL_COMPARISON.md` (line 63)

**From memory, not checked in this run:** Hartley 1997 and Sturm 1997 (critical motion sequences).

#### Shared single scale across a session: up-to-scale SfM makes all frames share one unknown scale; estimate it by pooling the network's per-frame metric scale over N frames. Derive Var = sigma^2
### Hostile review: session-shared scale (pooling one metric scale across N frames of one camera session)

Nothing was executed. I read files only. Every number is DERIVED unless it is marked MEASURED with a path.

#### Repo evidence check (what was and was not measured)
- **Within-session ρ has never been measured directly in this repo.** The only figures are a secondary citation from V6: "62–80% of y\* variance between views of the same scene" and "ICC within ARKit visits 0.13–0.26" (MEASURED, V6, cited only in `research_reset/PREVIOUS_RESEARCH_REVIEW.md:52`; the V6 source documents are not present locally). The model, the frame spacing and the bias handling behind that ICC cannot be checked.
- **Cached data for a direct ρ test exists and has not been analysed.** `research_reset/architecture_v1/s7/results/per_image.csv` holds a per-frame `signed_log` (= ℓ_i) with a `scene` ID:
  - `dev`: 160 frames, 20 ARKit visits + 20 AV2 logs, about 4 frames per group;
  - `s6_dev`: 128 frames;
  - `sun`: at most 3 frames per capture session.
  - SESSION7_REPORT.md reports no within-group correlation.
- **The reviewer understates the most direct adverse evidence.** V6 S5/E0 built consensus labels from cross-view geometry on 142 ARKit scenes. The point estimates were *worse* than per-image prediction: +3.9% all-view and +8.5% leave-one-out, against a required −12%/−8%. Coverage was 21%, and the metric-pose arm came out at +244% (`PREVIOUS_RESEARCH_REVIEW.md:70`, `ARCHITECTURE_CANDIDATES.md:78`). This is close to a realised, non-oracle version of the idea. The +244% metric-pose result suggests the E0 geometry pipeline itself was faulty, so E0 counts as unresolved, not as a refutation. Until it is explained, it outweighs the optimistic ICC.
- **The baselines come from mismatched cohorts.** E|ℓ| = 0.128 is the full-image window of the 111-image zoom cohort (`E020_AUDIT_REPORT.md:30`). AbsRel 0.1186 / 0.0417 come from the 200-image composite. Since the locked-scene fix it is 0.1216 / 0.0418 on 191 images (`RESEARCH_JOURNAL.md:37`). The error model AbsRel ≈ 0.0417 + 0.60·E|ℓ| is a rough bridge only.

#### Claim-by-claim verdicts

**1. Var(ē) = σ²(ρ + (1−ρ)/N), with N_eff ≈ T/(2τ): KEEP, with two corrections.**
- **(a) Global bias is not averaged away.** The ICC is defined on centred variance, so it leaves out the population mean bias μ, and μ survives pooling in full. The residual is MSE = μ² + σ²(ρ + (1−ρ)/N). Per-domain focal biases go as high as −0.188 log (MEASURED, `FAILURE_MODE_ANALYSIS.md:27`), so μ ≠ 0 is likely. It has not been measured on a session cohort.
- **(b) Per-frame alignment noise survives if you keep the network's shape.** If the output is d_i rescaled by exp(log λ̂ − a_i), the residual is ē + η̄ − **η_i**, and η_i does *not* average down. Only outputting λ̂·D_i (the SfM shape) removes η_i, and that inherits SfM's dense-depth quality. With η_i ≈ 0.02–0.04 this adds in quadrature. The original treated η as 1/√N, which is wrong for the network-shape output.

**2. ρ ≈ 0.13–0.38: WEAKEN.**
- The range is plausible indoors for an in-domain family (ARKit is in MoGe-2's training data).
- It is unmeasured outdoors (AV2), unmeasured for this model and regime, and the frame spacing behind the V6 ICC is unknown.
- Confidence: low to moderate.

**3. Gain table: WEAKEN, numbers corrected.**
- Assumptions: RMS ≈ E|ℓ|/0.8 = 0.16; μ = 0.05 (an assumption, not a measurement); η_i = 0.03 not averaged; E|·| ≈ 0.8·RMS.

| Scenario (oracle-quality geometry, unknown K) | residual E\|ℓ\| | AbsRel | Δ |
|---|---|---|---|
| ρ=0.20, N_eff=20, μ=0 | 0.064 | 0.080 | −32% |
| ρ=0.20, N_eff=20, μ=0.05 | 0.076 | 0.087 | **−27%** |
| ρ=0.20, **N_eff=4** ("first few images"), μ=0.05 | 0.090 | 0.096 | −19% |
| ρ=0.38, N_eff=10, μ=0.05 | 0.093 | 0.098 | −18% |

- Useful point for the owner: at ρ = 0.2, about two-thirds of the asymptotic factor gain is already reached at N_eff ≈ 4 *distinct* views. "A few images" works only if they are a few distinct viewpoints.
- Because AbsRel is convex in ℓ, the linear chord is probably conservative. That part survives (KEEP).
- **Realistic deployment estimate:** apply real-SfM losses and the unexplained E0 result. Indoor handheld: **−10% to −25%**. Outdoor driving: **0 to −10%**. Global scaling removes only 11–16% on DDAD, because far-range compression is a shape error. Confidence: low to moderate.
- The −22% to −39% headline is an oracle upper band, not a forecast.

**4. Stacking self-calibrated K for −41%: WEAKEN.**
- The −17% for true K is MEASURED (`FAILURE_MODE_ANALYSIS.md:27`; 0.1216 → 0.1012).
- The two gains are not independent. The per-image focal error is itself view-varying and correlates −0.37 to −0.78 with y\*. Pooling already averages part of what K fixes, so multiplying the gains (0.49 × 0.095) double-counts.
- Also, 75% of scale variance persists under known K (MEASURED, V6).
- Corrected combined oracle: about −30% to −38%, confidence low.
- SfM focal accuracy of "a few percent" is plausible for wide-FoV handheld video. It is poor for narrow FoV or forward motion and is unverified here. The GeoCalib result (gain equal to a constant-bias control) means any K arm needs the same constant-focal-bias control.

**5. Zoom consistency solved by construction within a session: KEEP, scoped.**
- This holds only for frames registered into the same reconstruction with per-frame intrinsics. Mid-session zoom needs variable-focal bundle adjustment.

**6. "Δ as independent noise, SD 0.13 → 0.064": KILL.**
- MEASURED: mean Δ = −0.054 against mean |Δ| = 0.105 (ViT-L, U, 1.5×), and mean Δ = −0.104 against mean |Δ| = 0.169 at 2× (`E020_AUDIT_REPORT.md:30,32`).
- Roughly half of the zoom effect is systematic. In a fixed-zoom session it is entirely shared and survives pooling.
- Only K (zoomed K scale error 0.119 against 0.194 under U, MEASURED) or metric evidence reduces it.
- Corrected answer: pooling gives **consistency**, but on its own it does **not** give zoom **accuracy**.

**7. "Per-camera offset not learnable; system learns K and distortion and averages the view-level error": KEEP.**
- This is consistent with the V6 S2/S4 offset-learning failures and with S7 (`cal` offsets, §0.4, did not transfer, −9.1% on SUN).

**8. Distinction from S7 DMC (pixels have ρ ≈ 1): KEEP.**
- This is the correct reason the axis differs. The realised SE was 20–60× nominal (MEASURED, `s7/SESSION7_REPORT.md:144-145`).

**9. Nesting with metric ego-motion (#1) and camera height (#5): KEEP as architecture; the −57% stays speculative.**
- The VIO scale error figure is not from this repo.

**10. Protocol: KEEP.**
- This is a new "session, unknown-K, no metric sensors" protocol, and it needs owner approval under the AGENTS.md single-image scope.

**11. Literature: KEEP as context, unverified.**
- I did not re-verify the links. The arXiv IDs 2608.17553 and 2604.01791 should be checked before anyone cites them.

#### Corrected falsifier (cheapest first)
1. **E-ρ, minutes, cached data only.**
   - From `s7/results/per_image.csv`, take the untouched-default arm of `dev`, `s6_dev` and `sun`.
   - Estimate μ, the one-way ICC per family (ARKit and AV2 separately), and the oracle pooled AbsRel with the *included-self* mean, which is what deployment would do.
   - Report it against group size, which is at most 4.
   - The frame spacing within groups is unknown and must be read from `PROTOCOL.md` or `frames.jsonl` first.
   - Diagnostic only: uses GT, so it is an oracle bound.
2. **Kill rule.** Stop if ICC > 0.5, or if the oracle-pooled gain at N = 4 is below 8% indoors. That threshold is the corrected N_eff = 4 prediction minus a margin.
3. **Explain E0 before Stage 2.** Find out why consensus labels and the metric-pose arm lost. If the cause is the geometry pipeline, retest. If it is genuine, stop.
4. **Stage 2.** Use COLMAP, or an up-to-scale feed-forward multi-view model, on dev sequences. Include both output variants (network shape, SfM shape) and a constant-global-bias control. Require at least 60% of the oracle-bound gain, then run on a pre-registered unexposed sequence cohort.

#### Straight opinion (revised)
The idea has merit: it is the only proposal so far that uses an error axis the archive says is mostly decorrelated. But the evidence is one secondary-source ICC plus one adverse, unexplained realised attempt (E0). Corrected oracle expectations are −18% to −32% at N_eff 4–20, with realistic indoor gains of −10% to −25%. The idea fixes zoom consistency, not zoom bias; zoom accuracy needs K or metric evidence. Run E-ρ on the S7 CSV first; it settles most of this at almost no cost.

#### Per-camera test-time adaptation without labels: camera-specific bias offset learned from unlabeled frames
### Per-camera "few-shot system": corrected review (Round 2: per-camera TTA without labels)

Labels: MEASURED (with path) or DERIVED. Read-only review: I ran no experiments. My only computation was counting rows in an existing CSV.

#### What I checked in the repo
- **Within-sequence correlation was never measured on video.** The only evidence is "ICC within ARKit visits 0.13–0.26" and "62–80% of y* variance between views of the same scene". Both are cited as [V, strategic review R1] in `research_reset/PREVIOUS_RESEARCH_REVIEW.md` §2.5. Neither the frame sampling nor the GT-noise contribution is documented. ρ is therefore not established for consecutive frames.
- **F-B1 is weaker than claimed** (MEASURED, row counts in `research_reset/architecture_v1/s7/results/per_image.csv`, arm L3600, seed 0):
  - dev: 20 ARKit visits × 4 frames, 20 AV2 logs × 4 frames.
  - s6_dev: 16+16 groups × 4 frames.
  - SUN: 116 single-frame groups and 34 groups of 3. These are capture-session proxies, not streams.
  - So LOO pooling can only be tested at N = 3 on dev (ARKit/AV2). The N = 30 claim needs an extrapolation through an estimated ρ, and SUN cannot test Mechanism B at all.
- **F-Z is already measured, so drop it as a "falsifier".** The E020 column "full image (window) → zoomed" is the full-view prediction scored on the crop's GT pixels. MEASURED (`research_reset/E020_AUDIT_REPORT.md`; `FAILURE_MODE_ANALYSIS.md` §3), ViT-L 1.5×:
  - U: 0.127/0.128 → 0.196/0.194
  - K: 0.095 → 0.119

#### Claim-by-claim verdicts

**1. Identifiability table.** KEEP (high confidence).
- K and relative inter-frame scale are identifiable from unlabeled frames with motion.
- Global λ is not identifiable without a metric anchor.
- V6 cross-view-consistency correlations with absolute scale (≤0.21 AV2, ≤0.42 ETH3D) are as cited in the brief. I did not re-locate them in this pass.

**2. Per-camera offset is near-worthless.** KEEP (high confidence).
- MEASURED (S7 report, dev, U, raw, common mask):
  - cal 0.1134 vs cal_family 0.1121: 1.1%.
  - SUN: L3600 0.1098 vs cal 0.1198: −9.1%.
- The DERIVED oracle-offset arithmetic holds: solving E|y| = 0.100 at μ = −0.029 gives σ ≈ 0.122.
- Caveat: S7 "signed/abs log" is the median log(pred/gt) ℓ, not the AbsRel-optimal y*. The two are close but not identical.

**3. Mechanism A (self-calibrated K).** WEAKEN (medium confidence).
- MEASURED: true K lowers composite AbsRel from 0.1216 to 0.1012 (−17%, ViT-L, 5 single-image domains).
- The gain is concentrated where the model's focal bias is large:
  - MEASURED mean log focal errors: DIODE-in −0.188, DIODE-out −0.113, versus NYU −0.035, ETH3D −0.033, KITTI −0.016.
  - DERIVED: a self-calibration error of ~0.03 is about the size of U's own bias on NYU, ETH3D and KITTI. On those, K̂ gains ≈0; on long-focal or unusual-FoV cameras it gains up to the −17%.
- Corrected prediction: 0–17% by camera, not a uniform 8–17%.
- The DroidCalib accuracy needed (|ε_f| ≲ 0.03) is unverified here. Forward-only driving is the poorly conditioned case.
- MEASURED: the model's own focal under-responds to zoom (37–89% of the true log change). So averaging the model's focal cannot replace BA.

**4. Mechanism B (SfM-linked scale pooling).** KEEP the idea, CORRECT the numbers (medium-low confidence on magnitude).
- The variance formula Var = σ²(ρ + (1−ρ)/N) is correct. DERIVED SD factors at N = 30:
  - ρ = 0.13: 0.40
  - ρ = 0.26: 0.53
  - ρ = 0.38: 0.63
- **Correction 1: effective N.** Consecutive video frames are near-duplicates, so set N_eff ≈ number of distinct viewpoints. DERIVED: at N_eff = 5 the SD factor is 0.60 (ρ = 0.2) to 0.71 (ρ = 0.38).
- **Correction 2: SUN-like case** (μ = −0.029, σ = 0.122, k = (0.1098−0.0425)/0.100 = 0.673). DERIVED by exact folded-normal:
  - SD factor 0.40 → E|y| 0.046, raw 0.073 (−33%)
  - SD factor 0.63 → E|y| 0.066, raw 0.087 (−21%)
  - SD factor 0.71 → about −17%
  - This is hypothetical, because SUN has no streams.
- **Correction 3: the dev default (L3600)** is bias-dominated: μ = −0.077, E|y| = 0.090, so σ ≈ 0.077, with k = 0.737. DERIVED: pooling gives E|y| 0.077–0.080, which is −6 to −7.5% raw. That is the upper half of the claimed 3–8%.
- **New, and the strongest combination: pool on top of the CLS arm.**
  - MEASURED (S7 dev): CLS raw 0.1072, signed −0.006, abs 0.047. The bias is already removed in-domain.
  - DERIVED: σ ≈ 0.059. Pooled, σ is 0.024–0.037, so E|y| is 0.020–0.030 and raw falls 12–19%.
  - CLS did not transfer to SUN as a bias fix (signed +0.012, raw 0.1115), but its bias there is also small. Treat it as "bias-fix × variance-pool".
- Translation error: the model AbsRel ≈ aligned + k·E|y| is cross-sectional, ±30% relative.
- **Missing error terms in the brief:**
  - The per-frame l_v is a median over sparse SfM points, not dense y*. Sparse-point bias, plus SfM relative-scale error and drift, adds variance that the formula ignores.
  - The GT noise inside the "62–80% view share" would make the true ρ higher, so gains would be smaller.
- Corrected expected value on streams: ≈5–20% overall.
  - Lower end: bias-dominated defaults, or correlated frames.
  - Upper end: bias-corrected heads, many distinct views, low true ρ.
  - 0% on single stills.

**5. Zoom/crop.**
- **Known digital crop: KEEP (high confidence).** Crop the full-frame prediction, or transfer its scale. Δ ≡ 0 by construction.
  - MEASURED: zoomed-view scale error U 0.196 → 0.127. DERIVED: −35% (K: −20%).
  - It is a pipeline fix, not research. It may be what the owner's "zoom gives different results" complaint actually is.
  - Optional: take shape from the high-res crop and scale from the full frame.
- **Unknown crop: WEAKEN.** Mechanism A removes only the systematic part (MEASURED ViT-L |Δ| 0.103–0.105 → 0.062–0.063, mean Δ ≈ 0), and only if the zoomed stream has enough motion for self-calibration.
  - The 0.06–0.12 context component shrinks with pooling only if it is independent across views. This is not measured.
  - "About halved" is plausible only for the systematic part.

**6. Kill list.**
- Photometric per-camera LoRA/TTA: KILL (high confidence). The loss is scale-invariant. Shape is near its floor (MEASURED aligned 0.042 composite; S7 aligned 0.062 dev, 0.0425 SUN), and only FT_hi moved it (0.0583).
- Unanchored per-camera offset: KILL. It is unidentifiable.
- Anchored offset alone: ≤3%.
- Camera height for driving rigs: KEEP as the bias-removal partner to pooling. I did not verify the cited papers.

**7. Falsifiers (corrected).**
- **F-B1:** run on dev only, LOO at N = 3, per family, for L3600 and CLS.
  - Estimate ρ by a one-way random-effects ICC with group-bootstrap CI, then extrapolate the SD factor to N.
  - Kill B if the lower CI bound of ρ > 0.6 (SD factor at N = 30 ≥ 0.79), or if the N = 3 LOO E|y| ratio > 0.9.
  - Caveat: these 4-frame groups are sampled frames, not consecutive video, so they bound the optimistic case.
- **F-B1v (new):** repeat on a real consecutive-frame sequence with GT, at stride 1 vs stride ≥ 30. This directly measures the N_eff penalty.
- **F-B2:** centred errors. KEEP.
- **F-A1:** KEEP. Kill A for a camera class if the median |log f̂/f| > 0.05. Report forward-motion sequences separately.
- **F-Z:** DROP. It is already measured, as noted above.

#### Straight verdict
The core inversion survives, with a smaller magnitude than the brief claims:
- Views decorrelate scale error (MEASURED ICC 0.13–0.26) where models do not (MEASURED cross-model ρ 0.68–0.85).
- Ensembling views therefore has room that ensembling models lacks.

Corrected expectations:
- Streams: ~5–20%, with most of it requiring a bias-corrected head first.
- Known crops: zoom/crop fixed exactly.
- Unknown crops: systematic zoom error removed only where self-calibration converges.
- Single stills: nothing.

Feasibility is high: off-the-shelf SfM/BA, no training. The decisive unknown is ρ on consecutive frames, which no repo data measures. Novelty is unverified.

Files:
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s7/SESSION7_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s7/results/per_image.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/E020_AUDIT_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/FAILURE_MODE_ANALYSIS.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/PREVIOUS_RESEARCH_REVIEW.md

#### Feasibility and protocol: compute on a Mac, latency, what tools exist
### Hostile review: the per-camera "system" analysis (read-only; nothing was executed)

**Overall verdict: KEEP the idea, but in a narrower form.** Two mathematical errors and one mislabelled ceiling inflate the gains. The cheapest falsifier as written would kill the right idea for the wrong reason. Part of the zoom experiment the analysis plans (F2) has already been measured.

#### 1. Checked facts (MEASURED)
- **Composite AbsRel:** 0.1216 in U and 0.1012 in K; the oracle scalar gives 0.0418. Zoom |scale error|:
  - U: 0.128 on the full-image window, 0.194 on the 1.5× zoomed view.
  - K: 0.095 on the window, 0.119 zoomed.
  - Zoom |Δ|: 0.103 in U, 0.062 in K.
  - Source: `research_reset/FAILURE_MODE_ANALYSIS.md` §1, §3; MoGe-2 ViT-L, 191 images, common protocol.
- **MPS latency is measured, so it should not be assumed.** MoGe-2 ViT-L takes 0.80 s per image (ViT-B 0.37 s) at 1800 tokens, MPS FP32, using 3.8 GB. Source: `research_reset/FOUNDATION_MODEL_COMPARISON.md` l.27. So 300 frames take about 4 min. The "0.3–1 s" assumption should be replaced by this number.
- **Variance split of y\*:** 62–80% lies between views of the same scene, so the shared (family + scene) share is 20–38%. ICC within ARKit visits is 0.13–0.26 (PREVIOUS_RESEARCH_REVIEW l.52).
  - `a01_headroom_power.py` computes ICC over *groups* from `per_view.csv`, which holds sparse V6 views. That file is not on this Mac (find returned nothing).
  - **Within-sequence, frame-level scale correlation at video spacing has never been measured.**
- **Earlier pooling realised much less than theory.** Dense metric consensus achieved 20–60× its nominal SE. E0 consensus labels came out +3.9% (all-view) and +8.5% (LOO), with 21% coverage (REASONED_IDEAS l.21; PREVIOUS_RESEARCH_REVIEW l.70).
- **The "+244% metric-pose arm" has no source.** Its only appearance is ARCHITECTURE_CANDIDATES l.78; a grep of the campaign markdown found nothing else. It needs the Lambda archive.
- **The ARKitScenes size figure is per subset, not per video.** 20.8 GB / 598 videos is a planned subset of about 12 frames per video (7,167 frames; DATASET_READINESS l.33). So "35 MB per video" means per 12-frame subset; full videos are larger.

#### 2. Verdict on each claim (gains DERIVED unless marked)

**Tier A, per-camera constant: KILL (high confidence).**
- The analysis used the visit ICC (0.13–0.26). A "camera" spans many scenes, so the relevant ICC is the between-family share, 0.03–0.12.
- With n = 20 oracle-labelled frames, the variance removed is ICC − (1 − ICC)/n:
  - ICC 0.03: 0.03 − 0.049 < 0, so nothing is removed.
  - ICC 0.12: 0.12 − 0.044 = 0.076, so the std falls to ×0.96.
- That is ≤ 4% in |y| and ≤ 2.5% in AbsRel. It also needs metric truth at calibration time.

**Tier B, known intrinsics: KEEP when K comes from metadata (EXIF or ARKit); WEAKEN when K must be estimated by SfM.**
- The ceiling is MEASURED: −17% composite (U → K).
- On phones, EXIF or ARKit already supplies K. That needs no "system" and is the known-K protocol already measured.
- COLMAP self-calibration of focal length on short handheld clips is fragile: forward motion and low rotation are near-critical motions. Its accuracy is unmeasured.
- Keep the kill rule: median focal error > 3%, or gain < 8.5%.
- REASONED_IDEAS §1.1 records that known K hurt Middlebury and Booster, so −17% is an average, not a floor.

**Tier C, sequence pooling: WEAKEN (confidence about 0.3 that it reaches ≥ 10%).**
- **The variance math was understated.** The shared fraction is 0.20–0.38, not 0.20–0.26. With N_eff = 5–10:
  - Remaining variance = 0.28–0.50.
  - Std scales by ×0.53–0.71.
  - E|y| becomes 0.068–0.091.
  - AbsRel ≈ 0.042 + 0.62·E|y| = 0.084–0.098, i.e. −19% to −31%.
- **The linear map holds at one checked point.** For K mode (E|y| = 0.095) it predicts 0.042 + 0.62 × 0.095 = 0.101, and the measured value is 0.1012.
- Five reasons the realised gain will be smaller:
  - (a) Pooling only shrinks variance. A nonzero mean bias per family stays untouched; for example the focal bias is −0.188 on DIODE-in.
  - (b) The composite 0.1216 comes from NYU, DIODE, ETH3D and KITTI, while the ICC comes from ARKit and TUM under V6 models. Labelling the result "−24 to −31% ARKit-like" mixes populations.
  - (c) Coverage: E0 registered only 21%. The gain only applies to frames SfM registers.
  - (d) Adjacent video frames are correlated, which raises the effective ICC.
  - (e) The direct prior (E0) has its point estimates on the failure side.
- **Realistic expectation:** −5% to −20% on registered frames, and less per sequence after coverage.

**B and C combined: WEAKEN, to −20% to −30%** (analysis said −25% to −35%).
- C applies to the K-mode residual: 0.095 × (0.53–0.71) gives AbsRel 0.075–0.084, i.e. −31% to −38% before discounts.
- But known K removes mostly per-view focal error, which is within-scene variance. That raises the ICC and weakens pooling. Discount accordingly.

**Tier D, metric ego-motion: WEAKEN the ceiling.**
- The "about −60%" figure assumes a perfect per-frame scale.
- REASONED_IDEAS §2.7 already corrected this. Current log-scale noise is about 0.077 and ego-motion σ_eff is 0.04–0.06, which gives −10% to −20% on posed frames (about −27% on TUM). There is also a speculative pixel-subset bias of 0.02–0.05.
- Explain the +244% result before spending anything here.

**Zoom: KEEP the deployment rule (very high confidence), and DROP the proposed F2 experiment, which is redundant.**
- **(iii) Run on the full frame, then crop the output.** Δ ≡ 0 by construction. The zoomed region then carries the full-frame window error (0.128 U / 0.095 K) instead of 0.194 / 0.119. That is a **MEASURED 34% (U) / 20% (K) cut in zoomed-view scale error.**
- **(ii) Propagate K_crop algebraically.** This is exactly the measured K regime: |Δ| 0.062.
- No new run is needed.
- The rule applies only when the app controls a digital zoom and the full sensor frame is available. Phone "optical zoom" is a different camera module with its own EXIF K, so it falls under tier B.
- It cannot fix images that arrive already cropped with unknown K.

#### 3. Critical error in the falsifier F0 (correct before use)
- The analysis's statistic is r_i = y_i − mean_{j≠i} y_j. That measures within-group deviation, which is exactly the part pooling *removes*.
- With a low ICC, |r| is large, so F0 would **kill C precisely when C works best**. The logic is inverted.
- Correct derivation: each frame votes log S_i = log S_true + y_i. The pooled estimate is Ŝ = S_true·e^{ȳ}, so the pooled error of frame i is ȳ_g.
- Honest leave-one-out version: **e_i = mean_{j≠i, same group} y_j.**
- **Kill C if mean|e_i| ≥ 0.75·mean|y_i|**, or if group ICC > 0.5.
- Run it on `V6S2-03_zeroshot_arkitscenes+tum/per_view.csv`, which is on Lambda only.
- Caveat: those groups are sparse visit views. They give an *optimistic* N_eff relative to video frames, so a pass on F0 does not settle the frame-level case. F1 must also estimate the within-clip frame-to-frame correlation of y\*, which has never been measured.

#### 4. Corrected F1 (keep the design; tighten it)
- 12 non-locked ARKitScenes videos × 15 frames, ≥ 1 s apart.
- Cost: about 180 × 2 modes × 0.8 s ≈ 5 min of MoGe-2 on MPS (MEASURED latency basis), plus COLMAP on CPU at minutes per clip. About 0.5 GB of download.
- ARKitScenes ships per-frame K. Use it as the oracle-K arm and compare COLMAP K against it.
- Arms:
  - U
  - K (ARKit)
  - K (COLMAP)
  - C-pooled using the corrected estimator e_i
  - C-real from ARKit VIO-tied frames
- Calibration frames are never scored. Resample at the sequence level. Report coverage as a primary metric.
- Kill rules:
  - **Kill C** if coverage < 50% or the gain on registered frames is < 5%.
  - **Kill B-SfM** if the median focal error is > 3%.
- Exclude V6-locked ARKit and TUM groups.

#### 5. Feasibility on the Mac
- **Measured or established:**
  - MoGe-2 on MPS: MEASURED (0.8 s per frame).
  - COLMAP on CPU: runs on macOS; established tool, not tested here.
- **Unverified:**
  - VGGT on MPS (about 1B parameters, ~4–5 GB weights).
  - MASt3R-SfM on MPS.
- **Not possible locally:** DROID-SLAM needs CUDA (Lambda only).
- **Deployed cost:** one-off calibration of seconds to minutes, then per-frame cost equal to single-image inference plus a scalar or incremental registration.

#### 6. Protocol
- Report results as a separate "U+seq" / "metric-pose" protocol. They must never appear in single-image tables.
- AGENTS §2 scope: this needs owner approval.
- I did not verify the literature items in the analysis (Zoom In Scale Out, IntriAdapt, RayTun3R). Keep them marked unverified.

#### Bottom line for the owner
- **Can a system "learn this camera" from a few frames?** No, if that means learning a per-camera constant: worth ≤ 2.5%.
- **Can it fix the zoom/crop problem?** Yes, exactly, if the app owns the zoom: run on the full frame, then crop the output. The cut in zoomed-view scale error is already measured.
- **What else is worth having?** Reading K from metadata (−17%, measured). Sequence pooling and metric ego-motion are plausible at −5% to −20% each, but prior evidence leans negative. Run the corrected F0 first.

Files:
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/FAILURE_MODE_ANALYSIS.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/FOUNDATION_MODEL_COMPARISON.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/PREVIOUS_RESEARCH_REVIEW.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/ARCHITECTURE_CANDIDATES.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/DATASET_READINESS.md
- /Users/Shared/Code/Projects/VisualOdometry/reasonedIdeas/REASONED_IDEAS.md
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v6_development_20261216/metric_evidence_review/src/a01_headroom_power.py

---

## Round 4 (2026-12-23): separating relative and metric depth; semi-related problems; metric anchors

*Context: with no limit on agents, the owner asked to explore other mathematics and to solve semi-related problems that could be pieced together. What do we actually need from the camera? He proposed the "Civic idea": if relative depth were perfect, separate models could recognise objects of known size (a 2015 Honda Civic has known dimensions) and use them as rulers to turn relative depth into metric depth. He asked whether separating relative and metric depth has merit.*

Owner ideas this round:
- Should the problem be split into "perfect relative depth" plus a separate metric step?
- Should objects in the frame (the "2015 Civic"; the owner's "Civic idea", see §0.5) act as rulers?
- What does the system actually need from the camera?
- Can solving semi-related subproblems piece the solution together?

Method: one digest agent read the archive, then 13 analyst/hostile-reviewer pairs covered the formal decomposition, object rulers, standardized objects, humans, VLM size knowledge, perfect relative depth, Mono3D, other physical cues, camera requirements, subproblem strategy, room layout and fusion. A critic then added 8 lenses over two rounds: forensics, crop-sweep deshrinkage, label audit, mixture head, flip-TTA, vignetting, geolocation, and the inconsistency notes. Everything was read-only and nothing was executed. Labels: **MEASURED** means from a repo path or a located paper; **DERIVED** means reviewer arithmetic; **SPEC** means assumed. The protocol is U, raw AbsRel, MoGe-2 ViT-L (A.vitl, §0.4), and the 40-image-per-dataset V5 cohort (`DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/`), unless stated otherwise.

### 4.0 Summary for the owner

1. **Separating relative and metric depth is right, and it is already how the model works.** MoGe-2 predicts an affine-invariant point map and multiplies it by one scalar, log s = MLP(CLS) (MEASURED, `research_reset/LITERATURE_REVIEW.md:10–13`). Indoors, relative depth is essentially solved:

   | Dataset | Median-aligned | Best-scalar oracle | Raw |
   |---|---|---|---|
   | NYU | 0.0402 | 0.0369 | 0.0685 |
   | DIODE-in | 0.0417 | 0.0380 | 0.1955 |
   | geo5 (5-domain V5 composite, §0.3) | 0.0454 | 0.0417 | 0.1186 |

   (MEASURED, `oraclescalar_unknown.md`, `aligned_unknown.md`.) A *perfect* relative model can remove at most about 0.042 of geo5 raw, so raw stays ≥ about 0.077 (DERIVED bound). The missing piece is **one number per image** (log-scale SD 0.065–0.221, bias −0.026 to −0.164), plus focal length.
2. **The literal Civic idea fails** as inference-time arithmetic on single images. The binding numbers are all MEASURED (V7 X0, PB pilot; both described in §0.4):
   - a usable object exists in 3.7% of views;
   - the car category prior alone has log-SD 0.15–0.17;
   - even with oracle size and oracle localisation, measurement leaves SD 0.06 with a +0.08 bias;
   - on AV2 the ruler's error correlates with the network's error at +0.43, about what a cue with no information gives (+0.45).

   Fusion is useful only if ρ < σ_net/σ_ruler, and 0.43 > 0.050/0.127 = 0.39. So the optimal ruler weight is **negative** (−0.018, DERIVED). This matches the measured result: fusing made things worse (0.050 → 0.056–0.078).
3. **It survives in three transformed forms:**
   - (a) **Pool rulers over many frames of one fixed camera** into a rig constant (camera height). This is FUMET (§0.5), arXiv 2312.04530, ECCV 2024, verified. It requires a per-category bias calibration, because the +0.08 bias does not average out.
   - (b) **Use rulers as training labels at corpus scale** (MAGE, arXiv 2612.17342: −24.2% AbsRel in the abstract; the baseline it compares against is unverified).
   - (c) **Use rulers as auditors of ground-truth labels.**
4. **The physics point that governs everything (DERIVED, high confidence):** every *lateral* ruler gives Z/f, never Z. That includes cars, people, doors, floor-to-camera height, ceilings and lane width. A depth set by a ruler read from the network's own point map is f̂·L/ℓ_px, so focal error passes through **1:1**. Under unknown intrinsics, rulers cannot fix focal error. **What the camera must supply is first f_px, then one physical length.**
5. **The most important new finding was not a cue: it was in the labels.**
   - The Middlebury "×0.46 tabletop bias" is not tabletop. The two near scenes are correct (skates −0.018, chess +0.107). All of the error sits in five scenes whose GT median is 8.6–13.3 m, which the model places at 2.5–4.9 m (MEASURED, `research_reset/architecture_v1/s10/results/external_per_frame.csv`, `data_coverage.csv`).
   - The official calib.txt reproduces artroom's Z_min = 6.55 m exactly, and the published baselines grow 5× with scene depth. So the labels are probably right, and the model **compresses far rooms**.
   - Separately, DIODE has two incompatible intrinsics. The cohort evaluates with fx = 1321.38; the devkit and the V2/V5 training path use 886.81. That is a 0.40 log difference, which makes every "DIODE-in is a focal problem" conclusion conditional.

### 4.1 The decomposition, formally

Write log D(p) = log s + log R(p) + η(p). Here R is the affine-invariant relative map (shape plus a shift t), s is the per-image metric scale, and η is the shape error.
- **Scale non-identifiability (KEEP, high confidence).** λ·X projects identically for every λ > 0, so geometry carries zero Fisher information about s. Focal, shift and principal point *are* identifiable from an affine point map, except in the fronto-parallel case (MEASURED degeneracy, `INVESTIGATION_REPORT.md:385`).
- **Three error carriers.** Under U, the measured log-scale error splits into a head term (s_m) and a focal term with elasticity 0.74–0.87 (synthetic fx perturbation, `elasticity.md`). The per-dataset regression slopes are 0.66–0.99 (`focal_est.md`). These are two different quantities; do not merge them.
- **Focal share, one definition (this resolves the Round-4 inconsistency).** Pooled over the cohort:
  - True K takes the pooled log-scale RMS (bias included) from 0.1757 to 0.1344, which is **42% of the MSE** (DERIVED, `focal_partition.md`).
  - Around the mean, the variance goes 0.0231 → 0.0177, which is **23% of the variance** (DERIVED, `INVESTIGATION_REPORT.md:350`). The covariance is negative (−0.0021), so true K removes less variance than the focal term's own variance.
  - The SD falls by 12.5% (0.152 → 0.133), consistent with Round 2's σ_U/σ_K = 0.127/0.110.
  - In raw AbsRel, true K takes geo5 from 0.1186 to 0.1000 (−16%, MEASURED). 53% of that drop in log space comes from DIODE (DERIVED).
- **Bits needed.** To reach a log-scale SD of 0.03 from σ₀ takes log₂(σ₀/0.03) bits: 1.12 (NYU), 2.88 (DIODE-in), 2.35 (DIODE-out), 2.20 (ETH3D), 1.38 (KITTI) (DERIVED). These must be bits **conditionally new relative to the CLS head**. That is why re-pooling frozen features keeps failing (Round 1 §1.1).
- **Mapping to AbsRel (heuristic).** Raw is **not** aligned + E|δ|. For KITTI, N(−0.092, 0.078) gives E|e| = 0.101, which is close to the *whole* raw 0.1025. Shape and scale combine sub-additively. The working heuristic is raw ≈ √(A² + (0.7–0.8·RMS)²). It reproduces KITTI U at 0.109 against a measured 0.1025, and NYU K at 0.054 against 0.0561 (DERIVED). With σ = 0.03 and zero bias, geo5 raw would be about 0.05–0.06 (SPEC). The floor is 0.0417.
- **The fusion law** used for every cue below. For a network error with SD σ_n and a cue error with SD σ_c, correlation ρ, the optimal cue weight is w* = (σ_n² − ρσ_nσ_c)/(σ_n² + σ_c² − 2ρσ_nσ_c). The cue is useless when ρ ≥ σ_n/σ_c. With bias, use RMS rather than SD.
  - Under U, every lateral cue shares ε_f with the network, so ρ > 0 **by construction**.
  - DIODE-in's SD of 0.221 comes from a heavy tail: robust SD is 0.104, excess kurtosis 3.4, and one image (#15) carries about a third of the variance (MEASURED, `oracle_dist.md`, D007 CSV). Every Gaussian DIODE-in gain in this round therefore carries **±50%**.

### 4.2 Direct answer: is the Civic idea good? (the math)

Per-view information is J = 1/σ². With a category prior (σ ≈ 0.165), one car gives J ≈ 37. The KITTI head alone has σ_n = 0.078, so J ≈ 164. Reaching σ = 0.03 needs total J ≈ 1,111.

| Version | Per-view σ | Availability | ρ with net | Outcome (DERIVED unless noted) |
|---|---|---|---|---|
| Category prior, 1 car | ≈0.165 + 0.06 meas, +0.08 bias | 3.7% (PB, MEASURED) | 0.43 on AV2 (MEASURED) | w* = −0.018. **KILL** |
| Category prior, 3 cars, within-view r ≈ 0.28 | ≈0.10 per view | lower | same | still above σ_n on KITTI/NYU. **KILL** |
| Fine-grained "2015 Civic", oracle size, ≥1,000 px, N = 4 | √(0.059²(1+3·0.28)/4) = 0.040; floor 0.059·√0.28 = 0.031 | lower still | unmeasured | a narrow paper win vs the committee's 0.050, **only** if the +0.078 bias is calibrated and transfers. **WEAK, unmeasured** |
| Any of the above under U | +ε_f at elasticity 1.0 | — | structural ρ > 0 | cannot remove focal bias. **KILL under U** |
| DIODE-in, σ_r = 0.13, independent | per object view: variance −74% (SD 0.221 → 0.112) | 3.7% | assumed 0 | about −2.7% of dataset variance, Δraw ≈ −0.003. Noise-level |
| Pooled per rig (FUMET form) | σ/√N_eff + |residual bias| | fixed-rig video only | bias does not pool | rig height to about 0.02 + |bias|. **KEEP, conditional** |
| Training labels (MAGE form) | averaged over about 10⁵ frames | corpus | n/a | the only published large positive. **KEEP, GPU campaign** |

Why fine-grained identity does not rescue it: the oracle-size measurement floor (SD 0.059 with a +0.078 bias, MEASURED) is already as large as KITTI's whole σ_n of 0.078. Once the size prior is narrow, **extent measurement** (≈ 2 px boundary erosion over a 25–40 px car) becomes the dominant term. The only Civic variant that escapes the Z/f ceiling is **CAD-model PnP using perspective foreshortening**, which constrains f. Its leverage is about (object depth extent)/Z ≈ 0.2 for a car at 20 m (SPEC, unmeasured, stronger for near indoor objects).

**Humans are the best category** (stature σ_pop ≈ 0.061 log, about 2.5× tighter than cars; DERIVED from anthropometry, not re-verified). Their realistic per-person total is 0.085–0.14, because measurement dominates.
- Under K, one person could take DIODE-in log-RMS from 0.212 to 0.067–0.098. That is an upper bound requiring an unbiased ruler that is actually present.
- Under U it only reaches about 0.22, because the 0.210 focal RMS remains.
- Benchmarks contain essentially no people.
- **Metric from Human (MfH, NeurIPS 2024, verified)** already publishes the idea, and it gets around availability by *inpainting* people. That is really distilling a generator's scale prior, which is a different hypothesis.

### 4.3 What we need from the camera

| Quantity | Why | Sources, best first | Crop behaviour |
|---|---|---|---|
| **f_px** (an angle per pixel) | Every lateral ruler and the head's focal term need it. It is 42% of pooled MSE (MEASURED/DERIVED §4.1) | known K / EXIF (f, f35, W) > a capture pipeline that owns the crop (f′ = r·f, c′ = r(c−x₀)) > multi-frame self-calibration (Round 3) > the solver (shrinks, slope 0.833) | A pure crop leaves f_px unchanged and a resample by r scales it. EXIF breaks under an unknown crop by exactly log c |
| **Principal point** | needed by the solver; matters little | K | crops shift it |
| **One physical length L** | the only thing that fixes s itself | rig camera height (pooled per rig) > metric ego-motion baseline (Round 1 #1) > sparse LiDAR/ToF (separate protocol, ceiling = oracle scalar, −64%) > EXIF focus distance or aperture (≤ about 3 m, parked) > semantic rulers (Z/f only) | lengths are crop-invariant, but their **availability** drops with crop (the floor leaves the bottom of the frame) |

The ordering is **EXIF/known K, then owned crop, then focal estimate, then rulers.** Physical-camera cues (vignetting, defocus, chromatic aberration) are worthless on DIODE, because DIODE's "camera" is a virtual crop of a FARO panorama (MEASURED, arXiv 1908.00463).

### 4.4 Decomposition map (semi-related subproblems and how they assemble)

```
S0  Label/protocol audit ─────────────────────────────── gates everything below
     (DIODE K provenance; Middlebury ruler-on-GT; KITTI z-vs-range radial slope)
          │
S1  Relative shape R (affine)      — solved indoors (aligned within ~10% of oracle scalar);
          │                          outdoor still real (SPECTRA 0.145, Boreas 0.137, DIODE-out 0.073)
S2  Focal f_px  ◄── EXIF/K │ owned crop │ SfM self-calib (Round 3) │ solver (shrinkage 0.833)
          │
S3  Gravity / horizon / planes (enabler, zero scale info alone)
          │
S4  Metric length L  ◄── rig height h (pooled, per rig)  │ ego-motion  │ LiDAR point
          │              plane sites: floor h, ceiling H, lane width, doors (need S2 + S3)
          │              objects / humans → only via pooling (FUMET) or as training labels (MAGE)
S5  s_cue = L / (ℓ measured in R) × f-correction
          │
S6  Fusion with CLS head: w* from (σ_n, σ_c, ρ, bias); robust (Student-t/IRLS) because tails are heavy;
          │              reject cue if ρ ≥ σ_n/σ_c
S7  Metric depth D = s·(R + t);   selective prediction / conformal interval as deployment flag
```

How the pieces assemble:
- S2 must precede S4. A perfect S4 under U still carries ε_f.
- S4 sources that are pooled over a session (Round 3) shrink only the *variance*. Shared bias survives.
- S0 matters because a ruler moves predictions toward physical truth, not toward the labels. With mis-scaled labels, a correct ruler would *look* harmful.

### 4.5 Metric-cue table (every cue considered in Round 4)

The σ column is per view in log scale. In the Verdict column, "F1 only" names a falsifier stage (the GT-only check in §4.10 item 6), not boundary F1 (§0.3). Availability columns: **Web** = single web stills, **Hand** = handheld indoor, **Rig** = fixed driving rig, **Cached** = the cached benchmarks.

| Cue | Gives | σ (log) | Web | Hand | Rig | Cached | ρ with net | Verdict |
|---|---|---|---|---|---|---|---|---|
| CLS head (baseline) | s | 0.065–0.221 SD; robust DIODE-in 0.104 (MEASURED) | all | all | all | all | — | baseline |
| Known/EXIF K | f | removes 23% variance / 42% MSE pooled | EXIF-dependent | phone EXIF | yes | yes (K protocol) | n/a | KEEP (gated; Booster/near-Middlebury harm) |
| Car, category prior | Z/f | 0.15–0.17 + 0.06 meas, +0.08 bias (MEASURED) | low | ≈0 | moderate | 3.7% | 0.43 (≈ the no-information value) | **KILL** |
| Car, fine-grained | Z/f | 0.040 at N = 4 (oracle, DERIVED) | low | 0 | moderate | not cached | unknown | WEAK; needs an AV2 cuboid rerun |
| Car CAD-PnP | f and Z | leverage ≈0.2 at 20 m (SPEC) | low | 0 | moderate | — | low (independent physics) | SPEC, unmeasured |
| Humans | Z/f | 0.085–0.14 per person (DERIVED) | high | moderate | low | ≈0 | structural under U | K/deployment only; MfH exists |
| VLM size answer | Z/f | ≳0.29–1.0 (DERIVED from benchmarks) | high | high | high | high | ≥0.4 likely | **KILL** at inference |
| Rig camera height (pooled) | Z/f via plane | 0.03–0.05 (SPEC) | 0 | 0 | ≈all | AV2/Boreas cached | low if K known | **KEEP**, top driving cue |
| Generic cross-rig height prior | Z/f | 0.10–0.15 (SPEC) | 0 | 0 | yes | yes | ~0.3 | KEEP, weak |
| Handheld height prior | Z/f | ≈0.10 (SPEC) | low | floor-visible frames | — | DIODE/NYU (exposed) | shares ε_f | F1 only |
| Ceiling height | Z/f | 0.10–0.15 (SPEC) | low | unmeasured (estimates 0.1–0.6 disagree) | 0 | DIODE scans | possibly biased the same direction as the head | F1 only |
| Doors | Z/f | 0.021 prior; total unmeasured | moderate | unmeasured | low | unmeasured | unknown | F1 only |
| Lane width | Z/f | 0.052 mixed, 0.02 freeway, σ_q 0.011 at 20 m | low | 0 | high | KITTI (exposed), AV2 | shares the plane fit with height | KEEP as a refinement of height |
| Plates, outlets, risers, tiles, stop signs, courts, bricks, cards | Z/f | 0.06–0.47 incl. mixtures | ≈0 | ≈0 | ≈0 | ≈0 | — | **KILL** |
| Single-shot defocus | Z (needs f, N, f_px) | phone 1–3 m 0.068; DSLR 0.022; phone outdoor 0.25 (DERIVED) | RAW only | ≤3 m | 0 | 0 (Middlebury 2021 is iPod optics: ≈0.55) | ≈0 | park, 15–20% |
| EXIF focus distance | Z at g | 0.044·g (DERIVED) | unknown availability | yes | no | 0 | ≈0 | park |
| Vignetting → f | f | 0.07–0.16 (SPEC) | lens-shading-corrected | — | — | 0 | 0 | **KILL** (two identifiability failures) |
| Forensic device ID + resampling | f_px | needs a classifier with ≥99.9% accuracy (DERIVED) | stripped | phone RAW | — | 0 | 0 | **REJECT** |
| Geolocation + map registration | Z, f | 1 m recall 8–16% even with GPS (MEASURED, literature) | low | 0 | moderate | 0 | shared pose error | **KILL/park** ("RGB+map" protocol) |
| Scene-type classifier | s prior | capped at −13% on a 0.1266 baseline (MEASURED, `estimators_domain_known.md`) | all | all | all | all | high | **KILL** |
| Haze, shadows, vanishing points, flash, diffraction, motion blur | — | Fisher info about s = 0, or β varies ≥10× | — | — | — | — | — | **KILL** |
| Metric ego-motion | Z | unmeasured | 0 | video | video | ARKit/AV2 | low | KEEP (Round 1 #1; metric-pose protocol) |
| Sparse LiDAR/ToF | Z | ceiling −64% (oracle scalar) | 0 | some phones | yes | yes | 0 | separate "RGB+sparse" protocol |
| Rulers as training labels | s (training) | averages to about σ/√10⁵ | corpus | — | — | — | n/a | **KEEP** (GPU, MAGE/FUMET) |

### 4.6 What survives, developed

**A. Fix the labels and the protocol before designing any cue (new, highest priority, zero compute).**
- **DIODE intrinsics.**
  - The cohort uses K = [1321.38, 1321.74, 511.5, 383.5] (`manifests/cohort_v1.json`).
  - The devkit gives [886.81, 927.06, 512, 384]. 886.81 is exactly 512/tan 30°, and 927.06 gives exactly a 45° vertical FoV, so these are design values, not a fitted calibration.
  - The training path uses 886.81 (`depthModelMax/v2/camera.py:45`, `v2/data/dataset.py:70`, reached through `v5/data.py`).
  - ln(1321.38/886.81) = 0.399. Against 886.81, the solver's DIODE-in focal error of −0.189 becomes +0.210.
  - So the "DIODE-in U bias is ≈100% focal (−0.164 → −0.006 with true K, slope −0.99)" conclusion is **conditional** on which K is right. An equiangular crop grid would make neither exact (centre focal about 978 px, DERIVED).
  - The mismatch cannot explain the *pretrained* MoGe-2 heads. It does affect V5-adapted arms, which should be re-scored.
- **Middlebury.** The loader is exonerated: artroom1 has f = 1733.74, B = 536.62 mm, vmax = 142, giving Z_min = 6.55 m against a cached label_min of 6.557 m. Two cheap confirmations remain:
  - a ruler-on-GT check on artroom, bandsaw, ladder and pendulum (a door is about 2.0–2.1 m);
  - a check that the far scenes are genuinely 9–13 m.

  If both hold, Middlebury becomes the cleanest test of **far-room range compression**.
- **KITTI.** The cohort K is native, uncropped raw calibration (MEASURED). The planar-z versus Euclidean-range residual would average about 0.103 over the image (DERIVED), the same size as the KITTI bias. The radial-slope test is still worth a CPU pass, but the expected slope is about 0.

**B. Cross-scene range compression in the scale head (new hypothesis, replaces "tabletop prior").**
- Across the 7 Middlebury scenes, an OLS of log-scale error on log GT median gives slope −0.49 (DERIVED, n = 7). Predicted scene depth then grows roughly as GT^0.52.
- Training coverage: ARKit fit medians are 0.45–2.09 m (MEASURED, `data_coverage.csv`).
- Depth Pro shows the same pattern on the far scenes (−0.77 to −1.30, MEASURED, `s9/results/external_per_image.csv`). That fits a shared training-range prior.
- Known K lifts every scene by about +0.1–0.2 log. Mean raw goes 0.491 → 0.506 (+3%, DERIVED from MEASURED per-scene values): the far scenes improve and chess and skates get worse. This is a uniform focal-driven lift. The principal-point explanation is refuted.
- **Test (cached cohort, CPU):** within each domain, regress the per-image log error on log GT median using Theil–Sen with scene-level resampling. Pre-register an out-of-sample shrinkage-correction gain, because regressing y on a noisy prediction gives a negative slope even with no effect (mathematical coupling).
- Within-scene, DIODE scene_00019 shows the *opposite* pattern, over-dispersion: slope −0.46 driven by images #15 and #36, and −0.20 robustly. This implies α ≈ 0.8, not 0.5. Report the within-scene and across-scene slopes separately.

**C. Ground plane + camera height, restated against the fair baseline (merges Round 1 #5, Round 2 #3, BACKLOG item 3).**
- Most of KITTI's error is bias. Under K the RMS is 0.0959 with mean −0.0799, so the per-image SD is 0.053 (DERIVED).
- A per-rig constant fitted on dev gives about −27% raw by itself (AbsRel ≈ 0.065). This is the fair baseline, because a rig-height prior uses the same per-rig access.
- **Height adds about −14% on top** (σ_h = 0.04 gives fused 0.032 and AbsRel ≈ 0.056, DERIVED).
- A cross-rig generic prior (σ 0.10–0.15) gives −10 to −15% against raw.
- Under U, expect a cue σ of about 0.07–0.08, because ĥ retains log a.
- Round 3's "−5 to −12% raw, about 60% confidence" stands as the mixed-driving estimate.
- Use AV2/Boreas (cached, not exposed but already used for fit/dev in S10/S11). KITTI stays diagnostic only.
- The F2 gate must beat **the bias-corrected baseline** by ≥10%, under both K and U.

**D. Indoor K variant with two architectural priors (#5b, merged into #5).**
- Camera height h and ceiling height H are separate priors. (H−h)/h is scale-free and can reject atria and stairwells. The combined prior SD at 0.10/0.10 is 0.071 (SPEC).
- Expected: −1 to −6% geo5 under K, about 30% confidence. It only works if the DIODE-out/ETH3D floors fit too. NYU ≈ 0; Middlebury ≈ 0 (no floor).
- Risk: DIODE's large institutional rooms could bias H in the *same* direction as the head.
- Effective n is the number of DIODE scans (3 per split in research_reset), not 40.

**E. Rulers pooled per rig (FUMET form).**
- With about 100 car sightings, the variance term shrinks to about 0.016.
- The +0.08 to +0.13 extent bias stays. It needs a per-category calibration that is shown to transfer across rigs.
- 20 sightings at 3.7% availability needs about 540 frames per camera. FUMET reports needing ≥2,500 frames at a fixed height (MEASURED, paper).
- Round 3's ICC 0.13–0.26 and V6 E0's realised result (worse by +3.9% / +8.5%) argue against pooling *family bias*. Pool only the rig height.

**F. Flip-TTA as a nuisance-floor diagnostic (new).**
- A horizontal flip is an exact geometric symmetry with cx updated, so G = σ²(1−ρ)/[2(σ²+μ²)] measures head noise without content drift.
- Expected ρ ≥ 0.95, giving G ≈ 1–2% (DERIVED).
- Its value is √E[a²], the nuisance-free floor any cue must beat.
- Use the *arithmetic* mean of ŝ for AbsRel. AbsRel is concave in log s when underpredicting, so a geometric mean can lose.
- About 10% chance of adopting it as an improvement.

**G. The perfect-relative lever, where it still exists.** Outdoor aligned error is real: SPECTRA 0.145, Boreas 0.137, DIODE-out 0.073 (MEASURED, S11/S12). WildMoGe (arXiv 2606.02379, verified) documents far-field *within-image* scale collapse in MoGe-2, DA3 and Metric3D v2. A within-image (s, γ) anchor fit is worth testing **outdoors only**.

### 4.7 Merged ranked table (Rounds 1–4; gains DERIVED/SPEC unless marked)

| # | Idea | Expected gain | Confidence | Cheapest falsifier |
|---|---|---|---|---|
| 1 | **Label/protocol audit** (DIODE K provenance, Middlebury ruler-on-GT, KITTI radial) | Re-scores V5 arms; may retire "unexplained" biases | high that it is informative | Read `camera.intrinsics_for` + the cohort manifest; calib.txt + one known object per far scene |
| 2 | External K (EXIF/owned crop), gated per family (R2 #2) | −16% geo5 if exact (MEASURED ceiling); −5 to −10% realistic | medium | Focal-noise injection curve; crossover thresholds |
| 3 | Per-camera self-calibrated K + session pooling (R3) | −8 to −13% on sequences; 0 on stills | medium | E-ρ (ICC > 0.5 or N = 4 gain < 8% → kill) |
| 4 | Rig height (pooled) + plane fit, driving (R1 #5 / R2 #3 / #4.6C) | −14% beyond a per-rig constant (−27%); −10 to −15% cross-rig | ≈55% | AV2/Boreas SD(log h*) > 0.05, availability < 50%, or < 10% over the bias-corrected baseline |
| 5 | Ego-motion sequence scale (R1 #1) | −10 to −20% on posed frames | ≈0.4 | σ_eff ≥ 0.077 or coverage < 50% |
| 6 | Range-compression diagnostic + calibrated slope (#4.6B) | unknown; large on far-room data if real | ≈35% | Robust within-domain slope CI includes 0 |
| 7 | Merged E020 analysis (R2 #1, corrected test) | zoom |Δ| −15 to −35% | high informative | See §4.9 correction 3 |
| 8 | Rulers/planes as training labels (MAGE/FUMET form) | literature −24.2% (baseline unverified) | ≈40% at GPU scale | needs GPU authorization |
| 9 | Indoor K floor + ceiling (#5b) | −1 to −6% geo5-K | ≈30% | Availability < 30%; robust σ_h, σ_H > 0.15; gain disappears when grouped by scan |
| 10 | Lane width (refines #4) | adds to #4 only if ρ(lane, height) is low | ≈40% pass F1 | Lane–height error correlation > 0.5 |
| 11 | Selective prediction (R2 #7) | −10 to −15% mean |e| at 80% coverage | ≈55% | Flat LOFO risk-coverage curve |
| 12 | WiSE-FT (R2 #6) | F1 recovery, raw ±3% | ≈0.5 | No interior Pareto point |
| 13 | Flip-TTA floor (#4.6F) | 0–2% raw; diagnostic value | 90% informative | ρ ≥ 0.9 on all datasets → stop |
| 14 | Fine-grained car rulers, oracle-free | per-view 0.040 vs 0.050 on paper | ≈10% | AV2 per-object rerun: r ≥ 0.4 or 4-car views miss robust SD ≤ 0.040 and RMS ≤ 0.08 |
| 15 | Humans under K / MfH reproduction | DIODE-in log-RMS −54…−68% upper bound under K; ≈0 on benchmarks | ≈15% | Gate 0: < 15 usable people in cached frames |
| 16 | Outdoor within-image (s, γ) anchor fit | ≤ outdoor aligned headroom | ≈25% | F1 restricted to outdoor |
| 17 | Single-shot defocus (RAW, ≤3 m) | −14 to −61% where blur exists (SPEC) | 15–20% | Synthetic ceiling with texture-biased blur estimator: σ > 0.15 → kill |
| 18 | Zoom-Δ verifier (R2 #12) | 1.5–3% | 20–30% | Within-family |r| < 0.2 |
| 19 | Global focal recalibration (slope 1.08) | ≈ per-family offset, −3 to −6% | low | LOFO on 4 clusters cannot validate it; diagnostic only |

### 4.8 Kills (one line each)

- **Per-image car or category rulers at inference:** optimal weight −0.018 (ρ 0.43 > 0.39); 3.7% availability; measured fusion got worse.
- **"2015 Civic" fine-grained ID at inference:** the oracle-size floor (0.059 SD, +0.078 bias) ≥ KITTI's σ_n of 0.078.
- **Any lateral ruler as a fix under U:** depth = f̂·L/ℓ_px, so focal error passes through 1:1.
- **"Point-map extents cancel focal error":** false. The 0.74–0.87 elasticity belongs to the network's scale, not to a ruler read from it. The Mono3D sentence is withdrawn.
- **"Tabletop/close-range needs a semantic or mug prior":** the near Middlebury scenes are already right (−0.02, +0.11).
- **"Middlebury labels are ×3.5 inflated" as the default:** calib reproduces Z_min exactly, and baselines scale with depth.
- **"Middlebury rulers fail on toys and miniatures":** the biased scenes are full-size rooms.
- **Principal-point shear as the cause of known-K harm on Middlebury:** refuted by uniform +0.1–0.2 lifts on centred scenes.
- **VLM size answers at inference:** σ ≳ 0.29 and ρ > σ_n/σ_V; the 3σ switching threshold (1.57) never fires.
- **Session-pooled object rulers removing family bias:** ruler bias does not pool; ICC 0.13–0.26; E0 came out worse.
- **Scene-type classifier:** capped at −13% (on a 0.1266 baseline, not geo5's 0.1186).
- **Regime/mixture scale head on DIODE-in:** ≤2–9% RMS in-sample, < 2% geo5; 3 scenes make scene-grouped AUC impossible.
- **Per-image crop-sweep focal deshrinkage:** the slope is confounded by content drift; SE ≈ effect; error is amplified away from the pivot.
- **Forensic camera ID for f_px:** needs ≥99.9% classification; benchmarks are re-encoded.
- **Vignetting focal:** free pupil terms plus CRA ≠ field angle; DIODE has no lens.
- **Geolocation + map registration:** published 1 m recall of 8–16% even with GPS fails its own 30% gate.
- **Licence plates, outlets, risers, tiles, stop signs, courts, bricks, paper/cards on benchmarks:** availability ≈ 0 or hidden mixtures of 0.10–0.47.
- **Room-width prior:** σ ≈ 0.3 exceeds every σ_n.
- **Haze, shadows, vanishing points, flash falloff, diffraction, motion blur:** zero scale information, or unusable.
- **Sparse-to-dense propagation from object anchors:** even an oracle 4×4 field gains only 0.0471 → 0.0390.
- **Boundary refinement as a raw lever:** bound ≤7%, observed ≈0 (Middlebury F1 .295 → .407 with no raw gain).
- **"Making relative depth perfect" indoors:** headroom 0.0454 → 0.0417.
- **Defocus test on cached Middlebury:** wrong camera (iPod touch 6G; σ ≈ 0.55).
- **Bieler et al. (gravity/height) as single-image support:** it needs video.

### 4.9 Corrections to earlier rounds and to Round-4 drafts

1. **Round 1 §1.1 item 3 and §2.10 ("known K hurts Middlebury and Booster").**
   - Middlebury: +3% mean raw (MEASURED per scene). Only the two near scenes get worse; the far scenes improve.
   - Booster: the +12.9% is from the S12 R158 model, not MoGe-2.
2. **Round 1 §1.1 "75% of scale variance persists under K"** is consistent with the 23% removed variance. "42%" in drafts means MSE including bias. One definition now (§4.1).
3. **Round 2 §2.9 row 1 and §2.7 (Bayes-vs-defect test, "reverse slope 1.0 vs 1/β ≈ 1.2").**
   - The reverse slope equals r²/β for any data, so it cannot discriminate.
   - Correct test: r² vs β, with LOFO. Measured r² = 0.899 > β = 0.833, which leans toward **over-shrinkage**, on 4 truth clusters only (MEASURED, `D002_decomposition/focal_shrinkage.json`).
   - The MSE-optimal recalibration slope is 1.079, not 1.20.
   - Per-family biases fit the shrinkage line poorly (residual SD ≈ 0.03).
4. **Round 2 "shrinkage explains the zoom problem":** downgraded to unverified. Shrinkage predicts that zooming *lowers* depth, while E020 shows the relative map moving ΔZ +0.05…+0.14. Known K explains only 30–45% of |Δ|, so 55–70% of zoom response is not focal. Crop tests must use centre crops only, because the solver assumes a centred principal point.
5. **Round 1 #5 / Round 2 #3 gains** are restated against a per-rig constant-bias baseline (§4.6C). KITTI's −35% and −40% draft figures are withdrawn.
6. **Round 3 "DIODE-in bias is focal" and REASONED_IDEAS §2 focal numbers on DIODE** are conditional on the K provenance audit (§4.6A).
7. **Round 3 session shrinkage:** the robust within-scene slope is −0.20 (α ≈ 0.8). The expected indoor within-scene variance cut is about 4–23%, not 25–65% (SPEC).
8. **Draft arithmetic:**
   - The DIODE-in "26% variance cut" is a 74% cut (26% is what remains).
   - The KITTI/ETH3D biases were swapped in three drafts. The correct values are KITTI −0.092, ETH3D −0.026 (`scalebias_unknown.md`).
   - The VLM realistic fused bias is −0.089 (w = 0.284), not −0.068.
   - The A4 and ID-1 card rows were swapped.
   - A plate of 30 px with ±1 px per edge gives 4.7%, not 3%.
   - The "MonoCD 95% same-sign" figure was not found; arXiv 2409.14850 was not found; "Depth Pro 2 88.6% δ25" is unverified.
9. **X0 ρ = 0.43 is the no-information artefact** (both errors contain −y*). It is not evidence of a shared "dollhouse latent". Also, y* itself has a robust SD of 0.049–0.054. The per-object X0-b records are **not archived**, so any re-tabulation is a rerun.

### 4.10 Ordered experiment queue (for the execution agents)

1. **DIODE K provenance (zero compute).** Trace `camera.intrinsics_for`, v3.build metadata and `cohort_v1.json`. Then re-score V5-adapted arms under both K's, labelled.
2. **Middlebury ruler-on-GT confirmation (zero compute).** calib.txt plus one known-size object per far scene. Expected result: labels correct.
3. **Range-compression regression (CPU minutes, cached).** Within-domain Theil–Sen of log error on log GT median; scene resampling; coupling-aware out-of-sample shrinkage gain. Include Middlebury and Boreas as descriptive.
4. **E-ρ (Round 3 #1)** and the **merged E020 analysis**, with the corrected r²-vs-β test and centre crops only.
5. **DIODE Manhattan test.** Wall–wall corners under 1321, 886.81/927.06 and an angular-grid model. Three outcomes are possible.
6. **GT-only F1 (CPU).**
   - Rig height SD(log h*) on AV2/Boreas.
   - Floor, ceiling and door availability plus SD on the cohort, grouped by DIODE scan; Wilson intervals.
   - corr(log h*_GT − μ, y) as the prior-bias ρ test.
   - One availability number replaces the four disagreeing estimates (0.1 / 0.3 / 0.6 / "rare").
7. **Fusion break-even simulation (CPU).** Use cached per-image y*. Sweep availability a ∈ {0.04, 0.2, 0.5}, the corrected bias table, ruler bias +0.08–0.13, and a heavy-tailed error model. Reject any cue with ρ ≥ σ_n/σ_c before building it.
8. **Flip-TTA (about 200 forwards, U and K).** Report G, √E[a²], and flip |Δ log s| against crop |Δ log s| on the same images.
9. **Oracle-mask plane fit in the predicted map (about 80 inferences, K and U).** Gate: robust SD ≤ 0.06, RMS gain ≥ 15% over the **bias-corrected** baseline, ρ < 0.3. This measures focal leakage directly.
10. **KITTI radial z-vs-range slope** (CPU; low priority; KITTI labelled exposed).
11. **Needs authorization (storage is about 30 GB used, at the cap):** an AV2 cuboid X0-b rerun with per-object logging; MfH or human-mesh Gate 2; a defocus capture cohort; MAGE-style training labels (GPU campaign).

**Bottom line.** Splitting depth into relative and metric is correct, and the codebase already does it. The relative half is finished indoors. The metric half is one scalar, and it breaks into **focal first, then one physical length**. Objects in the frame cannot supply either reliably for a single image. They become useful only when pooled over a fixed camera into a rig constant, or when used as training labels. The cheapest high-value next steps are not new cues: they are **auditing DIODE's intrinsics and Middlebury's far-room labels**, and **testing whether the scale head compresses depth range**.

Key repo evidence (absolute paths):
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s10/results/external_per_frame.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s10/results/data_coverage.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s9/results/external_per_image.csv
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/ (decomposition, scalebias_unknown, focal_est, focal_partition, oracle_dist, raw_known, raw_unknown, estimators_domain_known)
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D002_decomposition/focal_shrinkage.json
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json
- /Users/Shared/Code/Projects/VisualOdometry/depthModelMax/v2/camera.py:45
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz (V7 X0, PB pilot)

Literature (verified to exist unless noted): FUMET arXiv 2312.04530; GVDepth arXiv 2412.06080; Gamma-from-Mono arXiv 2512.04303; MoGe-2 arXiv 2507.02546; WildMoGe arXiv 2606.02379; Metric from Human (NeurIPS 2024); H-MoGe arXiv 2612.03132 (numbers unverified); MAGE arXiv 2612.17342 (−24.2% from the abstract; the "vs MoGe-2" baseline is unverified); DIODE arXiv 1908.00463; Middlebury 2021 calib files; OrienterNet arXiv 2304.02009; OSMLoc arXiv 2411.08665.

#### 4.11 Verification note (main session, read-only file check, 2026-12-23)
CONFIRMED: `DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json` contains fx = 1321.3827 and fy = 1321.7367 for 80 DIODE entries and no 886.81. `depthModelMax/v2/camera.py` `CALIBRATION['diode']` = (886.81, 927.06, 512, 384), labelled "DIODE devkit intrinsics". The two disagree by ln(1321.38/886.81) = 0.399. Which value is correct has **not** been determined; queue item 4.10-1 stands.

---

## Round 5 (2026-12-23): shrinkage theory, range compression, label provenance, training-scale fixes

*Context: after Round 4 found that Middlebury far rooms were predicted 2-5x too near and that DIODE has two conflicting focal lengths, the owner asked the agents to keep exploring. This round tests whether one "shrinkage toward the training prior" law explains all measured errors, audits the DIODE and Middlebury labels, and costs out training-scale fixes (object rulers as training labels, range-diverse data).*

**Method.** Seven analyst/hostile-reviewer pairs:
- unified shrinkage theory;
- range compression of the scale head;
- test-time de-shrinkage;
- DIODE intrinsics provenance;
- Middlebury far-room labels;
- rulers as training labels at corpus scale;
- range-diverse data.

A metric-consequences review and two completeness critics followed. The critics added seven more audits:
- DIODE z vs range;
- Middlebury baseline provenance;
- a label-free focal curve;
- the principal-point offset;
- a Depth Pro focal probe;
- NYU scene labels;
- an audit of the MoGe evaluation archive.

**Process.** Everything was read-only. Some sub-reviews ran `python3 -c` for read-only JSON printing. That breaks the brief, and it is recorded here. Every number used below was re-checked by grep and hand arithmetic, and no result depends on those runs. The main session re-checked two facts:
- The `D001_main/per_image.csv` header: col 9 = `gt_median`, col 39 = `log_ratio_median_of_medians`, col 40 = `log_ratio_mean`.
- `s9/external.py:113,119` together with `models/moge_adapter.py:192`: neither K arm passes the principal point.

**Labels.**
- **MEASURED**: a repo path or a fetched or verified paper.
- **DERIVED**: reviewer arithmetic on measured rows.
- **SPEC**: an assumption.

**Protocol.** Unless stated otherwise: MoGe-2 ViT-L (A.vitl), U, raw, per-image AbsRel; the 40-image-per-domain V5 cohort; geo5 = geometric mean of per-domain AbsRel. Every dataset named here is exposed and diagnostic-only (AGENTS §10).

**Middlebury sources differ, so each number names its arm:**
- s10 O1200/step0/1728 tokens;
- S9 vitl_U/K1800;
- S9 vitl_U/K3600.

### 5.0 Summary for the owner

1. **There is no general "range-compressing scale head".**
   - On the five cohort domains, across-image regression of log prediction on log GT gives β ≈ 0.82–1.04 (DERIVED, in-sample).
   - The three indoor domains *under*-shrink (reverse slope b ≈ 0.91).
   - DIODE-in frames at 10–15 m are off by only about −0.08 to −0.10 log (DERIVED).
   - So Round 4's "training depth-range prior" story (§4.6B) is withdrawn. Middlebury's far-room failure (log scale −0.51 to −1.33) is **specific to Middlebury and not yet explained**.
2. **The Middlebury far-room labels are unresolved.**
   - Round 4's argument that the labels are correct ("calib reproduces Z_min and baselines grow with depth") is circular: labelled Z = fB/d with d held in a designed range, so Z ∝ B by construction.
   - Physical objects visible in the saved thumbnails imply the labels are inflated by at least 1.8× (artroom), 2.4× (pendulum) and 2.6× (bandsaw). These are lower bounds (DERIVED).
   - Two different models (MoGe-2 and Depth Pro, under U) put the near scenes about right. That makes a *global* label factor implausible.
   - What survives is a **far-session baseline step**, and with the current evidence it cannot be told apart from scene-specific compression.
   - Until F1 (§5.8) runs, every Middlebury slope, shrinkage or LOO number is conditional. The five far scenes leave all raw composites now.
3. **DIODE: fx ≈ 1321 is still the better-supported intrinsics, but a new rival exists.**
   - If DIODE GT were Euclidean range read as planar z with true f ≈ 887, the curved planes could make an orthogonality fit return a focal 1.22–1.58× too large. The observed ratio is 1.49× (DERIVED).
   - The repo's claim that DIODE depth is "planar z (verified)" (`research_reset/data/interface.py:241`) has no supporting check.
   - The first test needs no K and no download: fit planes to the cached archive GT and look for curvature.
4. **The single-prior shrinkage law is retired.** What survives is y = b(c) + e·δ_f + ε:
   - y = per-image log scale error;
   - b(c) = per-family offset;
   - e = solver elasticity, 0.74–0.87 (MEASURED);
   - δ_f = focal-estimate error;
   - ε = residual, with no detectable within-scene slope.

   δ_f under-responds at long focal *for MoGe-2*. Depth Pro does not show this.
5. **Test-time de-shrinkage is killed.**
   - On Middlebury, the inverse regression line wins in leave-one-out (LOO) log-RMS but **loses in LOO AbsRel (0.48 → 0.60, DERIVED)**.
   - On the cohort, even an oracle per-family constant is capped at −11 to −12% under U and about −4% under K.
6. **Metrics can reverse conclusions.**
   - On Middlebury, U → K makes AbsRel worse (+2.8%) and δ1 worse (0.264 → 0.242), but log-scale metrics better (mean |u| −3.0%, RMS u −7.1%) (DERIVED, S9 1800, n = 7).
   - Report log metrics and signed bias next to AbsRel.
7. **Training-scale ruler labels (MAGE form) remain the only large lever.** Corrected expectations for geo5 raw (DERIVED, ±30%):
   - U: −9% central, −16% optimistic;
   - K: −15% central, −27% optimistic.

   Uncalibrated label bias can *look* like a gain under U through bias cancellation. Requires GPU authorization.
8. **Storage is a blocker.** `du` of `.scratch/` is about 30.4 GB (MEASURED by reviewer), above the 30 GB hard limit. Every download in this round, even a few KB, needs owner authorization or verified cleanup of campaign-owned data first.

### 5.1 The unified theory and the facts it must fit

**Model:** y = b(c) + e·δ_f + ε.
- c is a camera/content family and b(c) is its offset.
- e is the solver elasticity (0.742 at fx×0.8, 0.83–0.87 at ×1.05–1.2; MEASURED, `elasticity.md`).
- δ_f = log f̂_U − log f_true. Under K, δ_f is removed exactly, so 0% of the focal error remains, not 20%. e only sets how large that term was.
- ε is the residual.

A linear-Gaussian Bayes prior on log Z (log Ẑ = w log Z + (1−w)μ) does **not** organise the data.

**The algebra still holds (DERIVED):**
- reverse slope b = r²/w;
- MSE gain of a slope recalibration = Var(x)(w − r²)²/r²;
- (b−1)²·Var ŷ = MSE_offset − MSE_inverse;
- under Berkson errors w = r² and b = 1;
- AbsRel-optimal log bias m* = −σ² for a lognormal scalar.

But "r² = β ⇒ Bayes-optimal" requires the evaluation distribution of x to equal the training prior. Here it is 4–5 focal point masses and 2 Middlebury clusters. So r² vs β is **descriptive only**, and every "not Bayes / over-shrinkage" verdict is withdrawn.

**Checking the model against the measured facts:**

| Fact | Value | Source | Single-prior law | y = b + eδ_f + ε |
|---|---|---|---|---|
| Family bias vs log GT across 5 domains | slope −0.012 (U), −0.027 (K), n = 5, no CI | DERIVED from D001 | inconsistent (predicts −(1−w)) | consistent (flat offsets) |
| DIODE-in and DIODE-out share a true focal but have different focal errors | −0.189 vs −0.114 | MEASURED `focal_est.md` | inconsistent | consistent (content-dependent δ_f) |
| Per-domain across-image β | 0.82–1.04; indoor b ≈ 0.91 (U) | DERIVED; computed on col 40, recompute on col 39 | inconsistent | consistent |
| DIODE-in frames > 8 m (all in scene_00019) | 8 frames, mean −0.124; nearer #15 −0.979 | DERIVED col 39 | inconsistent | consistent (ε outliers) |
| DIODE scene_00019 within-scan slope | +0.388 (U), **+0.034 without #15 and #36** | DERIVED, 14 rows | the "over-dispersion" was 2 outliers | consistent |
| Crop response β (ViT-L, centre crops) | pooled 0.827 (k = 1.5), 0.795 (k = 2) | MEASURED E020 | partly (Bayes w should not depend on k) | consistent; saturating gain |
| Family crop β (ViT-L, k = 1.5) | NYU 1.12, KITTI 0.65, ETH3D 0.84, DIODE-in 0.66, DIODE-out 0.91 | DERIVED from E020 records | inconsistent with one w | consistent (family-dependent) |
| Between-camera focal slope (5 clusters) | 0.837 with DIODE at 1321; 1.006 without DIODE (1 df, ±0.86); 1.58 with DIODE at 886.81 | DERIVED | — | **unidentified** |
| Middlebury K−U lift (label-free; f_norm = 1.57, all scenes) | vitl1800 +0.086, vitl3600 +0.116, vitb1800 +0.076 | DERIVED from S9 | — | favours MoGe under-response (0.833 fit predicts +0.077; no-DIODE fit +0.02), but does not pin the slope |
| Depth Pro K−U on Middlebury (= log fx/f̂_DP) | mean −0.049, SD 0.162; no co-variation with MoGe | DERIVED from S9 | — | under-response is **model-specific** |
| Spread of the Middlebury K lift at one fixed focal | SD 0.046 → about 0.058 log focal noise | DERIVED | — | consistent with within-family SD 0.049–0.120 (`focal_est.md`) |
| Within-image depth bands (`depth_bands.csv`, arm not stated) | γ ≈ 0.83 (DIODE-out), 0.97 (KITTI), 0.95 (ETH3D) | DERIVED | — | outdoor shape term for the decoder, not the head |

Two further estimates:
- The focal prior width is τ_f ≈ SD(f̂)/(w·σ_crop) = SD/0.378, which gives about 0.13–0.32 log (DERIVED/SPEC).
- The ceiling on the shrinkage theory's practical value: under U, ≤ about 1% (0.00052·e² ≈ 0.0003 of the 0.0309 pooled MSE, DERIVED, in-sample); under K, 0.

**The real levers are:**
- K/EXIF;
- per-rig offsets;
- label audits;
- far-indoor coverage, which is unmeasured.

### 5.2 DIODE verdict

**What is settled (MEASURED):**
- The cohort uses K = [1321.38, 1321.74, 511.5, 383.5] (HFOV 42.36°, VFOV 32.40°, DERIVED).
- The devkit/V2 pair 886.81/927.06 is exactly 60°×45°. These are design values; 927.06/886.81 = 1.045, a non-square pixel.
- A square-pixel 60° camera would have a 46.8° VFOV, not 41.6° (DERIVED).
- Issue #20 (EasternJournalist, 2024-07-11; open, no replies) fitted 42.3°×32.4°, SD < 1°, by orthogonality. It says nothing about z vs range.
- The Hugging Face card adopts that correction. The correction and the benchmark come from one group.

**Three hypotheses (plus one more case):**
- **H1:** z-depth with f = 1321.
- **H2:** z-depth with f = 886.81/927.06.
- **H3:** Euclidean range read as z, with true f ≈ 887. Planes bow by +7–11% (1321) or +15–23% (886) at the edges (DERIVED). The focal scale that restores 90° corners under H3 is 1.22–1.58×, which brackets the observed 1.49×. So H3 can *mimic* the issue-#20 fit.
- **Equiangular grid:** centre f ≈ 977.8 px. Two cases: with range values, or with z values. Under the z-valued case planes are also curved, so curvature alone does not prove range.

The DIODE reviewer put confidence in 1321 at about 85–90% (SPEC). That was before the H3 mimic argument. The main session lowers it to **about 75–85% (SPEC)**.

**Other evidence, all weak or circumstantial:**
- The solver reads f̂ ≈ 1094 px (indoor) and 1180 px (outdoor), between the two candidate K values (DERIVED).
- Under 886.81, DIODE's normalised focal (1.386) would sit next to NYU's (1.334). Its focal errors would then be the only positive ones (+0.210/+0.285), against −0.016 to −0.040 elsewhere (DERIVED).
- Depth Pro 2 reads DIODE at f_norm 1.62–1.73. But Depth Pro 2 misreads KITTI by −0.081, so it fails its own control, and it is not a decisive tie-breaker. In H26, MoGe-2 reads one DIODE-in frame consistently with 886.81.

**Consequences:**
- No cohort or Round 1–4 MoGe-2 result changes, because the cohort already uses 1321.
- If 886.81 were true, known-K DIODE bias would be about −0.28 to −0.30. This uses the shrink-branch elasticity, extrapolated beyond the ×0.8 measured range (DERIVED).
- Re-scoring V5 arms under 886.81 would add the same artefact to every arm, because elasticity is model-independent (0.742–0.751). So re-scoring is not needed.
- The V5 fine-tune moved DIODE known-K bias by ≤ 0.046 log (DIODE-out −0.024/−0.046, MEASURED `scalebias_known.md`). How much of that is due to K is not identified.
- `loss_normal` builds predicted and GT normals with the same K (`v4/losses.py:100–101`). It is unbiased when pred = GT. The real conflicts are:
  - teacher-normal pixels (`~v_g`, line 106);
  - `fov_x`;
  - `reference_depth`.
- V2–V4 contamination is limited to camera-ray checkpoints, K-dependent metrics, and opt-in `--canonical-focal` runs. `zoom_mode='canonical'` does not depend on K.

**Archive provenance.**
- Every cohort label comes from the MoGe-curated archive (`src/fetch.py:11–12`, REV `574610d7…`). Depth is log-coded uint16, with a step of 1.22e-4 (DERIVED).
- The card's DIODE-out count of 458 against 446 is a card typo (325 + 446 = 771), not filtering.
- The DIODE cohort has 3 indoor and 3 outdoor scans. Every DIODE-in frame above 6 m is from scene_00019. Report DIODE per scan and quote no bootstrap CI.

### 5.3 Middlebury verdict

**Exonerated (MEASURED/DERIVED):**
- Loader arithmetic (`fresh.py:120–124`, with doffs added).
- The PFM ×1/255 repair (header scale −0.003922 on all 7 scenes).
- Pixel units on the *far* scenes. Z_max = fB/vmin matches exactly on artroom and bandsaw. This is independent of the chess-only rewarp.
- No zero-mean disparity noise can produce e^{1.12}. σ_Z/Z is ≤ 2.6% at the medians even with σ_d = 1 px.

**Not audited:**
- How baseline B was measured. The dataset page gives no procedure.
- The far scenes' true size. Far GT medians are 8.64–13.29 m.

**Evidence that the far labels are inflated (WEAKEN to lower bounds):**
- Thumbnail rulers: artroom door ≥ 1.8×, pendulum seat ≥ 2.4×, bandsaw stool ≥ 2.6–3.1× (DERIVED).
- The inventory is **4 jpgs (134,705 B)**, not six. There is no chess thumbnail and the ladder ruler is unverified.
- Traproom's "k ≈ 1.8" is the model's own ratio and is dropped.
- Implied true baselines spread 2.75×, so they are not one fixed robot stroke (SPEC).
- The calib focal clusters at about 1729–1740 px for far scenes and about 1758–1762 px for near ones. That is weak support for separate calibration sessions (non-discriminating).

**Evidence against a global factor:**
- Depth Pro under U: chess −0.140, skates −0.119.
- MoGe vitl3600: +0.107, −0.018.

Both near scenes are about right in both models, so a shared ×3.5 factor is implausible. Under K, Depth Pro skates goes to −0.381, so state the protocol.

What survives: **a far-session B step vs scene-specific compression.** Depth Pro also fails the far scenes:
- artroom −1.30, ladder −1.16, pendulum −0.77, traproom −0.98;
- **bandsaw −3.56 (U) / −3.83 (K)**, with order inversion 0.827. That is a degenerate prediction, excluded from compression arguments.

Probability that artroom, bandsaw and pendulum labels are inflated by at least 2×: **about 50–80% (SPEC)**. The labels review said about 80%. The baseline review shows that compression explains the same pattern. F1 decides.

**Principal point.**
- Neither K arm uses cx/cy. MoGe gets `fov_x` only; Depth Pro is rescaled by fx/f̂.
- Protocol label for both: **"known fx, principal point assumed central"**.
- The scenes are not centred. δ = (cx − W/2)/f:

  | bandsaw | traproom | ladder | artroom | pendulum | skates | chess |
  |---|---|---|---|---|---|---|
  | −0.236 | +0.176 | +0.161 | −0.097 | −0.092 | +0.022 | −0.004 |

- Round 4's refutation of the principal point is therefore wrong in its reasoning. The right refutation: known-K *harm* appears only on chess and skates, where |δ| ≤ 0.022.
- The principal point is not the primary far-room cause: about 90% (SPEC). An effect ≤ 0.03 nats: about 60% (SPEC). A first-order learned-focal channel is unmeasured.

**Protocol (adopt now):**
1. Remove artroom, bandsaw, ladder, pendulum and traproom from raw composites and rankings ("label-scale suspect").
2. Report near (2) and far (5) separately, with per-scene log scale, raw and aligned AbsRel, and valid pixels.
3. Never rescale labels using model output. Use only GT-side rulers or geometry, labelled "ruler-corrected GT, diagnostic", with k and its CI.
4. Use aligned or scale-invariant AbsRel plus inverse-depth AbsRel as the far-scene metric.
5. Ruler-audit every new stereo/structured-light GT before using it in a generalization cohort.

### 5.4 Test-time vs training-time fixes

**Test-time fixes: all killed or diagnostic.**

| Fix | Evidence (DERIVED unless marked) | Verdict |
|---|---|---|
| Inverse-regression de-shrinkage, Middlebury (s10 1728, U, n = 7) | w 0.518, r² 0.839, b 1.62 [0.80, 2.43]; log-RMS 0.959 → offset LOO 0.671 → inverse LOO 0.579; **AbsRel LOO 0.48 → 0.60** (chess 1.14, traproom 1.83) | KILL; also conditional on F1 |
| Classical 1/w correction | +25% MSE at w = 0.8; unbounded MSE when w is estimated (Krutchkoff 1967) | KILL |
| Per-family constant, oracle (U) | geo5 0.1186 → 0.105 (median) / 0.104 (AbsRel-optimal), i.e. −11 to −12%; ETH3D worsens 0.1095 → 0.1188 (MEASURED `estimators_domain_known.md`) | ceiling only; family unknown at deployment |
| Same, under K | geo5 0.1000 → about 0.096 (−4%) | ceiling |
| Pooled single offset (U) | −6 to −7% geo5 in-sample, but NYU +16%, ETH3D +17% (MEASURED) | the reference any line must beat out-of-sample |
| Global focal recalibration (Round 4 #19) | between-camera slope unidentified; crop β family-dependent 0.58–1.19 | KILL for deployment |
| Range-aware head / linear stretch | indoor b < 1 means contraction is in-sample optimal; gain ≤ 0.006 log-MSE before CV | KILL |
| Depth Pro 2 focal under zoom | RMSE 0.2185 vs constant predictor 0.1525 (MEASURED, V6 report); aggregate β 0.633 vs A.vitb 0.812 (DERIVED) | KILL as a deployment cue |
| "g(ŷ) cannot beat CLS" (data-processing argument) | ŷ includes the solved relative-depth median, which CLS never sees | argument killed; no stacking on a retrained CLS head (guidance) |

**Training-time fixes.**

*Ruler labels at corpus scale (MAGE arXiv 2612.17342, verified; FUMET arXiv 2312.04530, verified).*

The label-noise analysis:
- Per-object σ_ε ≈ 0.127 (k = 3, r = 0.28).
- Added head SD 0.015–0.047 in-distribution: +4–6% RMS under K, larger indoors out of distribution.
- Erosion bias 2δ/ℓ_px = 0.05–0.16, with **Z overestimated**.
- **Bias is binding.** |b̄| ≤ 0.02 needs about 310–930 calibration objects per category with metric GT, shown to transfer to a held-out rig.

Expected geo5 change (DERIVED):

| Protocol | Central | Optimistic |
|---|---|---|
| U | −9% | −16% |
| K | −15% | −27% to −28% |

Constraints:
- Labels can fix only **excess** compression. A Bayes-optimal predictor has w < 1, so forcing w → 1 raises MSE.
- With a 40 px floor at f ≈ 721 px, cars and people cover only about 3–30 m.
- Cost (DERIVED): 12,209 img/h at micro-batch 1 on an RTX 3090. S3 ≈ 197–240 GPU-h with an online teacher. Full campaign 209–242 h, $416–482 at $1.99/h. Lambda only.

*Range-diverse local data: 0 to −3% (SPEC).*
- The base already covers it. MoGe-2 trained on 24 datasets with Hypersim medians up to 44.9 m and TartanAir up to 59.3 m (MEASURED).
- S164 swaps in synthetic data and is scored only on in-range development scenes. It is +6.0% vs R130 on ARKit and better on AV2; far-range effect not measured.
- R158's −7.3% is single-seed best-of-4 with t ≈ −0.9. The fixed 384-update design cannot identify data scaling.
- The useful local role is a **fresh far-indoor evaluation cohort**: about 200 frames, ≤ 1 GB, needs authorization. Per-stratum bias measurement needs about 760 frames for 80% power (1.8–3.6 GB, DERIVED).

### 5.5 Merged ranked table (Rounds 1–5; gains DERIVED/SPEC unless marked)

| # | Idea | Expected gain | Confidence | Cheapest falsifier |
|---|---|---|---|---|
| 1 | **Label/protocol audit, expanded**: DIODE z-vs-range + K; Middlebury F1/F2; MoGe archive vs raw; NYU index check | Decides which biases are real; may move the Middlebury mean 0.49 → about 0.09–0.15 as a *benchmark correction* (SPEC) | high informative | Plane-curvature sweep on cached DIODE GT; ruler-on-GT |
| 2 | External K (EXIF/owned crop), gated per family | −16% geo5 if exact (MEASURED); −5 to −10% realistic; true-K DIODE-in alone is −6.3% of geo5 (DERIVED) | medium | Focal-noise injection curve |
| 3 | Per-camera self-calibrated K + session pooling (R3) | −8 to −13% on sequences; 0 on stills | medium | E-ρ |
| 4 | Rig height (pooled) + plane fit, driving | −14% beyond a per-rig constant | ≈55% | AV2/Boreas SD(log h*) > 0.05 |
| 5 | Ego-motion sequence scale (R1 #1) | −10 to −20% on posed frames | ≈0.4 | σ_eff ≥ 0.077 |
| 6 | Rulers as training labels (MAGE/FUMET), C ≥ B gate | U −9%/−16%, K −15%/−27% | ≈35% central | F0 excess-compression rule (§5.8) |
| 7 | **Label-free focal-response curve (new)**: MoGe U focal on 10+ families; Depth Pro from cache | diagnostic; would give a calibrated U-mode focal prior if the slope survives without DIODE | high informative | Slope CI includes 0 with DIODE excluded |
| 8 | Merged E020 analysis (family crop β) | zoom |Δ| −15 to −35% | high informative | UniDepthV2 excluded; centre crops only |
| 9 | Selective prediction | −10 to −15% mean |e| at 80% coverage | ≈55% | Flat LOFO risk-coverage curve |
| 10 | Indoor K floor + ceiling | −1 to −6% geo5-K | ≈30% | Availability < 30% |
| 11 | Lane width (refines #4) | adds to #4 only if ρ is low | ≈40% | ρ(lane, height) > 0.5 |
| 12 | Outdoor within-image (s, γ) fit | ≤ outdoor aligned headroom; DIODE-out γ ≈ 0.83 supports it | ≈25% | γ CI includes 1 outdoors |
| 13 | **Metric reporting protocol (new)** | 0 gain; prevents sign-flipped decisions | high | — |
| 14 | WiSE-FT | F1 recovery, raw ±3% | ≈0.5 | No interior Pareto point |
| 15 | Flip-TTA floor | 0–2%; diagnostic | 90% informative | ρ ≥ 0.9 everywhere |
| 16 | Fine-grained car rulers | 0.040 vs 0.050 on paper | ≈10% | AV2 per-object rerun |
| 17 | Humans under K / MfH | ≈0 on benchmarks | ≈15% | < 15 usable people |
| 18 | Single-shot defocus | −14 to −61% where blur exists | 15–20% | Synthetic ceiling σ > 0.15 |
| 19 | Zoom-Δ verifier | 1.5–3% | 20–30% | Within-family |r| < 0.2 |
| 20 | Local range-diverse data / far-indoor cohort | 0 to −3% (training); evaluation value high | ≈15% for ≥5% | needs authorization |
| 21 | Principal-point offset check (new) | nuisance removal on Middlebury | low priority | L1 redesigned (§5.8) |

Dropped from the Round 4 table:
- #6 (range-compression diagnostic) is folded into #1: the cohort result is already in, and Middlebury is a label question.
- #19 (global focal recalibration) is killed.

### 5.6 Kills (one line each)

- **r² = β as a "not Bayes / over-shrinkage" verdict:** invalid when the evaluation cohort does not match the training prior.
- **"Pivot f* ≈ 0.886 means the Middlebury K lift should be about 0":** unit error. f* is in half-diagonal units, and Middlebury f_norm is 1.57.
- **"Slope 0.833 is entirely DIODE leverage, retire it":** the label-free Middlebury K lift (+0.076 to +0.116) contradicts this, for MoGe.
- **"Slope ≈ 1.0 without DIODE":** 1 df, ±0.86. Unidentified.
- **DIODE within-scene over-dispersion (α ≈ 0.8, 4–23% variance cut):** two outliers (#15, #36). Without them the slope is +0.034.
- **"Training depth-range prior explains Middlebury":** DIODE-in frames at 10–15 m sit at about −0.08 to −0.10.
- **"Saturation within far rooms":** slope 1.44 without traproom. One scene.
- **"Var(p) ≈ 0.005–0.05":** that range is Var(e).
- **Linear de-shrinkage / range-aware head:** indoor b < 1; LOO AbsRel gets worse on Middlebury.
- **√(A² + (0.75·SD)²) oracle and "−14%":** use the measured −11 to −12% (U) and about −4% (K).
- **"In-sample gain −0 to −5%":** the nested pooled offset alone gives −6 to −7%.
- **Data-processing "g(ŷ) cannot beat CLS".**
- **DIODE-in 40–80 m bin (−2.09) as evidence:** 52 pixels.
- **"Calib reproduces Z_min, so Middlebury labels are right":** circular.
- **Middlebury slope −0.49 / GT^0.52 as compression evidence:** two clusters, effective n = 2, labels suspect.
- **Point estimate "k ≈ 2.5–3.5":** lower bounds only. Traproom "k ≈ 1.8" is circular.
- **"K lifts every Middlebury scene +0.1–0.2":** +0.009 to +0.148 (vitl1800) and +0.034 to +0.200 (vitl3600).
- **"Principal point refuted on centred scenes":** 5 of 7 have |δ| ≥ 0.09. The correct refutation is that the harm appears only where δ ≈ 0.
- **"δ1 unchanged under K" and "δ1 moves only on DIODE-in":** both false.
- **F2's predicted 8–12% log-metric gain from K:** measured 3–7%.
- **Coupling-bias correction for regressions on log GT:** no coupling when x is the truth.
- **"Uniform factor + δ1 = 0 indicates labels, not compression":** global-scale compression produces exactly that.
- **"Added range lowers R², so compression worsens":** a wider prior reduces shrinkage. The real harm from ambiguous data is re-bias.
- **"α ≈ 0 data scaling from R50 vs R130";** **"clipping dominated by range sources"** (Taskonomy clips on 12/18 draws, the same as Hypersim); **"S164 is the direct range test".**
- **"ETH3D far indoor frames":** they are outdoor facade and courtyard scenes.
- **"Perfect would be w = 1"** and **the F0 "(1−w) CI" kill rule:** neither can fire under ordinary Bayes shrinkage.
- **"Pessimistic +2% under U":** wrong sign. Bias cancellation makes it look like a gain.
- **"Cars cover 5–60 m":** about a 30 m cap at a 40 px floor.
- **"VFOV 41.6° for a square-pixel 60° camera":** it is 46.8°.
- **"Train-time K moved DIODE ≤ 0.013 log":** ignores DIODE-out (−0.046) and is not attributed to K.
- **"GT normal targets off by 22°":** the same-K loss is invariant at pred = GT.
- **Indoor EEE counts "9/11/9/3/5/3":** those are outdoor counts; indoor is 14/7/8/8/1/2.
- **Pitch r = 1.49:** it is r_y = 1.426.
- **Δel shift gap 77 px:** it is 70 px.
- **Equiangular bow "37 px":** 52.6 px by the stated formula, about 47 px as a sagitta.
- **"Three architectures place DIODE above 886.81":** Depth Pro v1 and v2 share a lineage, and MoGe-2 H26 reads one frame at 886.
- **Depth Pro DIODE tie-breaker, and the Depth Pro v1 vs MoGe Spearman kill rule:** the KITTI control fails, and the n is too small to reject.
- **NYU "10 of 40 frames from 5 scenes":** 1–3 likely split pairs (SPEC). Within-scene NYU analysis is impossible on `cohort_v1` by design.
- **R0 type-run NYU proxy.**
- **"FoundationGeo is the worst under U":** in E020, UniDepthV2 is worse (|Δ| 0.218 vs 0.149).
- **Citation arXiv 2605.29255:** not found.
- **"MetricHMSR says MfH achieves only global scaling":** not in the abstract.
- **"Issue #20 side-by-side top views":** not in the fetched text.
- **"Computational camera" attributed to the DIODE paper:** the phrase is not in the paper.
- **PureCLIP-Depth "far-range negative bias":** the paper exists (arXiv 2603.16238); the claim is unverified.

### 5.7 Corrections to earlier rounds

1. **§4.0 item 5, §4.8 line 1157, §4.10-2 ("labels probably right", "expected result: labels correct").** The argument is circular, so this is now **unresolved**. Wording: "loader arithmetic verified; metric label scale (B) not audited". No expected outcome is pre-registered for F1.
2. **§4.6A "far scenes genuinely 9–13 m".** The measured range is 8.64–13.29 m. Sibling calib checks only rule out gross *relative* B errors (skates bounds agree to about 4.5–14%).
3. **§4.6B.**
   - The slope −0.49 is a two-cluster contrast and is label-suspect.
   - "Depth Pro −0.77 to −1.30" omits bandsaw (−3.56 U / −3.83 K), which is a Depth Pro failure.
   - "ARKit fit medians 0.45–2.09 m" are S10's 20 frames, not S7's 795-frame CLS set (AV2 medians 5–20 m).
   - "+0.1–0.2 uniform lift" and the principal-point refutation are corrected per §5.3.
   - The within-scene α ≈ 0.8 is withdrawn.
4. **§4.9-1 (known K on Middlebury +3%).** Still arithmetically right (0.4916 → 0.5062), but now conditional. If labels are inflated, the far-scene "improvement" under K is movement toward wrong labels.
5. **§4.9-3.** The r² > β "lean to over-shrinkage" is withdrawn. 1.079 is descriptive only.
6. **§4.9-7 / Round 3 session shrinkage.** The 4–23% within-scene variance cut is withdrawn. There is no measured within-scene slope.
7. **§4.3 and §4.4 ("solver shrinks, slope 0.833").** Replace with: "family-dependent crop β 0.65–1.12 (ViT-L); between-camera slope unidentified; MoGe under-responds at f_norm 1.57 (label-free K lift)".
8. **§4.7 row 19.** Killed.
9. **§4.6A DIODE.**
   - Add H3 (range read as z) and the equiangular z/range cases.
   - `interface.py:241` "verified" should read "assumed". That edit is for the owner or an execution agent, not this read-only pass.
10. **§4.1 and every DIODE statistic.** Effective n is 3 scans per split. NYU clusters are 8-id proxy blocks (`cohort.py:46`), so NYU CIs are effectively iid; expected inflation ≤ 2% after domain weighting (DERIVED).
11. **Lines 521 and 1064.** Label 0.1266 as the *arithmetic* mean (the `zero` row of `estimators_domain_known.md`). Line 1162 already does.
12. **§4.6G.** WildMoGe's far-landmark regime (tens of metres and beyond) does not explain 10 m indoor rooms.
13. **Round 4 Depth Pro K protocol.** It is a pure rescale. Depth Pro K−U is a label-free focal error, not a depth-model response.
14. **Housekeeping.** Four WebFetch jpgs (134,705 B) sit outside the campaign ledger. Record them in the ledger or delete them.

### 5.8 Ordered experiment queue (for execution agents)

0. **Zero cost, now.**
   - Apply the §5.3 Middlebury quarantine and protocol labels ("known fx, pp assumed central").
   - Annotate NYU CIs as proxy-clustered and DIODE as 3 scans with no CI.
   - Recompute the per-domain β/r²/b table on col 39 with scene-grouped resampling, and pre-register T ≤ 0 indoors.
   - Tabulate Depth Pro K−U focal errors from cached S9/S10 rows on every family. Fit δ_f against log f_norm with DIODE at 1321, at 886.81, and excluded.
   - Read the MoGe U focal on Middlebury from S9, if it was logged. The 0.833 fit predicts about −0.10; the no-DIODE fit about −0.03.
1. **DIODE step 0 (CPU, cached archive GT, 80 images, no download).**
   - Fit planes to large walls, floors and facades, per scan, and regress the out-of-plane residual on ρ².
   - Sweep the curvature-implied f_t continuously. Pre-register: a ρ² coefficient CI that excludes 0 means range or equiangular; flat under all K means z.
   - Controls: NYU and ETH3D.
   - Then:
     - **Check B**: pure-rotation homography on the six listed same-scan pairs. Horizontal shift 233.0 px (1321) vs 156.4 px (886); Δel 233.1 vs 163.5 px. Fit 1321, 886.81/927.06 and 978-equiangular.
     - **Check C**: Manhattan corners.
   - In the same pass: per-image max of NYU archive GT (masked vs clipped at 5 m) and the removed-surface fraction.
2. **Middlebury F1 ruler-on-GT (CPU, cached npz).**
   - Back-project the object endpoints from the GT: artroom door and handle, bandsaw stool and block courses, pendulum seat and row pitch, with chess squares as control. Identify the ladder orientation first.
   - Decision rule:
     - "inflated" if median L_GT/L_nominal ≥ 2 on ≥ 3 far scenes and chess is within 1 ± 0.2;
     - "labels stand" if within 1 ± 0.25.
   - F2: GT floor-plane camera height. 3–6 m means inflated; 0.8–2.0 m is plausible.
3. **Label-free MoGe focal-response curve (a few hundred U forwards, within inference authority).**
   - Families: NYU, KITTI, ETH3D, DIODE ×2, Middlebury, ARKit, AV2 including side cameras, Boreas, SPECTRA, Booster.
   - Scene-cluster bootstrap. UniDepthV2 excluded. Run before any shrinkage modelling.
4. **§4.6B/§5.4 regression, CPU, scored by LOFO AbsRel** (not log-RMS alone), against the pooled-offset reference, reporting per-family harm for both arms. Middlebury is descriptive only, after F1.
5. **Carry over from §4.10:** E-ρ, the merged E020 (family β, centre crops), flip-TTA, oracle-mask plane fit, GT-only rig height F1, and the fusion break-even simulation.
6. **Principal-point L1, redesigned.**
   - Compare solver reprojection residuals with centred vs calibrated-cx uv, and fit cx freely.
   - Adopt K-full only if the residual drops *and* the fitted cx tracks the calibrated cx across the 5 off-centre scenes.
   - The original |Δ_pp| ≥ 0.10 rule could adopt the wrong protocol. Low priority.
7. **NYU R2.** Index-space check (0- vs 1-based `testNdxs`). Then find out which split the historical "NYU 567" training frames came from.
8. **Needs owner authorization (scratch about 30.4 GB, above the cap):**
   - Middlebury 2021 calib.txt for all sibling scenes (KB). Then artroom2 disp/calib (10–20 MB) to compare a fixed structure across captures. A B error preserves angles; a doffs error does not.
   - Raw-loader paired audit (NYU 0.44 GB, DIODE val 2.77 GB; streaming still counts). NCC gated on peak *location*. NYU threshold at max(archive step, 1 mm quantisation).
   - A NYU metadata ranged read.
   - A fresh far-indoor evaluation cohort (about 200 frames, ≤ 1 GB).
   - The AV2 cuboid X0-b rerun.
   - **The MAGE-style GPU campaign**, in order:
     - F0 rule: per domain, LOFO, slope term beyond intercept must give < 5% gain everywhere outside Middlebury, **and** |μ_d| ≤ 0.03 under K, or the campaign is killed;
     - F1: arms with both bias signs, evaluated on held-out domains;
     - S3 gate: ≥ 8% dev gain under K, no U regression, and C ≥ B.

**Metric protocol for all of the above:**
- Report AbsRel, mean |log|, the existing `log_rmse`/`silog`, signed u, and aligned AbsRel.
- Add octave range strata, a δ-curve, and Theil–Sen slopes with scene-cluster bootstrap.
- Strata with < 3 scenes are descriptive only.
- Count pixels clamped at 1e-6 as failures.
- Label every composite as geometric or arithmetic.

**Bottom line.** Round 5 removes the theoretical scaffolding built around shrinkage. No general range compression exists on the cohort. Bayes-style slope tests are not identifiable here. Test-time de-shrinkage loses where it matters (AbsRel, out of sample). The two "anomalies" that drove Rounds 3–4, DIODE-in's focal bias and Middlebury's far rooms, are now primarily **label and provenance questions**. Both can be tested on cached data with CPU-only geometry checks. The deployable levers are unchanged: true focal (K/EXIF), per-rig constants, and, at GPU scale, bias-calibrated ruler labels.

Key repo evidence (absolute paths):
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv (col 39 = log_ratio_median_of_medians, col 40 = log_ratio_mean)
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D002_decomposition/focal_shrinkage.json, error_vs_depth.csv
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/ (focal_est, focal_partition, elasticity, scalebias_known, estimators_domain_known, estimators_pooled_domain_unknown, oracle_dist, raw_known, raw_unknown, other_metrics_unknown)
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json; src/cohort.py; src/fetch.py
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s9/results/external_per_image.csv; s9/external.py:113,119; s9/fresh.py:104–124
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s10/results/external_per_frame.csv, data_coverage.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/models/moge_adapter.py:192
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/experiments/E020_camera_consistency/ (records_*.jsonl, summary.txt)
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/SESSION12_REPORT.md, DATA_PLAN.md, PROTOCOL.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/data/interface.py:241
- /Users/Shared/Code/Projects/VisualOdometry/depthModelMax/v4/losses.py:92–107; depthModelMax/v2/camera.py:45
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/paper/figure_data/qualitative/ (four DIODE raw-loader npz)
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/research_reset_s9/fresh/middlebury_*.json

Literature:
- Verified: DIODE arXiv 1908.00463; diode-devkit issue #20; HF Ruicheng/monocular-geometry-evaluation card; MAGE arXiv 2612.17342; FUMET arXiv 2312.04530; WildMoGe arXiv 2606.02379 (body numbers unverified); CHARM3R arXiv 2508.11185 (loose analogy); RED-T (IJCAI 2023); Krutchkoff 1967 (Technometrics 9(3):425); Frost & Thompson 2000 (JRSS-A 163(2)); Tofallis 2015 (JORS 66(8)); Gurram & López arXiv 2302.10007.
- Exist, with the claims used here unverified: PureCLIP-Depth arXiv 2603.16238; Wu et al. arXiv 2510.19814; MetricHMSR arXiv 2506.09919.
- Not found: arXiv 2605.29255.

---

## Housekeeping note (2026-12-23): storage cleanup by owner instruction

- **Deleted permanently:** `DepthModelMax_Research/.scratch/` (≈30 GB, git-ignored). It held the S6 DA3/Depth Pro weights, the S9–S12 run checkpoints (including **R158** and **R50L11**), cached evaluations, raw downloads and the V5 cohort images. Consequence: every queued experiment that reuses those weights or caches (WiSE-FT §2.7/§4.7, re-scoring V5 arms, flip-TTA, E020 re-runs needing images) now needs retraining or re-downloading, which counts against the download budget.
- **Archived, then removed:** `DepthModelMax_Research/models/` (8.9 GB) and `DepthModelMax_Research/benchmarks/raw/` (1.8 GB) → `DepthModelMax_Research/archives/DepthModelMax_models_benchmarks_raw_20261223.tar.zst` (8.2 GB, zstd -15, 11,393 entries verified equal to the source, SHA-256 in the `.sha256` file alongside). Restore with `zstd -dc <archive> | tar -xf -` from `DepthModelMax_Research/`. This overrides the AGENTS.md "immutable evidence" rule for these two folders at the owner's explicit request. `benchmarks/consolidated/` (git-tracked) was kept.
- Repository size: 44 GB → 11 GB.

---

## Round 7 (2026-12-23): distilling existing models

*Context: the owner asked how well it would work to distil the existing good depth models (MoGe-2, MetricAnything, DA3, UniDepthV2, Depth Pro, FoundationGeo, and so on) into whatever new architecture we build, and then improve the student from there. "Distillation" here means training a student network to reproduce a teacher network's outputs (pseudo-labels) on large amounts of unlabelled images, instead of, or as well as, training it on ground-truth depth. Four hostile reviews checked the first drafts against the repo and the papers. This section is the reconciled result. Nothing was executed for this round. Labels: MEASURED = read from a repo file or a verified paper table; DERIVED = arithmetic on measured numbers; SPEC = speculation.*

### 7.1 Direct answer

Distillation is a good way to **start** any new architecture and a good way to **teach it invariances**, especially zoom/crop consistency. It is a poor way to **fix metric scale**, which is where most of our error is.

- **Initialisation and compression: works, gets you to roughly teacher parity.** Our from-scratch small CNN (H17, 2.52M parameters, synthetic data) reached 0.40006 raw AbsRel on held-out data (MEASURED, §Round 2). Teacher pseudo-labels would put a new architecture near teacher level instead. In Depth Anything V2 (arXiv 2406.09414, Table 5, MEASURED from paper), students trained on ViT-G pseudo-labels reach parity with the teacher but do not beat it: ViT-L 0.074 vs teacher 0.075 on KITTI, a tie; NYU 0.045 vs 0.044; ViT-S 0.078 on KITTI. The headline "−25% to −37%" gains in that table compare pseudo-label students with **same-size students trained on synthetic data**, not with the teacher. Expect parity, roughly 0–4% behind (DERIVED from DAv2).
- **Invariances (zoom/crop): the best use.** It removes at most the systematic part of the zoom error, about 40% of |Δ| (§7.4).
- **Metric scale: little or nothing beyond what an ensemble of the teachers already gets.** That is about −5% raw AbsRel, perhaps −11% in the optimistic case. Gains beyond that need metric ground truth or new per-image metric evidence (K/EXIF, known-size objects, ego-motion; Rounds 3–5), not more teachers.

Why scale is the bottleneck: on the 191-image composite, raw AbsRel is 0.1216 and the oracle-scalar (shape-only) AbsRel is 0.0418 (MEASURED, FAILURE_MODE_ANALYSIS.md:16). About 0.080 of the 0.1216, roughly 65%, is global scale (DERIVED; the composite is a geometric mean of domain means, so the subtraction is approximate). A student that copies teachers copies their scale errors.

### 7.2 The math: what a student can and cannot learn from teachers

**Error decomposition.** For image x, let the teacher's per-image log-scale error be e_T = β(x) + η(x). Here β is the smooth, learnable bias (what the teacher systematically gets wrong for images like this), and η is idiosyncratic noise (what changes under small nuisance changes: crops, flips, resolution). A student trained to imitate learns approximately β and some distillation error d, so

E[e_S²] ≥ E[β²] + E[d²].

This is **not** E[e_S²] ≥ E[e_T²]. A student can beat its teacher by not reproducing η. That is the mechanism behind every "student beats teacher" result. But β is the part that matters for scale, and β is exactly what imitation reproduces.

**Data-processing argument.** A student that sees only the RGB image and the teachers' outputs gets no new information about metric scale. The correct statement is "no new information about scale", not "cannot reduce error". The student can still denoise (drop η) and can still re-weight teachers.

**Multi-teacher averaging.** With M teachers of equal error SD σ and pairwise log-scale error correlation ρ, the average has

SD = σ · √(ρ + (1 − ρ)/M).

Measured ρ values (MEASURED, FOUNDATION_MODEL_COMPARISON.md:63–66):

| Setting | ρ |
|---|---|
| HAMMER, 7 models, pairwise median | 0.84 (K) / 0.85 (U) |
| HAMMER, pairwise min | 0.65 (K) / 0.79 (U) |
| DDAD | 0.36 (K) / 0.81 (U) |
| MoGe-2 ViT-L vs FoundationGeo | 0.68 (U) / 0.72 (K) |

(K = known intrinsics; U = unknown intrinsics, our deployment default.)

Correction of an earlier label: the "0.82σ ensemble floor" in PREVIOUS_RESEARCH_REVIEW.md:59 is √0.68 = 0.825, the **M→∞ limit** (DERIVED). It is not a measured two-model result. The two-model value at ρ = 0.68 is √(0.68 + 0.32/2) = √0.84 = **0.917σ** (DERIVED).

**The formula predicts the measured ensemble almost exactly.**
- Predicted two-model gain on the scale component: 0.0798 × (1 − 0.917) = 0.0066, which is −5.5% of 0.1216 (DERIVED, 191-image cohort).
- Measured ViT-L + FoundationGeo ensemble: 0.0959 vs 0.1009, which is −5.0% (MEASURED, PREVIOUS_RESEARCH_REVIEW.md:58, V6 LOFO cohort).
- The cohorts are not matched. Still, the measured gain is fully explained by plain two-member variance reduction. Nothing suggests a hidden decorrelated signal that a clever student could extract.

**Ceiling for averaging any number of teachers (DERIVED):**

| Assumed ρ | SD at M→∞ | Raw AbsRel | Change |
|---|---|---|---|
| 0.84 (HAMMER median, realistic) | 0.917σ | 0.0418 + 0.0732 = 0.1150 | −5.4% |
| 0.68 (only measured U pair on this composite, optimistic) | 0.825σ | 0.0418 + 0.0658 = 0.1076 | −11.5% |

The −11.5% row assumes every added teacher is as decorrelated from ViT-L as FoundationGeo is, which contradicts the HAMMER median. **Ceiling: −5% realistic to −11% optimistic.**

**Bias is separate from variance.** The formula treats only the zero-mean part. MSE = b̄² + Var(ē), and averaging cannot remove a mean bias that all teachers share. That is why the HAMMER-K all-member committee is **+34.9% worse** than the best single model on |log-scale|. All seven models have positive bias, +0.103 to +0.292 (MEASURED, H001 summary.txt:28; FMC §3).

### 7.3 The U-regime committee result: the one open question on scale

Earlier drafts quoted only the HAMMER-K cell. The full H001 table (MEASURED, `research_reset/experiments/H001_historical_crossmodel/summary.txt`, in-sample, subsets selected on the same data):

| Dataset / protocol | All-member committee vs best single | Best post-hoc subset |
|---|---|---|
| HAMMER-U | −18.3% | −24.9% (triple) |
| HAMMER-K | +34.9% | −2.4% (pair) |
| DDAD-U | −2.3% | −14.0% (pair) |
| DDAD-K | +0.5% | −16.3% (pair) |

Under U, HAMMER biases have mixed signs: MoGe-2 ViT-B −0.093, ViT-L −0.007, MoGe-3 L −0.028, MoGe-3 G +0.032, UniDepthV2 +0.332 (MEASURED, H001). So the −18% comes mostly from **opposite-sign biases cancelling**, not from variance reduction. The equal-σ formula at ρ = 0.85, M = 5 gives only −6.2% (DERIVED).

Hostile check: a single dev-fitted bias offset on the best single model captures most of that cancellation. MoGe-2 ViT-B under U has SD 0.228, so after bias removal E|e| ≈ 0.8 × 0.228 ≈ 0.18, against the committee's 0.170, about 5% better (DERIVED, Gaussian approximation). The real comparison is therefore **bias-calibrated single model vs bias-calibrated combination**, out of sample. Constant bias offsets do not transfer across domains either: the S7 calibration offset gave +11.6% in-domain and −9.1% on SUN (MEASURED, §Round 1). V4-A1 gave −16.7% on KITTI-K and +115.1% on ETH3D (MEASURED, FINDINGS.md:15,21). The shifting bias, not the correlation, is the real obstacle.

Verdict: multi-teacher scale distillation moves from KILL to **UNPROVEN, F-D0-gated**. Prior that it dies: about 55% (SPEC). If it passes, the deliverable is a *distilled ensemble*: one cheap network reproducing a calibrated committee. That is a legitimate speed gain, but its accuracy is capped by the committee.

### 7.4 Zoom/crop-consistency distillation: the strongest use

Geometry: a centre crop by factor k followed by a resize to the input size is a k× focal-length change with the same principal point, up to resampling blur. The interpolation control is 0.009–0.029 (MEASURED, E020). Crop-target distillation trains f_S(crop(x)) ≈ crop(f_T(x)): the student sees the crop, and the target comes from the teacher's full-view prediction (privileged context).

What it can and cannot remove (from §2.1's decomposition, MoGe-2 ViT-L, U, k = 1.5, MEASURED, E020_AUDIT_REPORT.md:30–31):
- Zoomed-view scale error: 0.127 → 0.196 (+54%). |Δ| = 0.105 [0.085, 0.124]. Known-K |Δ| = 0.063 [0.049, 0.072].
- **Removable:** the systematic focal under-response, −(1 − β)·log k ≈ −0.07 nats. The focal response is 0.335 of the ideal 0.405, so 83%.
- **Not removable:** context fluctuation, about 0.06 nats. It survives true K in every family (MoGe-2 with K 0.063, DA3 with K 0.070). Information that exists only in the discarded periphery cannot be recovered from the crop. Fitting it means memorising noise or degrading full-view predictions.

Corrected ceiling (DERIVED): |Δ| from 0.105 to about **0.063 (−40%)**, not to 0. Zoomed-view AbsRel at k = 1.5 improves by **≤ −20%** (the known-K level), not −35%. Realistic: |Δ| falls by 0.02–0.04.

Prior art and existing evidence:
- **Distill Any Depth** (arXiv 2502.19204, He et al. 2025) already publishes local-global crop ("cross-context") distillation with multiple teachers. It is the closest prior art; this is not a novel idea. It is the only cited student that beats its teacher (DAv2-L initialised; 200K SA-1B images, 20K iterations × batch 8 on one V100). Paper-reported, scale-and-shift aligned: NYU −4.4%, KITTI −5.4%, DIODE −11%, ScanNet +2.4% worse. These are **affine-invariant** results: they improve shape, not metric scale. Its ETH3D teacher value (0.131 → 0.054) looks anomalous; exclude it from any average.
- **MetricAnything** (arXiv 2601.22054; about 20M image-depth pairs from more than 10,000 camera models; it distils a prompt-free student from a sparse-metric-prompted teacher) is a real distilled metric model, and E020 measured it (MEASURED, E020 rows "metricanything"). Against MoGe-2 ViT-L under U at k = 1.5:
  - |Δ| 0.107 vs 0.105: **not fixed**;
  - mean Δ −0.020 vs −0.054, and focal response 89% vs 83%: **systematic drift reduced**;
  - full-view AbsRel 0.126 vs 0.127 under U, and 0.123 vs 0.105 under K (worse).
  
  Caveats: it ran at about 1,800 tokens, roughly 6.7× fewer than its 1536² training resolution (DERIVED), and its teacher used sparse GT prompts, so it is privileged-information distillation, not RGB-only. It supports the thesis that **the teacher carries scale learned from metric data; it is not the source of scale.**
- The repo's own consistency losses were weak. In E013/E014, held-out pair |Δ| fell 5–11% while held-out accuracy got 2–12% worse (140 images). C4 at w = 0.5 cut zoom |Δ| by only 1.2–1.7% against a pre-registered ≥20%; an earlier "−24%" was a reporting artifact (MEASURED, cited in review of Round 6).

Reminder: if the owner's zoom complaint is a **known digital crop**, the pipeline fix (crop the full-frame prediction, or transfer its scale) gives Δ ≡ 0 by construction (§Round 2 zoom item). Distillation is only needed for unknown crops and optical zoom.

### 7.5 Verdict table

| Use of distillation | What it buys | What it cannot buy | Verdict |
|---|---|---|---|
| Initialiser for a new architecture | Teacher-level start (0–4% behind, DAv2), instead of H17-level 0.400 | Beating the teacher on scale | **KEEP** |
| Compression (ViT-L → ViT-B-class) | ViT-B U gap is 0.1403 vs 0.1216; ~70% of it is scale (DERIVED from 0.0187 raw vs 0.0056 oracle-scalar gap). Closing 30–60% gives 0.129–0.135 at about half the latency (0.37 vs 0.80 s, MacBook, MEASURED) | Unknown whether MoGe-2 ViT-B/ViT-S were already distilled; if so, headroom is smaller | **KEEP, check MoGe-2 paper first** |
| Zoom/crop consistency | Systematic focal drift, |Δ| ≤ −40%, zoomed AbsRel ≤ −20% at k = 1.5 | Context-only error (~0.06 nats) | **KEEP, strongest use** |
| Shape/boundary regulariser | Possible shape gains; boundary F1 is a measured problem (S12 Booster F1 −0.074 final) | Raw AbsRel; shape is ~1/3 of error. A 10–20% shape gain is −3.4% to −6.7% raw (SPEC) | **CONDITIONAL on F-D2** |
| Multi-teacher scale | Committee ≈ −5% (measured two-model ensemble), ceiling −11% | Shared bias, cross-domain bias shift | **UNPROVEN, F-D0-gated** |
| Constant-bias removal via student + offset | In-domain +11.6% | Transfer: SUN −9.1%, ETH3D +115% | **KILL as a general fix** |

Expected total for "distil, then improve" on raw U AbsRel: **−3% to −5% central, −10% upper** (SPEC; the upper end rests on optimistic ρ and an unmeasured shape gain).

### 7.6 Recommended recipe

1. **Distil shape, not scale.** Use scale-and-shift-invariant losses against teacher maps (a MoGe-2-class teacher for indoor shape, plus others only if F-D2 shows benefit). Take metric scale from non-teacher sources: metric GT (real or synthetic; note Hypersim and VKITTI2 are exposed, diagnostic-only datasets), K/EXIF, and the metric anchors of Rounds 4–5.
2. **Add crop-context self-distillation**: random crops k ∈ [1, 2], target = crop of the teacher's full-view prediction with log-scale shifted per the known crop. Use the full-view prediction's scale as the target, so the student learns the focal response, not the context noise.
3. **Run teachers online or cache compactly.** Dense fp16 384×512 maps are 393 KB each; 100K frames × 3 teachers = 118 GB, far above budget. At 128×170 it is 13 GB, or store 8-bit log-depth (DERIVED). Teacher compute binds harder than disk: about 22 h per teacher per 100K frames at 0.8 s per frame on the MacBook (DERIVED; DA3/Depth Pro latency not measured here).
4. **Exposure reporting.** Every local cohort is exposed to the teachers (AGENTS §10). Any "student beats teacher" claim needs a fresh grouped cohort.
5. **Storage note.** The owner-approved `.scratch` deletion (Housekeeping note) removed cached predictions, R158/R50L11 and the DA3/Depth Pro weights. F-D1/F-D2/F4 now need re-downloads (counted against the 30 GB download budget) and retraining. F-D0 uses only permanent `research_reset/` records and survives.

### 7.7 Falsifiers, in order

- **F-D0 (free, CPU, LOFO, both U and K).** Compare (i) the best single model plus a dev-fitted bias offset against (ii) a bias-corrected median or inverse-variance combination. Inputs: E020 records (no DA3 under U, whose U field is NaN) and H001 (HAMMER and DDAD only). **Kill multi-teacher scale** if (ii) beats (i) by less than 5% in at least 3 of 5 families.
- **F1b (free).** η share: per-image variance of a teacher's log-scale across E020 crop/zoom views, divided by its total log-scale error variance. An η share of 0.2 gives σ√0.8 = 0.894σ, so the scale component falls 10.6% and raw AbsRel falls about 7% (DERIVED). This bounds single-teacher denoising gain. Cross-model 1 − R² bounds only the averaging gain.
- **F4.** MetricAnything at native or high resolution, to settle whether E020 handicapped it.
- **F-D2 (boundary/shape).** Keep a teacher-shape loss only if it recovers ≥50% of the Booster F1 loss at raw ΔAbsRel ≤ +0.002 **and** beats the free control "same weights, more tokens": at R158, 1,728 → 3,600 tokens raised final Booster F1 0.4955 → 0.5705 but worsened raw AbsRel 0.221 → 0.244 (MEASURED, SESSION12_REPORT.md).
- **F3 (zoom).** Crop self-distil the MoGe-2 decoder, then rerun E020. Pass if |Δ| at k = 1.5 is < 0.085 (above the 0.063 floor) and full-view raw AbsRel worsens by no more than 2%.

### 7.8 Kills and corrections recorded this round

- KILLED: "the 0.82σ floor is MEASURED". It is DERIVED √0.68; the two-model value is 0.917σ.
- KILLED: "zoom distillation drives |Δ| to ~0 / −35% AbsRel". The ceiling is ~0.063 and ≤ −20%.
- KILLED: "students typically beat teachers by 5–37%". DAv2 students reach parity; only Distill Any Depth beats its teacher, and only on affine-invariant metrics.
- KILLED: "every teacher shares the same positive scale bias". That is true under K only; under U, signs are mixed.
- CORRECTED: the DAv1 citation (2401.10891) does not describe the V2 recipe. V2 metric models are fine-tuned on synthetic metric GT (from memory, not re-verified). The rule is "metric GT, real or synthetic, not teacher outputs".
- CORRECTED: one baseline per comparison. S7 FT_hi was dev +10.1% [4.0, 15.7] and SUN +13.1% vs calibration offset, but SUN +5.2% [2.0, 8.1] vs untouched default (SESSION7_REPORT.md:19,22,117).
- UNVERIFIED: MetricAnything Tables 5–6 figures, DA3-Metric's pseudo-label/GT split, the Fourth MDEC citation (2504.17787), and the licences (MoGe-2 MIT, Metric3D BSD-2 from memory).

**Bottom line for the owner:** distil to give any new architecture a teacher-level starting point and to enforce zoom/crop consistency. That fixes at most the ~40% systematic part of the zoom error. Ensembling teachers caps out near the already-measured −5% on scale, perhaps −11% if they are truly decorrelated, and F-D0 can test the U-regime committee for free. Beyond that, metric scale needs metric evidence the teachers do not have.

Sources: Depth Anything V2 arXiv 2406.09414; Distill Any Depth arXiv 2502.19204; MetricAnything arXiv 2601.22054; MoGe-2 arXiv 2507.02546. Repo: /Users/Shared/Code/Projects/VisualOdometry/research_reset/{FOUNDATION_MODEL_COMPARISON.md, FAILURE_MODE_ANALYSIS.md, PREVIOUS_RESEARCH_REVIEW.md, E020_AUDIT_REPORT.md, ARCHITECTURE_DECISION.md, experiments/H001_historical_crossmodel/summary.txt, architecture_v1/s7/SESSION7_REPORT.md, architecture_v1/s12/SESSION12_REPORT.md}, /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/paper/analysis/FINDINGS.md, /Users/Shared/Code/Projects/VisualOdometry/reasonedIdeas/REASONED_IDEAS.md.

*(Round 6, the literature audit, finished after Round 7 and is placed below it.)*

---

## Round 6 (2026-12-23): literature audit — proving and disproving the ideas

*Context: the owner asked us to keep going after Round 5 and to use the math in published papers to prove or disprove the ideas already in this file. Nine agents audited the papers behind Rounds 1–5. Each re-fetched the arXiv HTML, recomputed every derivation and checked the repo files cited. A hostile reviewer then re-checked each audit and the five new ideas proposed this round. This section merges the corrected results. Nothing was executed and no file other than this one changed.*

*Labels: **VERIFIED** = matches the paper or repo; **DERIVED** = our arithmetic; **UNVERIFIED / NOT FOUND** = could not be located; **SPEC** = judgement. Vocabulary (§0.3): **U** = unknown intrinsics (the model estimates focal length), **K** = true intrinsics supplied. **|Δ|** = change in log median depth when an image is centre-cropped by k and resized back (ideal 0). **β** = the model's focal response to a crop divided by the ideal log k. "Raw" = AbsRel with no GT alignment. Every number below keeps its protocol.*

*Storage caveat that applies to every test below: the owner-approved `.scratch` deletion (Housekeeping note) is confirmed. `DepthModelMax_Research/.scratch` no longer exists. So the cached predictions, R158/R50L11, and the DA3 and Depth Pro weights are gone. Any test that needs a forward pass now needs a re-download, counted against the 30 GB download budget. Tests marked "zero compute" use only the permanent `research_reset/` records: the E020 records, the s9 `external_per_image.csv`, `benchmarks/consolidated/accuracy.csv` and H001.*

### 6.0 Summary for the owner

1. **Most of the file survives the literature check. No fabricated number was found.** Every paper number that earlier rounds relied on was either VERIFIED or is listed in §6.3 as unverifiable. About a dozen derivations, mostly in the Round 5 audit drafts, had arithmetic or logic errors; §6.3 corrects them.
2. **The strongest KILL got stronger.** A network that estimates K from the image alone, followed by a warp to a standard camera (Round 2 §2.3), fails. Depth Pro's own focal head has a log-focal error of about **0.18–0.27** on consumer photos. This is DERIVED from its Table 3 δ25/δ50 values, using the asymmetric log window. The pooled break-even is about 0.06. At σ_x = 0.27, pooled AbsRel gets about 2.3× worse (+130%, DERIVED).
3. **"K is the main lever" is SUPPORTED, but with two qualifiers.**
   - The UniDepth Oracle-camera gain is backbone-dependent: +11.05 OOD δ1 on ConvNeXt-L but **+7.72 on ViT-L** (VERIFIED, Tables 5 and 9).
   - Supplying GT K instead of predicted K at test time gives about **0** on NYU and KITTI (98.4/98.3 and 98.6/98.6, VERIFIED).
   - **The deciding quantity is not measured:** the fraction of the owner's real images that carry valid, uncropped EXIF focal data. Call it P(K). If P(K) = 0, every K-gated gain is 0 (§6.4 N1).
4. **The zoom "floor" of 0.063 is model-dependent, not universal.** With true K, |Δ| at k = 1.5 is 0.063 for MoGe-2 ViT-L, 0.070 for DA3, 0.075 for MetricAnything and **0.121 for UniDepthV2** (all MEASURED, E020).
   - UniDepthV2's interpolation (blur) control under K is only 0.012–0.015.
   - On its no-upsampling subset |Δ| is *larger* (0.162).
   - So input blur does not drive the fluctuation component. Internal resizing to a fixed token count may.
5. **DIODE intrinsics: our confidence in fx = 1321 drops** from §5.2's 75–85% to **about 50–65% (SPEC)**. This is an open contradiction, not a resolution:
   - **Metric3D v2 favours ≈887.** It is camera-canonical, its depth-to-focal elasticity is 1 by construction, and DIODE is outside its training data. Under the archive's K ≈ 886.81 it has DIODE bias +0.004 (in) and −0.008 (out). Under 1321 it would need a +0.40 log family bias, larger than on any clean family.
   - **MoGe-2 favours 1321.** Under 1321 it has known-K bias −0.006. Under 887 its implied prior offset would be about −0.33.
   - **So one of the two models carries a DIODE family bias of about 0.3–0.4 log.** The plane-curvature test (§5.8, queue item 1) is still the tie-breaker. It also separates H3 (Euclidean range stored as planar z), which Metric3D cannot distinguish from the 887 hypothesis.
6. **The MAGE ruler result is now verified against our baseline.** MAGE improves average AbsRel 14.36 → 10.88 against MoGe-2 (−24.2%), and −26.0% against MoGe-3 (VERIFIED, Table 1).
   - It **regresses NYU by 21%** (6.89 → 8.36).
   - Per-image gated rulers are accepted on only 7.1% of images and give −3.0% overall. Sequence-pooled rulers are accepted on 18% and give −25.9%, but against a DA3 baseline (VERIFIED, Tables 2 and 3).
   - Pooling over a session beats per-image use. This is the best literature support for Round 3's camera-session system combined with Round 4's ruler idea.

### 6.1 Scoreboard: every Round 1–5 claim against the literature

| Claim (round, §) | Verdict | Specific evidence |
|---|---|---|
| Scale error is ≈65% of raw; shape near floor (R1 §1.1) | **SUPPORTED** | MAGE freezes geometry and trains only the scale branch, yet gets all of its −24% (VERIFIED). ZoeDepth relative→metric split: NYU 0.082 → 0.075 in-domain (VERIFIED). Repo: 0.1216 → 0.0418 oracle (MEASURED) |
| Few-family corrections do not transfer (R1 fact 2) | **SUPPORTED** (not proved) | ZoeD-NK is worse than single-domain heads on 6 of 8 unseen sets (VERIFIED). Confound: joint training vs routing. The "6.5–9× NYU→SUN" magnitude is **retracted**: DA V1's SUN reproduction (0.520) is 4.4× ZoeDepth's own 0.119, a protocol artefact |
| Known K leaves ≈75% of variance; hurts some families (R1 fact 3) | **SUPPORTED** | UniDepth GT vs predicted K ≈ 0 on NYU/KITTI. Metric3D residual known-K bias: iBims +0.092, HAMMER +0.261 log. DA3 DIODE-in −0.42 |
| MoE / scene-type router (R1 §1.3; R4 kill) | **PROVED (narrow)** | ZoeDepth learned router +32.5% / +31.6% worse than labelled (VERIFIED, Table 6). Like-for-like increment of a domain prior over a global constant: **5.5–6.2%**, not 6.5% (DERIVED) |
| "Trained router beats labelled, so the partition is latent" | **WEAKENED → SPEC** | Difference is 0.003 REL on NYU only; no seeds |
| Image-only K network + rewarp (R2 §2.3) | **KILL STRENGTHENED** | Depth Pro σ_x 0.18–0.27 with heavy tails (δ50 85.8% vs ≈93.6% Gaussian). Metric3D/UniDepth V1 OOD camera error 12–13.5% (parameter mix unspecified). VGGT KITTI focal error 11.48% mean |
| External K, gated (R2 §2.3) | **SUPPORTED, needs P(K)** | UniDepth Oracle +7.7 (ViT-L) to +11.1 δ1. E020 K: −37% scale error, −45% \|Δ\| for UniDepthV2. MoGe-2 Table B.4 U→K average Rel 15.7 → 13.6 (VERIFIED) |
| Canonicalization moves error into f̂ (R2 §2.2) | **SUPPORTED** | DA3 residual mean Δ with K (+0.020/+0.041) equals MoGe-2 + K (+0.018/+0.044). The canonical head adds nothing beyond K. Depth Pro focal error is partly *anti*-correlated with its canonical-scale bias on s9 (n = 12; suggestive only) |
| Ray-map conditioning (R2 kill) | **SUPPORTED as a zoom kill only** | UniDepthV2 has it, β = 0.37 (E020). Inside UniDepth it gives +4.4 to +5.2 δ1 (Table XI); transfer to us UNDETERMINED |
| MoGe-2 trains with relative FoV 0.5–1.0 (R2 §2.2) | **CORRECTED** | `configs/train/v2.json`: per-dataset [0.33, 1] (ScanNet++, MatrixCity, MidAir, MVS-Synth, UnrealStereo4K), [0.75, 1] (Taskonomy, KenBurns, Synthia), [0.7, 1] (Objaverse), [0.5, 1] for the rest. Crop-in only, uniform in angle (VERIFIED from code) |
| "Fix preserving context cannot go below 0.063" (R2 §2.1) | **WEAKENED** | Best measured K-regime value, not a floor. Range 0.063–0.121 by model |
| Bayes-vs-defect slope test, slope 1 vs 1/β (R2 §2.1) | **DISPROVED as a test** | Under Gaussian shrinkage f̂ = μ + β(e − μ). A noisy "defect" f̂ = c + βe has the same affine form, so both give slope τ²/(β(τ² + σ²)). The test cannot discriminate unless σ is measured independently. Replacement in §6.4 N3 |
| β as linear-Gaussian shrinkage | **WEAKENED** (not disproved) | The k = 1 sign test is inconsistent. A non-Gaussian, multi-dataset prior can give local β ≠ global shrinkage. For UniDepthV2 the toy model tilts to **defect**: its own consistency loss should have raised β to ≈0.59 (DERIVED), but β is 0.37 |
| P2 global de-shrinkage costs k = 1 accuracy +1 to +5% (R2) | **SUPPORTED, low end** | Correct cost formula MSE = β′²σ² + (1−β′)²τ² gives **+1.3%** at β′ = 0.95 and +2.6% at β′ = 1 (DERIVED). The τ and σ inputs come from S12 aggregates that were not reproduced, so they are UNVERIFIED |
| More tokens worse raw (R2 kill) | **NARROWED** | Observed on 2 OOD families at fixed weights, untested for significance. The MoGe-2 docstring says more tokens are "significantly" more accurate in-domain. "Uniform token sampling cannot explain it" is false: more evidence moves the posterior away from the prior. Keep "pin num_tokens" |
| FiLM / cross-attention with known K (R2 KEEP) | **WEAKENED** | Metric3D Table 7: CamConvs is 37–55% worse than CSTM zero-shot. One implementation only, so not proof |
| Canonicalization with known K adds nothing (R2) | **CHALLENGED** | Metric3D: without CSTM, training on mixed metric data "is unable to converge". That is a training-time label-consistency effect, not a test-time gain |
| ConvGRU / recurrent refinement for scale (R2 kill) | **SUPPORTED** | Metric3D Table XI: ≤0.013 AbsRel effect (NYU 0.114 vs 0.127) |
| "Metric3Dv2 in the ρ ≈ 0.84 cluster" (R2 l.271) | **UNVERIFIED → remove** | Metric3D is not in E020 |
| Capacity is not the bottleneck (R2 §2.5) | **SUPPORTED** | DA V2 S→G KITTI 0.078 / 0.078 / 0.074 / 0.075 (non-monotonic). Exponents 0.010 (KITTI) and 0.047 (NYU), flatter than the repo's ≈0.15 (DERIVED) |
| Self-calibrated K, 3–5% focal (R3) | **PROVED as median, DISPROVED as mean** | CalibAnyView Tab. 1, ScanNet++ N = 8–10: median 0.34–0.53° ≈ 0.6–0.95% focal at the true 86–103° vFoV. Mean 2.09–8.62° ≈ 3.7–15%. COLMAP at N = 4 is catastrophic. DroidCalib's 0 at N < 8 is a design warm-up limit |
| R3 session gain −8 to −13% | **REVISED** | −9 to −13% handheld ungated; ≈ −13 to −14% gated if tail recall is high; ≈0 for driving (DERIVED; tail fraction ASSUMED) |
| Feed-forward K (VGGT) pooled across windows | **DISPROVED** | AdaVGGT: same-frame focal correlation across windows ρ ≈ 0.91–0.97, so pooling cuts rms by ≤5% (DERIVED) |
| "VGGT/MASt3R gives K in seconds" (R3) | **WEAKENED** | VGGT 11.48% focal on KITTI (confounded by aspect ratio). MASt3R-SfM retrieval 14.3 min / 200 views; focal accuracy NOT FOUND |
| Ego-motion sequence scale (R1 #1) | **WEAKENED (indirect)** | Marsal: SfM anchors 0.093 vs Metric3Dv2 0.052 (+79%); without RANSAC, SIFT anchors collapse (0.926) |
| Literal Civic idea, per-image (R4) | **KILL stands, narrowed** | Applies to ungated category priors. MAGE gated per-image: 7.1% acceptance, −3.0% overall. **CONDITIONAL KEEP** for gated multi-ruler replacement, gain ≈ a·Δ ±35% |
| FUMET pooled rig constant (R4) | **SUPPORTED** (was "proves") | Unscaled 0.108 vs median-scaled 0.106. Residual log scale is **0.03–0.065** (RMSElog gives 0.065), not ≤0.03. "≥2,500 frames needed" is a curation filter; frames actually needed: NOT FOUND |
| MAGE rulers as training labels (R4/R5 #6) | **STRONGLY SUPPORTED, with a cost** | −24.2% vs MoGe-2, NYU +21%. Table S5: RulerDepth-100K 10.88 vs full real-metric fine-tune 12.62. The "diversity beats precision" reading remains a HYPOTHESIS. Dataset release NOT FOUND |
| Ground plane + rig height −14% (R4 §4.6C) | **REVISED to −9 to −14%** | GVDepth fused vs single cue: the implied ρ cannot be identified (0.573 on KITTI, −0.11 on Argoverse). Canonicalization is mandatory: 35.62 → 8.47. GVDepth h comes from GT depth plus a road plane fit |
| Lateral rulers give Z/f, focal passes 1:1 (R4) | **PROVED** | GVDepth Eq. 3, d ∝ f_y·h. Metric3D Eq. 1, d = Ŝ·f̂/Ŝ′ |
| Range compression in far rooms (R4 §4.6B; withdrawn R5) | **UNDETERMINED** | WildMoGe "α ≈ 0.76" is an invalid derivation (it treats object widths as distances). Bin convex-hull compression does not apply to MoGe-2, which has no bounded bins |
| Bin layout irrelevant (from AdaBins) | **CONTRADICTED** | BinsFormer Table 5: fixed uniform bins 0.130 vs SID bins 0.145; their AdaBins re-implementation 0.136 vs regression 0.130. Effects are implementation-dependent, −7% to +12%. This strengthens the conclusion that bins add no metric evidence |
| Spatial/regional scale field (R1 #6, R2 #16) | **WEAKENED** | Frozen V6 heads realised **6–12%** of oracle field headroom (shape change at oracle scale), not 17/26/8%. The FoundationGeo "50% realised" claim is rejected (non-commensurate ablation) |
| Broad FoV supervision helps (R5) | **SUPPORTED** | FoundationGeo Table 5: FGD helps on average. Fixed-focal FGD (15.3) is worse than none (15.0) (DERIVED from verified cells). Focal diversity is the active ingredient |
| "Camera-free labels destroy the focal pathway" (MetricAnything, R5) | **DISPROVED** | MetricAnything Table 6 uses K: KITTI 3.22 → 5.47 (+70%), iBims −16%, ETH3D −10%. In the repo, its K-mode \|Δ\| is 0.075 vs 0.107 under U (−30%). The pathway is attenuated and heterogeneous, not destroyed |
| SiLog λ under-weights scale in our trainers | **KILLED** | `v2/losses.py:40-43` pairs SiLog λ = 0.85 with log-L1 at weight 1. `v6/rep/losses.py` has an explicit L_metric. V3 and V5 were not checked |
| Distillation scale ceiling −5 to −11% (R7) | **CONSISTENT** | MetricAnything (a distilled model): U \|Δ\| unchanged (0.107 vs 0.105), β 0.89 vs 0.83 |
| LLM-technique translations (R1 §1.3) | **unchanged** | No paper bears on them |

### 6.2 Key verified numbers, by paper

- **MoGe-1 (2410.19115).**
  - Table 3 FoV error: average 2.91/2.21°, against UniDepth 10.1/6.74°. The protocol uses 50–100% centre crops on benchmarks with VFoV ≥ 45°. DUSt3R beats MoGe on NYU.
  - Table 4: L1-ROE 9.84 vs L2 13.5 (−27%); truncation is worth only 0.03.
- **MoGe-2 (2507.02546).**
  - Table 4, ViT-B Relp/Reld: synthetic only 12.4/21.7; raw real 9.01/**15.8**; refined real 9.20/16.5; CLS-MLP head 9.20/16.5; conv head 9.62/17.7. Raw real labels beat refined labels on metric depth.
  - Data matters more than head design by **2.5–3.4×**, not 5×.
  - Table B.4 U/K Rel: NYU 7.33/6.46, KITTI 18.1/8.64, ETH3D 10.4/10.5 (δ1 still improves with K), DIODE 17.5/16.2.
  - Implied focal-induced error (DERIVED, assuming elasticity 1): KITTI 0.159, DIODE 0.066, NYU 0.035, average ≈0.078.
  - No FoV accuracy, zoom test or token ablation is reported (NOT FOUND).
- **Depth Pro (2410.02073).** Table 14 focal δ25 60.0 → 78.2 with dedicated features; Table 3 sets DDDP 66.9/85.8 … ZOOM 69.8/91.6. The best baseline on RAISE is im2pcl (51.8/75.2), not SPEC.
  - In the repo (s9, 12 images), the focal error has mean +0.058 and RMS 0.138.
  - **U is no worse than K:** log-scale RMS 0.740 vs 0.742 without bandsaw.
- **UniDepth / V2.**
  - V1 Table 5 (ConvNeXt-L) OOD δ1: Full 57.06, Oracle 68.11, without L_con 52.89, Cartesian output 37.09.
  - V1 Table 9 (ViT-L): Full 64.45, Oracle 72.17. Without the camera-branch detach, in-domain camera error is 0.94% but OOD δ1 drops to 51.77. Better in-domain K does not give better OOD depth.
  - V2 Table VII, uncertainty-to-error correlation: 0.744 in-domain, **0.29–0.30 zero-shot**.
- **Metric3D v1/v2.** CSTM vs no-CSTM −64 to −86%, vs CamConvs −37 to −55% (Table 7, DERIVED). DIODE paper crops: nominal 45° × 60°, which is not square-pixel-consistent. In our archive (common/known), Metric3D v2 gets NYU 0.0766, DIODE-in 0.0914, DIODE-out 0.2199, iBims 0.1265 (bias +0.097), HAMMER 0.327 (+0.298).
- **DA3 (2511.10647).** f_c = 300. The ablation rows (w/ teacher NYU 0.073) are not the released configuration (0.070). In E020 with K, DA3 has \|Δ\| 0.070 [0.048, 0.088] and β_c 0.951/0.934.
- **ZoeDepth / AdaBins / BinsFormer.** Numbers as in §6.1. AdaBins Table 6 compares hybrid-regression variants only, so it isolates bin adaptivity, not bins versus regression.
- **FoundationGeo, WildMoGe, PTC-Depth, UniMetric.**
  - FoundationGeo Table 4: −4.0% / −6.5% from its spatial fields (reduced-budget ablation).
  - WildMoGe: standard benchmarks Rel 15.7 → 15.6 but δ1 76.8 → 73.4. The far-field fix costs a little in-range.
  - PTC-Depth far range: 0.182–0.271 vs 0.205–0.780.
  - UniMetric gap closure: 50.4% (nuScenes), 36.7% (FusionPortable). Its implied ρ ≈ 0.02–0.09 covers VLM height priors only; GT relative heights were used.
- **Rulers.**
  - FUMET: Table 1 0.115 → 0.106 / 0.108. Table 3 is at 832×512.
  - MfH: NYU 13.7 vs UniDepth 5.78. Generator swap +22.6%. Its iBims best competitor is Metric3D at 14.4.
  - GVDepth: Table 8 uncertainty-weighted fusion −15.2% (KITTI) and −13.3% (Waymo) vs the plain mean. Metric3D zero-shot on KITTI is 7.91; 5.41 is the resized variant.
- **Multi-view.**
  - MASt3R-SfM shared vs separate focal: ATE +6.9%.
  - VI-Depth VOID 0.103 → 0.063, in-domain.
  - Marsal NYU 16-beam 0.039, 1-beam 0.063; fixed global 0.142.
- **Scaling.**
  - DA V1 Table 9: plain unlabeled data adds nothing (0.085 → 0.085). Strong perturbation plus feature alignment gives 0.076.
  - MetricAnything Table 5 (U) average −34.2%, 73% of it from KITTI. Without KITTI −13.3%.
  - MetricAnything distance-binned error rises with distance under all four objectives.

### 6.3 Claims from earlier rounds (and Round-5 audit drafts) that were wrong or cannot be verified

**Wrong (corrected value given):**
- Depth Pro focal σ_x 0.16–0.24 → **0.18–0.27**; the symmetric log window understated it.
- "Focal is ≈3% of Depth Pro's MSE" → removing focal error removes ≈0% (−0.3% to −5%). The errors are not independent.
- UniDepthV2 "blur control 0.079 is the K-regime component" → 0.079 is the U-regime control. The K-regime values are 0.012 and 0.015.
- UniDepthV2 "consistency loss too weak (σ_n² ≈ 1.3)" → its own toy model gives σ_n² ≈ 0.15–0.37. The loss probably never reaches the focal head (unverified reasons: it acts on Z, the camera branch is detached, or zoom-out views are degenerate).
- Metric3D f_c ablation set → v1 used {500, 1000, 1500}; v2 used {250, 500, 1000, 1500, 2500}. Per-value numbers are NOT FOUND.
- DIODE split mismatch: −0.152 → **−0.114**. "+52% AbsRel" → **+33%**.
- "Archive DIODE K back-derives to ≈870–905" is circular: by code (`v2/camera.py:45`) the historical/dev DIODE path uses 886.81. The focal value actually passed (fx 886.81, fy 927.06, or their mean) is untraced, a 0.02–0.045 log uncertainty.
- Routing increment 6.5% → **5.5–6.2%**. Focal–correction slope 0.13 → **0.092** (r = 0.785, p ≈ 0.12, n = 5 with only 4 distinct cameras). "Residual after K ≲1.5%" → **≈4–7%, almost all KITTI rig bias (−0.080)**.
- FUMET residual ≤0.03 → **0.03–0.065**. The N2 rig-constant gain −36% → **−12 to −36%**.
- GVDepth fused-cue ρ ≈ 0.58 → unidentifiable (0.573 or −0.11).
- Frozen field heads realising "17/26/8%" → **10/12/6%**. "≤1.4–2% raw bound" → an achieved lower bound, not a bound.
- WildMoGe α ≈ 0.76 → invalid. The "−0.47 log upper bound" → a lower bound under all-underestimation; no bound with mixed signs.
- WildMoGe N5-2: regress log GT on log D̂ (GT on prediction) to set any deployable γ. Use pred-on-GT only to diagnose.
- ScanNet++ vFoV "60°" → 86–103°. Stanford "≈13% focal" → withdrawn.
- "The 5c shrink anchor breaks even at σ_a = 0.17" → a correctly specified posterior is never worse than the prior. The real risks are misspecification and anchor bias.
- MetricAnything student "1536² protocol" → 840×840. "Barely uses K" → offsetting per-dataset effects (KITTI +70%).
- K-reliability gate value at c = 0.90 → 6.3%, not 6.0%.
- Booster K-hurts condition → |ā| > (φ̄² + Var φ)/(2|φ̄|), threshold 0.186 vs ā 0.202. K hurts only marginally.
- The R6-1 inputs φ̄ = 0.28, ā = 0.202, τ = 0.25 and σ_n = 0.116 are **NOT FOUND** in this file, the E020 report or the S12 report, and Booster U/K came from R158, not MoGe-2 (l.1338). Every Booster and shrinkage number built on them is UNVERIFIED.

**Unverifiable (do not cite as fact):**
- MoGe "Eq. 10 focal closed form", and the MoGe-2 scale-loss equation number.
- DroidCalib "49/41/25% lower" — drop it.
- BinsFormer Table 5 backbone "Swin-T".
- DA V2 "max_depth 80 outdoor"; only the `dpt.py` default of 20 is VERIFIED.
- MetricAnything "ECCV 2026".
- PTC-Depth's "11 DOF" χ² gate (probably a typo for 1).
- The 1.334/2.065/… log-focal values.
- "Zero-parallax, rotation-only" on Stanford2D3D.
- The Metric3D paper ETH3D 0.357 (VERIFIED by one auditor from v2 Table III; another could not re-locate it). Treat the 0.117 archive vs 0.357 paper gap as an **unresolved protocol discrepancy**. Do not use Metric3D ETH3D numbers in any ranking until it is resolved.

**Misattributions:**
- Marsal "SfM without RANSAC 0.926" is **SIFT** only. OmniGlue without RANSAC is 0.107.
- AdaVGGT's median 2.31% is the same frame's change across overlapping windows, not a frame-to-frame change.
- MAGE "2.3M clips / 461K frames" should read "candidate videos and multi-view images / labelled examples".
- The Depth Pro audit's "weights still local, no download needed" is **superseded** by the `.scratch` deletion.

### 6.4 New ideas that survived review

- **N1. Measure P(K) (zero compute; highest value per minute).**
  - Read EXIF on any owner-supplied sample of target images. Record the fraction with a focal tag, a known sensor or 35 mm equivalent, and no crop. Phone EXIF is off by exactly log c under an unknown crop (l.1163).
  - Expected gain of every K-gated idea = P(K) × gain_K. Add a P(K) column to the ranked table.
  - Kill rule for prioritising K work over U-mode work: P(K) < 0.5.
- **N2. Resolve the MoGe-2 vs Metric3D DIODE conflict** (zero compute, then the curvature test).
  - First trace the focal value the archive adapter actually passed to Metric3D.
  - Then run the plane-curvature sweep on DIODE GT (§5.8 item 1). Check first whether the cached GT survived the cleanup.
  - Report per-model DIODE family bias as a range over K ∈ [887, 978] and at 1321. Whichever model ends up with the ≈0.35 log bias is the one whose DIODE numbers are untrustworthy.
- **N3. Bayes-consistency test, replacing the slope test.**
  - From the k = 1 E020 records, compute three quantities: β₁ = 1 − MSE/Var(log f), β₂ = Var(log f̂)/Var(log f), and β₃ = the slope of log f̂ on log f.
  - A Gaussian Bayes estimator makes all three equal. Disagreement means not Bayes, whatever β_zoom says.
  - Second check: per-crop focal error variance should equal (1 − β)τ², using τ from the family's actual training r_min.
  - Run it with and without DIODE.
- **N4. Pin num_tokens in every comparison**, and keep the 1200-token probe at ≤30% (a two-point extrapolation that the docstring contradicts).
- **N5. Metric3D v2 in E020** (≈382 forwards, excluding DIODE). CSTM_image is exactly the constant-rad/px transform, so this is a free P5 analogue.
  - |Δ| ≈ 0.06–0.07 means context loss.
  - |Δ| < 0.04 means MoGe-2's K-path under-response.
  - Needs a Metric3D download.
- **N6. Session-pooled rulers (merges Round 3 with Round 4 MAGE).** Pool gated rulers over a sequence before the acceptance gate. This has the best literature support for raising availability a in the a·Δ ceiling (18% vs 7.1%). Count one effective ruler per shared size source (MAGE B.5).
- **N7. Uncertainty-weighted fusion of the height and focal cues for driving** (GVDepth analogue −13 to −15% vs the plain mean). Gate it on a dev Spearman(σ̂, |error|) ≥ 0.2.
- **N8. Scale-head-only refit on the R158 data mixture (R6-5), ≈40%.**
  - Merge with WiSE-FT, using S7's CLS-refit result as the prior: it beat cal by +5.5% on dev and +7.0% on SUN, recovering 30–54% of FT_hi's gain.
  - Pass bar: beat the untouched model on Booster final, not "≥50% recovery".
  - R158 must be retrained, since its checkpoints were deleted.
- **N9. Checkpoint triple plus K-mode |Δ|.** For every candidate, report the U→K delta, β and |Δ| at k = 1.5 under both U and K. MetricAnything's U-mode |Δ| hid a −30% K-mode gain.
- **N10. Focal-diversity pre-registration rule (R6-4, qualitative).** The SD(log f) of any fine-tune manifest must be at least the pretraining value. Get wider views by cropping in from wide-FoV sources, never by padding: MoGe-2 is crop-in only, so padded zoom-out is out of distribution. The 0.25 threshold is dropped as circular.
- **N11. Log-focal loss for any focal head we train.** d log f/dθ = −1/sin θ, so an L2 loss on FoV under-weights telephoto by 2.75× at 20° vs 70° (DERIVED). The pooled effect on wide-FoV families is ≈0.
- **N12. Cheap stop-tests, kept.**
  - MoGe-2 + MetricAnything ensemble: 1.3–3.8% expected; also report a bias-corrected weighted version.
  - Range-slope discriminator using Theil–Sen with scene resampling.
  - WildMoGe-style γ sign-consistency check (kill if < 75%).
  - Depth Pro matched-response test, 15–20% to beat 0.063; it now needs a weight re-download.

### 6.5 Updated ranked table (Rounds 1–6; gains DERIVED/SPEC unless marked; P(K) = unmeasured deployment availability of valid K)

| # | Idea | Expected gain | Confidence | Cheapest falsifier |
|---|---|---|---|---|
| 0 | **Measure P(K)** on owner images (N1) | 0; sets the value of #2–#4 | high informative | EXIF read |
| 1 | Label/protocol audit: DIODE curvature + Metric3D/MoGe-2 conflict (N2); Middlebury F1/F2; Metric3D ETH3D protocol | decides which biases are real | high informative | plane-curvature sweep |
| 2 | External K (EXIF / app-owned crop), gated per family | −16% geo5 if exact (MEASURED, conditional on DIODE = 1321); realistic −5 to −10% × P(K) | medium | focal-noise injection curve |
| 3 | Self-calibrated K + session pooling (R3) | −9 to −13% handheld ungated, ≈ −13 to −14% gated, ≈0 driving, 0 stills | medium | E-ρ; gate tail recall |
| 4 | Rulers as training labels (MAGE), per-domain non-regression gate | MAGE −24% vs MoGe-2 in paper; our transfer prior U −9%, K −15% central | ≈35% | repo-protocol reproduction; NYU gate |
| 5 | Rig height + plane fit, driving (+ N7 fusion) | −9 to −14% beyond a per-rig constant | ≈55% | AV2/Boreas SD(log h*) > 0.05 |
| 6 | Session-pooled gated rulers (N6) | −3 to −10% on sequences (UniMetric-derived) | ≈30% | acceptance < 10% on dev sequences |
| 7 | Ego-motion sequence scale | −10 to −20% on posed frames | ≈0.35 | σ_eff ≥ 0.077 |
| 8 | Merged E020 analysis + N3 Bayes-consistency test | zoom \|Δ\| −15 to −35%, ceiling −40% (MoGe-2 only) | high informative | three β estimates disagree |
| 9 | Metric3D v2 in E020 (N5) | diagnostic | high informative | needs a download |
| 10 | Selective prediction | −10 to −15% mean \|e\| at 80% coverage | ≈50% | flat LOFO risk–coverage curve |
| 11 | Crop self-distillation (R7) | \|Δ\| −0.02 to −0.04 | ≈45% | F3 threshold 0.085 |
| 12 | Scale-head refit + WiSE-FT (N8) | F1 recovery; raw ±3% | ≈40% | beats untouched on Booster final |
| 13 | FGD-style focal-diverse fine-tune | −4% average, 0% DDAD (paper prior) | ≈30% | GPU required |
| 14 | Metric reporting protocol + checkpoint triple (N9) | 0; prevents sign flips | high | — |
| 15 | Indoor K floor + ceiling priors | −1 to −6% geo5-K | ≈30% | availability < 30% |
| 16 | Zoom-Δ verifier | 1.5–3% | 20–30% | within-family \|r\| < 0.2 |
| 17 | Cheap ensemble / range-slope / γ checks (N12) | 1–4% | ≈25% | ρ > 0.9 or CI includes 0 |

Removed from the Round 5 table: none. Re-sized: #2 (× P(K)), #3, #5, #6, #11. The spatial field stays demoted (6–12% realisation).

### 6.6 Kills this round (one line each)

- **R6-1 partial-K blending:** 99% of its Booster "gain" is ā·φ̄ mean cancellation; the centred covariance gain is 0.00035. Keep only the within-family partial correlation as a diagnostic.
- **R6-2 required consistency weight:** α weights a loss, it is not a prior variance. K-mode 0.063 caps any β-only fix. MetricAnything has β 0.89 > 0.83 with the same \|Δ\| (0.107 vs 0.105).
- **R6-3 narrow DIODE intervals from Metric3D:** n = 3 prior, predictive interval ≈ [690, 1200]. Excluding 1321 depends on dropping HAMMER (p ≈ 0.03 vs 0.11). Only the qualitative conflict survives (N2).
- **K-reliability detector from MoGe-2/MetricAnything disagreement:** SNR ≈ 0.13, AUROC ≈ 0.54 (DERIVED).
- **Uncertainty map as a fusion weight (UniDepthV2):** zero-shot correlation 0.29–0.30 is already at the kill threshold.
- **Pooling feed-forward focal (VGGT) across windows:** ρ 0.91–0.97.
- **Canonical f/300 head for MoGe-2 + K:** DA3 and MoGe-2 have identical K residuals; MoGe-2 has lower \|Δ\|.
- **Depth Pro response-difference coupling loss:** targets only the systematic component; ≈25% for 0 to −20%. **WEAKEN**, not run.
- **Two-model focal fusion and focal-confidence gating:** the biases come from unmatched cohorts; P(\|e\| < 0.06) ≈ 0.18–0.24.
- **"Model-agnostic 0.063 zoom floor":** UniDepthV2 + K is 0.121.
- **Blur as the driver of context fluctuation:** the K-regime blur control is 0.012–0.015 and the no-upsampling subset is worse.
- **Bins (adaptive, Chamfer, SID, scene query) as a scale lever:** implementation-dependent ±7–12% in-domain, no metric information.
- **"Trained router finds a latent partition":** a 0.003 difference.
- **MfH (diffusion-inpainted humans) at inference:** 32 diffusion calls, ≈2× worse than MoGe-2 on NYU (not protocol-matched).
- **Session de-shrinkage of the output (DA-family N1):** ≈15–20%, dominated by a per-rig constant, and w may be a domain offset.
- **SiLog λ as a repo defect:** paired with a direct log-L1/metric term in V2 and V6.
- **"Raw unlabeled data scales metric depth":** DA V1 Table 9 gives 0.085 → 0.085 without perturbation and alignment tricks.

### 6.7 Corrections to earlier sections (for whoever next edits Rounds 1–5)

1. §2.1: change "cannot get below about 0.063" to "best measured K-regime value; 0.063–0.121 by model". Replace the slope-1-vs-1/β test with §6.4 N3.
2. §2.2: replace "relative FoV 0.5–1.0" with the per-dataset ranges, crop-in only. Remove "Metric3Dv2 in the ρ ≈ 0.84 cluster" (l.271).
3. §2.3: GeoCalib σ_x 0.13–0.15 stays. Add Depth Pro 0.18–0.27 as further support for the KILL.
4. §0.5 and §4.0 item 3: MAGE −24.2% is **vs MoGe-2 (VERIFIED)**, with NYU +21%. Video pooling gives −25.9% at 18% acceptance, against DA3.
5. §4.0 item 3 and l.1114: FUMET is "supports", not "proves". The 2,500 frames are a curation filter; the residual is 0.03–0.065.
6. §4.6C / §4.7 #4: rig-height gain −9 to −14%.
7. §5.2: lower the DIODE 1321 confidence to ≈50–65% (SPEC) and add the Metric3D counter-evidence. The cohort results stay conditional.
8. §5.5 #2 and the Round 5 summary item 7: multiply every K-gated gain by P(K). Report U and K gains in separate columns. AGENTS §6 forbids mixing protocols.
9. R7 §7.4: add MetricAnything K-mode \|Δ\| 0.075 (−30% vs its U value). Its pathway is attenuated, not absent.
10. Everywhere: the Booster a/φ decomposition inputs are UNVERIFIED (NOT FOUND in repo records) until recomputed from the S12 CSVs.

Sources (papers): arXiv 2410.19115, 2507.02546, 2410.02073, 2403.18913, 2502.20110, 2307.10984, 2404.15506, 2401.10891, 2406.09414, 2511.10647, 2302.12288, 2011.14141, 2204.00987, 2607.11588, 2606.02379, 2604.01791, 2610.16945, 2312.04530, 2412.06080, 2612.17342, 2503.11651, 2612.03732, 2605.14615, 2312.14132, 2409.19152, 2303.12134, 2412.14103, 2601.22054, 2409.18124; MfH PMC12922624; MoGe `configs/train/v2.json`.

Repo evidence:
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/E020_AUDIT_REPORT.md`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/experiments/E020_camera_consistency/summary.txt`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s9/results/external_per_image.csv`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/SESSION12_REPORT.md`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s7/SESSION7_REPORT.md`
- `/Users/Shared/Code/Projects/VisualOdometry/research_reset/FOUNDATION_MODEL_COMPARISON.md`
- `/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/benchmarks/consolidated/accuracy.csv`
- `/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json`
- `/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v6_development_20261216/src/report_template.md`
- `/Users/Shared/Code/Projects/VisualOdometry/depthModelMax/v2/camera.py` (l.45)
- `/Users/Shared/Code/Projects/VisualOdometry/depthModelMax/v2/losses.py`
- `/Users/Shared/Code/Projects/VisualOdometry/depthModelMax/v6/rep/losses.py`

---

---

## Round 8 (2026-12-23): triage of the owner's 200-technique list

*Context: the owner pasted a list of 200 general deep-learning techniques from a friend or a web list. They asked which ones are worth keeping or handing to agents. The main session triaged the list against the error budget (§0, §1.1):*
- *global scale is about 65% of raw error (1 − 0.0418/0.1216, MEASURED);*
- *shape is near its floor;*
- *zoom |Δ| is 0.105 at k = 1.5, of which about 0.06 is an irreducible context part;*
- *boundary F1 regressed in S11 and S12;*
- *errors are shared across models.*

*Eight lenses were shortlisted, drafted, and each was checked by a hostile read-only review. Nothing was executed, trained, downloaded or edited this round. Labels: MEASURED = repo path or verified paper; DERIVED = arithmetic on measured values; SPEC = assumption.*

*Storage reminder (Housekeeping note): `.scratch` was deleted, so the MoGe-2 weights, the R50/R158/R50L11 checkpoints, the CLS caches and the cached predictions are gone. Every arm below that needs weights must re-download them, and that counts against the **cumulative** download budget. The remaining budget is unknown until the ledger is checked; deleting files does not reset downloaded bytes.*

### 8.1 Triage of the 200 items

| Bucket | Items | Reason |
|---|---|---|
| **Discarded: efficiency/deployment only** | 1–9, 12–13, 18–21, 26–29, 39–61, 73–90, 119, 123–126, 164–167, 175, 181–184, 196 | They change speed or memory, not the scale-error bottleneck. Revisit only if there is a deployment-speed goal (compression is already covered as R7 §7.5 "ViT-L → ViT-B"). |
| **Discarded: not applicable to single-image dense metric regression** | 94 | Segmentation losses. |
| | 113–116 | Mixup, CutMix, Mosaic and copy-paste break the geometric consistency of depth labels: one image ends up with incompatible scales and cameras. |
| | 168–172, 174 | Cost/correlation volumes and recurrent matching need several views at inference (out of scope, AGENTS §2). |
| | 142–144 | Rotation equivariance; the scenes are gravity-aligned. The main-session list also put these in the efficiency bucket. Either reason is enough. |
| **Already covered in earlier rounds** | 10–11, 14–17 | Decoder and boundary structures (R2 §2.5–2.6). |
| | 22, 147 | Camera cross-attention / conditioning (R2 §2.2–2.3). |
| | 23–25 | MoE / routing: killed in R1 and R2. |
| | 62–67, 131–132 | Distillation and pseudo-labels (R7). |
| | 68–70, 117–118 | Consistency, TTA, multi-crop: killed or diagnostic only (R1/R2/R4). |
| | 91–93 | Hard-example mining: killed in R1. |
| | 104–107, 187–190 | SSL / foundation / VLM: add no new scale information. VLM killed in R4. |
| | 120–121, 170–172 | Iterative / recurrent refinement: killed for scale in R2. |
| | 140–141 | Equivariance (R2). |
| | 150–154 | Scale heads, log depth, inverse depth: already in MoGe-2. |
| | 156–158 | Planes, vanishing points (R4). |
| | 194–195, 197 | Uncertainty, calibration, ensembling (R2/R4/R7). |
| | 127 | Dynamic resolution: token count shifts scale (R1 bandit killed). |
| **Shortlisted (8 lenses, §8.2)** | 160–163, 176–177, 102, 173 | Training-only metric supervision. |
| | 133, 134, 191–193 | Data engine. |
| | 108–110, 148–149 | Synthetic data, camera randomisation, FoV augmentation. |
| | 30–36, 145–146 | Positional encoding, anti-aliasing. |
| | — | Weight averaging (EMA, SWA, soups) and SAM. Item numbers were not recorded. |
| | 122, 185–186, 191 | Diffusion / generative features. 191 is in two lenses. |
| | — | Boundary, frequency, normal and multi-task losses. Item numbers were not recorded. |
| | 135–139, 97–99 | Domain invariance; robust / heteroscedastic losses. |
| **Not recorded in any bucket** | 37–38, 71–72, 95–96, 100–101, 103, 111–112, 128–130, 155, 159, 178–180, 198–200 | Some of these are probably the averaging/SAM and boundary-loss items whose numbers were not logged. The rest are **untriaged**. Do not treat them as reviewed. |

### 8.2 Lens findings after hostile review

**L1. Training-only metric supervision (160–163, 176–177, 102, 173).**
- Every local fine-tune (S7, S11, S12) trained only on families already in MoGe-2's corpus (`s12/DATA_PLAN.md`, exposure section; S7 used ARKitScenes + AV2).
  - The repo therefore has **no measurement of adding a fresh metric family**.
  - The "−3 to −6% per 1–4 fresh LiDAR families" row is SPEC, not DERIVED.
  - The measured transfer can only come from the decoder, resolution or local adaptation, because the family count never changed.
- S7 numbers are CONFIRMED (`s7/SESSION7_REPORT.md:74–118`):
  - FT_hi@3600 vs L3600: dev +20.5% [16.9, 24.3], SUN +5.2% [2.0, 8.1].
  - CLS-only refit: SUN +1.5%, i.e. worse.
  - A calibration constant fitted in-family was −9.1% [−17.7, −0.8] on SUN, i.e. worse.
- **Correction: the S12 figure ".0495 vs .06685" is the dev composite, not raw AbsRel.** The composite is half raw, half median-log-aligned, plus a missing-pixel penalty (`SESSION12_REPORT.md:18`).
  - SPECTRA −6.35% is descriptive only: two correlated route blocks, one city, one rig.
  - R158 is a single seed, selected as best of 4.
- "Boundary F1 holds only with the full objective" is UNSUPPORTED as a causal claim: S7 omitted `normal_map` and still kept F1.
- The ρ ≈ 0.84 figure is a HAMMER-only median. The unlike pair is 0.68–0.72.
- Stereo labels:
  - Per-rig baseline scatter averages out unless the *mean* baseline is off, or rig identity correlates with image content.
  - **Missed bias (DERIVED):** Jensen bias from disparity noise, E[log Z] − log Z ≈ +½(σ_Z/Z)². That is ≈ +0.05 log for VR180 at 20 m, +0.003 at 5 m, and +0.002 for a driving rig at 50 m.
  - Far-range VR180 labels therefore fail |b̄| ≤ 0.02 even with a perfect baseline. They need a cap at about 8 m or inverse-variance weighting.
- Zoom is not addressable by metric labels. The non-context part (≈0.045) is a crop-consistency target (R7 §7.4).

**L2. Data engine (133, 134, 191–193).** Downgraded to **PARK**.
- The "coverage beats count" contrast (R130 → R158) is confounded:
  - R158 adds 28 groups but 140 frames, and Taskonomy is the only multi-view-per-group stream (`training_coverage.json`).
  - The raw gain at step 384 is −15.5% raw and +2.4% aligned. That is scale only.
  - **Two of 8 dev frames carry −0.0860 of the −0.0854 summed gain**, and 3 of 8 got worse.
  - The ARKit gain appears at step 64 with the encoder frozen, on frames inside ARKit's existing FoV and depth strata.
  - This reads as batch-composition drift of the scale head, not coverage repair (DERIVED).
- The L0 falsifier cannot run: `per_image.csv` has no R130/S164 rows, no ARKit/AV2 rows and no FoV or GT-median columns.
- The L2 pass rule is badly underpowered. Detecting 3% needs n ≈ (2.8·0.021/0.0017)² ≈ 1,200 independent frames (DERIVED).
- GT-scored mining enriches for **label error**: Taskonomy meshes, sparse AV2 LiDAR, suspect Middlebury far labels.
- Expected gain −0 to −3% raw (SPEC).
- KILL uncertainty/disagreement-driven active learning, and KILL diffusion-generated data for scale.

**L3. Synthetic data, camera randomisation, FoV augmentation (108–110, 148–149).**
- FoV augmentation is already in the base config and in every S11/S12 arm (`upstream_moge2_train_v2.json`; `s11/data.py:162–190`).
- Hypersim and TartanAir are already in MoGe-2's own training set (`DATA_METHODOLOGY.md:35`).
- Against the clean control R130, adding Hypersim + TartanAir (S164) costs ARKit raw **+13–23%, not +78%**. The +78% figure compares against R158 and is confounded with Taskonomy's benefit.
- The label-convention hypothesis is demoted: Hypersim range → planar was validated 6/6 (`DATASET_READINESS.md`). Dose/diversity (SPEC) is the leading suspect.
- "Under-response is Bayes-optimal" contradicts R5 (`D002 focal_shrinkage.json`: r² 0.899 > β 0.833, leaning towards over-shrinkage). Cite the 0.063 known-K floor instead.
- Verdicts:
  - 148–149: KILL.
  - 108–110 as a zoom fix: KILL, with a softer reason (the cross-architecture β is not a controlled comparison).
  - Synthetic metric supervision: WEAKEN.
  - Synthetic shape/edge-only supervision: WEAKEN. Run only after WiSE-FT, with R130 and WiSE-FT as controls.

**L4. Positional encoding / anti-aliasing (30–36, 145–146).** KILL survives, with corrections.
- PE and UV inputs are identical across a full view and an aspect-preserving zoom (code-verified, `v2.py:179–207`). Integer rounding can change the grid by one token.
- The systematic −0.070 (DERIVED; the U−K gap is −0.072, MEASURED) is a focal-information deficit. UniDepthV2 (β 0.37, |Δ| 0.218) is a measured failure of camera-aware encoding.
- **Correction:** DA3's f/300 is a **post-hoc output multiplication** (`foundation_adapters.py:101,143–144`), not internal conditioning. No measured arm feeds K into the tokens, so "ray PE under K" is **untested, not refuted**.
- Resize anti-aliasing: the ceiling is 0.009 on 0.105. Removing it in quadrature gives −0.0004 (the draft had the sign wrong). The no-upsample subset is all DIODE/ETH3D, so stratification by family is mandatory.
- Patchify-phase aliasing (BlurPool/polyphase) is **downgraded, not killed**:
  - H19/H30 show early-patch perturbations move log scale by 0.12–0.19, and H57 found 0.086 drift under raster stretches (`research_pmcn/continuation/PROGRESS.md`).
  - Plausible effect 0.01–0.03 on |Δ| (SPEC).
  - Blocked: it needs backbone retraining and a weight re-download.

**L5. Weight averaging (EMA, SWA, soups) and SAM.**
- There is no EMA in any local fine-tune, while upstream uses 0.999 (`train_moge12.py:146–148`). The seed-ensemble bound reproduces (fix the SD to ddof = 1: 0.0060 / 0.0050 / 0.0018). Ensembling removes ≤ 0.1% of SUN scale error.
  - The bound holds for the S7 frozen-encoder cosine regime only. S11/S12 at batch 1 are noisier: MPS nondeterminism alone gives a 1.2% score gap.
- **Correction:** the SUN gain is about half shift and half dispersion (per-image signed log −0.0375 → −0.0197). It is not "dispersion only".
- **Default EMA 0.999 over 384 steps would destroy most of the gain:**
  - α_eff ≈ 0.17 (linear trajectory), at most 0.32.
  - Dev |log scale| would be 0.077–0.083 against 0.052 (DERIVED).
  - d = 0.99 still lags (α ≈ 0.75).
  - Use windowed EMA or SWA started after the plateau or LR decay.
- Per-module WiSE-FT (scale at α = 1, trunk at α ≈ 0.3–0.5) is **not separable**:
  - late encoder changes move CLS scale (`SESSION11_REPORT.md:100`);
  - the raw gain lives in the z+t readout (`s10/FINAL_REPORT.md:86`).
  - Downgrade to SPEC, P < 0.5.
- It must beat the free "more tokens" control. α must be selected on dev, not on Booster confirmation (AGENTS §10).
- SAM: PARK (about 2× cost; it cannot remove shared bias).
- Citation fixes: WiSE-FT reports +4–6 pp (ImageNet shifts) and 2–23 pp on six other shifts. SWAD's +1.6% is against prior DG state of the art, not against ERM.

**L6. Diffusion / generative features (122, 185–186, 191).**
- No diffusion model has ever run in this repo (grep).
- 122 (Marigold, Lotus, GeoWizard as a scale source): KILL. They are affine-invariant.
- 191 (diffusion-feature probes, DMD, MetricGold): KILL as a new scale source, because their scale comes from metric labels.
  - Citation fix: S9 ridge probes tested the spatial residual field, not global scale. Cite `INVESTIGATION_REPORT.md:17` instead (learned global corrections: corr −0.06 / −0.10).
- **Correction to the MfH math (185–186):**
  - σ_c is an RMS (it includes bias), so the comparison must be against RMS_n, not SD_n.
  - Break-even ρ* = 0.41 / 0.73 / 0.44 / 0.63 (NYU / KITTI / ETH3D / DIODE-in).
  - Ceiling at ρ = 0 is −8% to −19%, not −5% (DERIVED).
  - MfH takes K as input, so its published numbers are K-mode. Against MoGe-2 under K it is 2.4× worse on NYU, and its U-regime σ_c is unmeasured.
  - Verdict moves from KILL to **PARK, lowest priority**. Costs dominate: 32 diffusion calls per image, the SMPL licence (needs owner registration), 8–10 GB, and an unknown remaining download budget.
  - Gate on cov(e_c, e_n) < RMS_n², not on a guessed ρ.
- Marigold/Lotus as a boundary source: PARK. The edge arm must reach F1 ≥ 0.55 at raw Δ ≤ +0.002. Note that untouched MoGe-2 F1 is 0.5699, so 3,600 tokens recovers about 100% of F1 but at +0.023 raw.

**L7. Boundary, frequency, normal and multi-task losses.**
- **Correction:** the upstream `edge_loss` (weight 1.0) is already a scale-invariant gradient-direction matching term on valid jump pairs (`losses.py:320`). "Gradient matching on real labels" is therefore a near-duplicate.
- Label B has no patch_64.
- `normal_map_loss` acts on the normal head and reaches the point map only through the shared neck.
- S11 bundle shares corrected to 26% / 44% of a 0.061 gap.
- Edge statistics (MEASURED, `s12/analysis/results/edges.csv`):
  - The final-split regression is broad: R158 worse in 12/13 scenes, r ≈ −0.07 with transparent-pixel share.
  - In F1 terms precision is about **50%** of the gap. The confirmation split is **recall-driven** (0.353 → 0.174).
- Depth Pro 1C → 1D (arXiv 2410.02073) is the key datum and was misread. Adding gradient loss on real data **lowered** Hypersim F1 by 0.051 and raised AbsRel 0.235 → 0.424. This is a negative prior.
- Prior repo null result: E006 used a signed log-jump edge loss on ARKit and gave "no witness F1 change" (`extended/RESEARCH_JOURNAL.md:38–39`).
- Verdicts:
  - Laplacian pyramid, extra normal consistency, deep supervision, gradient matching on real labels: KILL.
  - Self-distilled edge anchor L_anc: KEEP, P ≈ 30% (down from 45%). It must beat §1.2 #2 (scale from 1,728 tokens, shape from 3,600 tokens) and WiSE-FT.
  - Cheapest in-recipe probe: raise edge_loss weight 1.0 → 3.0.

**L8. Domain invariance (135–139) and robust / heteroscedastic losses (97–99).**
- Zhao et al. is a binary 0-1 theorem; replace it with a W1 argument.
  - Full invariance forces mean |log error| ≥ 0.9 nats on a 50/50 indoor/outdoor mix. That is an AbsRel of 0.59 (under) to 1.46 (over), i.e. **+400% to +1100%** against 0.12, not "+100%" (DERIVED).
  - The KILL holds. Practical DANN never reaches full invariance, so this is a limit, not a forecast.
- The "−1 to −4% ceiling" is a heuristic, not a bound: spurious cues can sit in within-family variance.
- Missed prior attempts:
  - V6 S4 family-centred T3o: LOFO −3.9%, equal to a constant at −3.8% (`PREVIOUS_RESEARCH_REVIEW.md:45`).
  - Dataset identity is decodable at 0.98 balanced accuracy (`PREVIOUS_RESEARCH_REVIEW.md:47`). The probe step of F-DI1 is already measured.
- S7's "−9.1% SUN" was a *global* calibration offset, not learned family priors. On SUN, weighting damped a failing DMC cross-entropy head by +12.5% [2.3, 21.6], which is mild OOD support for weighting.
- Verdicts:
  - 97: KILL.
  - 98: KEEP as hygiene, 0 to −1% on clean data. Gate it on the DIODE focal audit (fx conflict 0.399, unresolved). Do not treat DIODE-in as an outlier yet.
  - 99: KILL for accuracy; KEEP for uncertainty output with β-NLL.
  - 135: WEAKEN (strengthened by T3o).
  - 136: KILL.
  - 137: PARK.
  - 138: KILL; conditional variant PARK.
  - 139: add-on, 0 to −2% (SPEC).
- LEACE (F-DI1) removes only k − 1 = 4 linear directions and cannot stop a nonlinear MLP. Demote it to "only if a fine-tune is authorised anyway".

### 8.3 Verdict table (shortlisted items)

| Items | Technique | Verdict | Expected gain, raw U AbsRel (SPEC unless marked) | Zoom |
|---|---|---|---|---|
| 160–163 | Fine-tune on fresh metric (LiDAR) families | WEAKEN | **unknown, never measured** | 0 |
| — | CLS-only scale refit | WEAKEN, near-KILL out of family | SUN +1.5% (MEASURED, worse) | 0 |
| 176–177, 173 | Stereo / VR180 / Stereo4D labels | WEAKEN; conditional on a mean-baseline check and a range cap of about 8 m | unknown | 0 |
| 102 | Temporal consistency without metric pose | KILL for scale | 0 | 0 |
| — | Metric ego-motion loss (PackNet-style) | WEAKEN, in-domain only | unknown | 0 |
| — | LiDAR as the MAGE bias-calibration set | **KEEP**, strongest use of L1 | ties to §6.5 #4 | 0 |
| 133–134, 192–193 | Data engine / coverage mining | PARK | −0 to −3% | ≈0 |
| — | Uncertainty / disagreement active learning | KILL | — | — |
| 191 | Diffusion-generated data / features for scale | KILL | — | — |
| 148–149 | Perspective-correct FoV augmentation | KILL (already in base) | 0 | 0 |
| 108–110 | Wide-K camera randomisation as a zoom fix | KILL | 0 | ≈0 |
| — | Synthetic metric supervision | WEAKEN | +13–23% indoor vs R130 (MEASURED, n = 4, 1 seed; worse) | — |
| — | Synthetic shape/edge-only supervision | WEAKEN; after WiSE-FT | F1 unknown | 0 |
| 30–36 | RoPE / relative / sin-cos / ray PE under U | KILL | 0 | 0 ± 0.01 |
| — | Ray PE under K | UNTESTED (DA3 is not a counterexample) | ≈0 prior | — |
| 145–146 | Resize anti-aliasing | KILL | 0 | ≤ 0.009 ceiling |
| 145–146 | Patchify-phase anti-aliasing (BlurPool/polyphase) | DEFERRED, unrefuted | 0 | 0.01–0.03 plausible |
| — | Default EMA 0.999 | KILL as configured (DERIVED: +47–59% scale error) | — | — |
| — | Windowed EMA/SWA, snapshots as instrumentation | KEEP (free, about 2.9 GB temporary) | ≤ 1.3% | 0 |
| — | Per-module WiSE-FT for F1 | DOWNGRADE, P < 0.5 | F1 +0.02–0.045; raw unknown | 0 |
| — | SAM | PARK | ≈0 | 0 |
| 122 | Marigold / Lotus / GeoWizard as scale | KILL | — | — |
| 185–186 | MfH generator scale prior | PARK, lowest priority | ceiling −8 to −19% at ρ = 0 (DERIVED); realistic unknown | ≈0 |
| — | Gradient matching on real labels; Laplacian pyramid; extra normals; deep supervision | KILL | — | — |
| — | Self-distilled edge anchor L_anc | KEEP, P ≈ 30% | raw ±1% (unknown) | 0 |
| 135 | Domain-specific normalisation | WEAKEN | 0 to −2% | — |
| 136–138 | TENT / DANN / full invariance / whitening | KILL (136, 138); PARK (137) | full invariance: +400% or worse (limit) | warning only |
| 139 | Conditional invariance add-on | add-on | 0 to −2% | — |
| 97 | Per-pixel robust loss | KILL | 0 | 0 |
| 98 | Image-level robust loss | KEEP as hygiene, gated on the DIODE K audit | 0 to −1% | 0 |
| 99 | Heteroscedastic NLL | KILL for accuracy; KEEP β-NLL for uncertainty output | 0 | 0 |

### 8.4 Merged ranked table: changes versus §6.5 and R7 only

- **§6.5 #12 (scale-head refit + WiSE-FT):** confidence ≈40% → **≈30%**.
  - The per-module split is not separable (L5).
  - It must beat §1.2 #2 (scale@1,728 / shape@3,600) and untouched@3,600.
  - α is selected on dev.
  - Both need retraining or re-download after the `.scratch` deletion.
- **§6.5 #11 (crop self-distillation):** reinforced as the only training lever for the ≈0.045 non-context zoom part (L1, L4). No gain change.
- **§6.5 #4 (MAGE rulers):** add "LiDAR families as the bias-calibration set" as its data source (L1). No gain change.
- **New #18:** self-distilled edge anchor L_anc, P ≈ 30%. Must dominate #2 and #12.
- **New #19 (free instrumentation, not a gain):** any future fine-tune saves snapshots plus a windowed EMA/SWA, **never** the default full-run EMA 0.999.
- **New #20:** fresh-family metric fine-tune, gain unknown. Gated on (a) at least 2 fresh families not in MoGe-2's list and (b) licence checks for nuScenes, Waymo and ScanNet++. Neither is currently available.
- **R7 §7.5 "Shape/boundary regulariser":** the free baseline is §1.2 #2, not plain 3,600 tokens.
- **R7 §7.2 ρ ≈ 0.84:** scope it as HAMMER-only. The unlike pair is 0.68–0.72.
- No item moves above #8. The top of the table (P(K), label audit, external K, self-calibration, MAGE) is unchanged. None of the 200 techniques adds per-image metric information.

### 8.5 Kills recorded this round (one line each)

- 148–149 as a new idea: already in the base config and in every S11/S12 arm.
- 108–110 as a zoom fix: 40% ceiling plus 55–70% non-focal |Δ|.
- 102: temporal consistency without metric pose carries no scale.
- Uncertainty/disagreement active learning, and diffusion-generated data for scale.
- 30–36 under U: identical positional inputs across views; UniDepthV2 is a measured failure.
- 145–146 at the input resize: ceiling 0.009.
- Default full-run EMA 0.999: α_eff ≈ 0.17 erases most of the fine-tune gain (DERIVED).
- 122 and 191 as scale sources: affine-invariant outputs, or scale borrowed from metric labels.
- Gradient matching on real labels: redundant with edge_loss; Depth Pro 1C → 1D was −0.051 F1.
- Laplacian pyramid, extra normal consistency, deep supervision.
- 136, 138 (full invariance): forced error of at least 0.9 nats in the limit.
- 97: scale error is per image, not per pixel.
- 99 for accuracy.
- Bucket kills from §8.1 (efficiency only; not applicable) are recorded as a group, not individually.

**Corrections to earlier rounds and drafts:**
- The S12 "U raw" column was actually the dev composite.
- The S164 harm is +13–23% versus R130, not +78%.
- DA3's f/300 is post-hoc, so no internal-K arm exists.
- The SUN fine-tune gain is about half shift, not dispersion only.
- MfH ceiling corrected to −8 to −19% (RMS frame).
- The S9 ridge-probe citation is wrong: it tested the spatial field, not scale.
- WiSE-FT and SWAD abstract figures corrected.
- Zhao bound replaced by the W1 argument.

### 8.6 Experiment-queue additions (append to §5.8 / §7.7; cheapest first)

1. **F-T0 (free, CPU).** Decompose the S7 FT_hi SUN gain and the S12 R158 gain into family offset vs per-image change, using git-tracked `s7/results/per_image.csv` and `s12/results/per_image.csv` (`median_log_scale`).
   - Pre-register the threshold; 70% is arbitrary.
   - Expected outcome: mostly not an offset. That would strengthen the fine-tuning case.
   - Do not count labelled frames per deployment camera as a U-mode substitute (different protocol).
2. **F-DI0 (free).** Already measured: the T3o null and the 0.98 dataset decodability. Record them and drop the F-DI1 probe step.
3. **F-ED0 (free, CPU).** Report the edge-threshold sweep (0.04–0.20) and the precision/recall split for final vs confirmation from `edges.csv`.
4. **F-AA1 (free, CPU).** Correlate `delta_blur_med` with |Δ| per image in the E020 `records_*.jsonl`, stratified by family.
   - This kills or keeps resize-level anti-aliasing only.
5. **Weights-gated arms** (each needs MoGe-2 re-download and ledger check; about 18 MPS-min per 384-update arm, MEASURED 73.46 min / 4 arms). Run in this order:
   - (a) untouched@3,600 and §1.2 #2 scoring;
   - (b) retrained R50 control;
   - (c) R50 + L_anc;
   - (d) R50 with edge_loss 3.0;
   - (e) WiSE-FT(R158) with α chosen on dev;
   - (f) F-SYN1 only after (e), holding ARKit/AV2 draw counts equal to R158, with R130 and WiSE-FT controls.
   - Every arm saves snapshots and a windowed EMA.
   - Report raw and aligned separately, never the composite.
   - Booster, Middlebury and SPECTRA are exposed, so they are diagnostic only.
6. **Sub-patch shift test (patchify aliasing).** Weights-gated. Higher prior than first assumed (H19/H30). A positive result only motivates GPU-scale retraining.
7. **Blocked; owner action needed:**
   - F-T1 (fresh-family fine-tune): needs 2 fresh families plus licence checks.
   - F-G1 (MfH under K first): SMPL registration and the 8–10 GB budget.
   - Data-engine revival: needs a dev panel of at least 150 groups first.
8. **Housekeeping.** The `.scratch` deletion (Housekeeping note) removed every checkpoint and cache these arms would reuse. Only items 1–4 run on permanent git-tracked records today.

**Bottom line for the owner.** About 170 of the 200 techniques are either efficiency-only, not applicable to single-image metric depth, or already covered in earlier rounds. 22 item numbers are untriaged, and some of them may be the unnumbered averaging/SAM and boundary-loss lens items. Of the 8 shortlisted lenses, none adds per-image metric information, so none moves the scale bottleneck. The usable outputs are:
- **process rules for any future fine-tune:** windowed EMA/snapshots, never default EMA; raw and aligned reported separately;
- **one boundary candidate (L_anc, ≈30%)**, which must beat the free token-split baseline;
- **free CPU diagnostics** (F-T0, F-ED0, F-AA1, F-DI0);
- **one measured warning:** synthetic metric data hurt indoor scale by +13–23%.

Give agents §8.6 items 1–4 now. Everything else waits on weights, the budget ledger, or owner authorisation.

Key paths:
- /Users/Shared/Code/Projects/VisualOdometry/reasonedIdeas/REASONED_IDEAS.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s7/SESSION7_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s7/results/per_image.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/SESSION12_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/results/per_image.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/development_curves.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/architecture_v1/s12/analysis/results/edges.csv
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/third_party/moge_pinned/moge/train/losses.py
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/models/foundation_adapters.py
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/E020_AUDIT_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/PREVIOUS_RESEARCH_REVIEW.md
- /Users/Shared/Code/Projects/VisualOdometry/research_pmcn/continuation/PROGRESS.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/extended/RESEARCH_JOURNAL.md

#### 8.5 Main-session completion of the triage (items listed as "not recorded" in §8.1)
The main-session triage did assign these; they were dropped when passed to the synthesizer:
- 37–38 (implicit neural representations, NeRF-style losses): training-only multi-view supervision, so they belong to lens L1. No separate value.
- 71–72 (EMA, SAM): lens L5.
- 95–96 (scale-invariant, ordinal losses): already in MoGe-2's objective (scale-invariant global/patch losses); ordinal/preference losses covered in R1 §1.3 (DPO row).
- 100–101, 155, 178–180, 128–130 (edge-aware smoothness, normal consistency, normals auxiliary, boundary/Laplacian/frequency losses, multi-task, auxiliary heads, deep supervision): lens L7.
- 103 (cycle consistency): a consistency loss, covered with 68 (R1/R2 consistency, E013/E014).
- 111–112 (Fourier-domain augmentation, RandAugment/TrivialAugment): photometric augmentation. It carries no metric-scale information. It may help robustness under style shift but does not address the scale or zoom terms. Discard for this project's goals.
- 159 (semantic-depth fusion): covered by R4 (object/scene-type cues; scene-type classifier capped at −13%).
- 198–200 (snapshot ensembles, model soups, SWA): lens L5.

---

## Round 9 (2026-12-23): elimination — final shortlist

*Context: after Rounds 1–8 the owner said "it's elimination time now". Every surviving idea was extracted and deduplicated into 83 entries (E01–E83). A 3-skeptic panel judged each one on three lenses: expected value, prior evidence, and feasibility/scope. A majority vote eliminated an idea. Three independent judges then ranked the survivors. Nothing was executed, trained or downloaded in this round, and all numbers are copied from earlier rounds and the panel texts with their labels: MEASURED (with path or paper), DERIVED, or SPEC. The `.scratch` directory (checkpoints, caches, weights, cohort images) was deleted and models/benchmarks were archived (see the Housekeeping note). Any idea that needs those must re-download or retrain within the download budget.*

**Outcome in one paragraph.** 17 ideas survived and 66 were eliminated. Only two survivors carry a direct accuracy gain with a measured anchor: **E01**, external intrinsics gated by P(K), and **E53**, MAGE-style ruler training labels. Both are blocked on an owner decision. Most other survivors are cheap gates. They are worth running only because each one kills or unblocks a branch. **None of the survivors targets depth boundaries**, which is one of the owner's three goals (raw AbsRel, zoom consistency, boundaries). That is a gap in the idea pool. It is not a reason to promote a weak candidate. Every vote that eliminated a survivor's competitor came out 3–0 or 2–1. Nine survivors (E02, E06, E07, E08, E18, E67, E68, E71, E76) survived 2–1, so they are fragile.

**Adopted immediately as a standing rule, not ranked: E59 (metric reporting protocol).** Every number is reported as raw and aligned separately, U and K separately, with num_tokens pinned, scene-cluster bootstrap CIs, clamped pixels counted as failures, and composites labelled geometric or arithmetic. Strata with fewer than 3 scenes are descriptive only. Every candidate also reports the N9 triple: the U→K delta, beta, and |Δ| at k=1.5 under U and K. This costs nothing. The precedent: MetricAnything's U-mode result hid a −30% K-mode gain (MEASURED, §6.4 N9), and on Middlebury U→K AbsRel got 2.8% worse while the log metrics improved (DERIVED, S9 1800, n=7).

---

### 1. Final shortlist (top 5 by judge consensus)

The three judges agreed on the same five ideas. The only disagreement was the order of #2 and #3. E13 is merged into E12 as its step 0.

#### #1 — E01: External intrinsics (EXIF, ARKit or an app-owned crop), gated per family and sized by P(K)

- **What it is.** MoGe-2 has a known-K mode. Instead of estimating the focal length from the image, feed it the real focal length from the photo's metadata, from ARKit, or from a capture pipeline that owns the crop. Some families get worse with true K, so the switch is gated per family. The whole idea is weighted by **P(K)**: the fraction of the owner's real target images that have a valid focal tag, a known sensor or 35 mm-equivalent focal, and no unknown crop.
- **Why it survived (3–0).** It is the largest measured lever in the archive, and the archive has no negative result for accurate external K. The negative results all concern image-estimated K: GeoCalib was +32 to +45% worse, and the ridge K estimators failed leave-one-dataset-out (PREVIOUS_RESEARCH_REVIEW §2.8). An image-only K network plus rewarp stays killed.
- **Expected gain, with protocol.**
  - Ceiling, MEASURED with dataset K (common protocol, raw, U→K): composite 0.1216 → 0.1012 (−17%, 191 images, FAILURE_MODE_ANALYSIS.md). geo5 0.1186 → 0.1000 (−16%), but that figure depends on DIODE fx=1321, which E28 must settle. TUM 0.2017 → 0.1123 (H22). SPECTRA −39.7% (S12 R158). **Booster +12.9% worse.**
  - Realistic deployment gain, DERIVED/SPEC: (−5 to −10%) × P(K). At P(K)=0.5 that is about −2.5 to −5% raw AbsRel on the gated families. It is 0 if P(K)<0.5 or crops are unknown.
  - Literature (MEASURED, UniDepth oracle K): +7.7 to +11.1 OOD δ1. The GT-K vs predicted-K difference is about 0 on NYU and KITTI.
- **Cost.** P(K) costs no compute: it is an EXIF read on an owner-supplied sample. Re-evaluating the model needs the MoGe-2 weights re-downloaded (about 1.3 GB, SPEC).
- **Decisive falsifier.** P(K)<0.5 deprioritises all K work in favour of U-mode work. E02's focal-noise curve is folded in as the acceptance test and runs only if P(K)≥0.5. The break-even model is refuted if the pooled crossover is above 0.10 log focal error, the TUM crossover is below 0.08, or realistic EXIF error exceeds break-even. Dataset K and deployment EXIF K must be reported separately.
- **Owner decision.** Supply or name a representative sample of deployment target images. Nothing in the repo identifies one.

#### #2 — E12 with E13 as step 0: E020 zoom reanalysis (per-family beta, LOFO slope, N3 Bayes-consistency test)

- **What it is.**
  - **Step 0 (E13).** Settle why the aggregate "CLS ΔS" is −0.118 while a per-image delta_S of +0.406 ≈ log 1.5 is cited under K. Confirm that per-image f̂ is stored. The panel's reading of summary.txt is that +0.405 is DA3's value (DA3 is K-only) and was misattributed to MoGe-2. That reading is unverified.
  - **Main step (E12).** Compute the per-family crop focal response beta (DERIVED at k=1.5: NYU 1.12, KITTI 0.65, ETH3D 0.84, DIODE-in 0.66, DIODE-out 0.91) and the leave-one-family-out (LOFO) slope and intercept, using centre crops only and excluding UniDepthV2.
  - **N3 test.** Compare three estimates of beta: β1 = 1 − MSE/Var(log f), β2 = Var(log f̂)/Var(log f), and β3 = slope. They should be equal if the focal response behaves like Gaussian Bayes shrinkage. N3 replaces the reverse-slope test that R4/R6 disproved.
- **Why it survived (3–0 for both).** It is the only cheap gate on the zoom-consistency goal. It decides about five downstream proposals: de-shrinkage, the rank-1 edit, g, slope fixes, and beta-as-shrinkage. Its inputs are git-tracked and survived the cleanup: `research_reset/experiments/E020_camera_consistency/records_*.jsonl` (6 models × 191 images) plus analysis.json and summary.txt.
- **Expected gain.** No gain by itself. The fixes it could license are zoom |Δ| −15 to −35% (SPEC), with a ceiling of −40% (MoGe-2 only, DERIVED R7). Any such fix risks k=1 accuracy by 0 to +5% (DERIVED, +1.3% at β′=0.95). Treat it as a gate, not a gain.
- **Cost.** About an hour of reading for E13, then minutes of CPU. No downloads.
- **Decisive falsifier.** If k=1 gets more than 1% worse on any held-out family, or |Δ| falls by less than 0.02, all slope fixes are killed. If the three N3 beta estimates disagree, the response is not Bayes.
- **Owner decision.** None.

#### #3 — E28: DIODE intrinsics and z-vs-range provenance audit

- **What it is.** The DIODE focal mismatch is CONFIRMED: the cohort uses fx=1321.38, while the devkit and V2 training use 886.81/927.06 (ln ratio 0.399). Which value is correct is unresolved; confidence in 1321 is about 50–65% (SPEC). It is also unknown whether the GT is planar z or Euclidean range read as z. MoGe-2 and Metric3D pull in opposite directions, so one of them carries about 0.3–0.4 log DIODE bias.
- **Why it survived (3–0).** It is an evaluation-integrity fix. It decides whether the DIODE-in U bias (−0.164) is a focal error, and it conditions the −16% geo5 true-K ceiling that E01 partly rests on. True K on DIODE-in alone accounts for −6.3% of geo5 (DERIVED, conditional on 1321).
- **Expected gain.** 0 directly. It decides whether every DIODE number is valid.
- **Cost, scoped by the panel.**
  - Free first: trace the focal actually passed to the Metric3D adapter; resolve the Metric3D ETH3D discrepancy (0.117 in the archive vs 0.357 in the paper) from archived records; change `research_reset/data/interface.py:241` from "verified" to "assumed".
  - Only if the free parts are inconclusive: re-download DIODE val (2.77 GB, MEASURED size). No dense DIODE GT survived; the research_pmcn npz files hold summaries only. Then run the ρ² plane-curvature sweep with NYU/ETH3D controls, and the pure-rotation homography check (233.0 px shift at 1321 vs 156.4 px at 886, DERIVED).
  - Drop Check C (Manhattan corners) as redundant.
- **Decisive falsifier (pre-registered).** If the ρ² coefficient CI excludes 0, the GT is range or an equiangular grid. If it is flat under every K, the GT is z. The homography fit selects among 1321, 886.81–927.06, and 978 equiangular.
- **Owner decision.** Only if the DIODE re-download is needed: approval to spend 2.77 GB of the remaining budget.

#### #4 — E53: MAGE-style corpus-scale ruler labels (LiDAR families as the bias-calibration set)

- **What it is.** Use object and plane rulers to make metric training labels for about 10⁵ frames. Calibrate the per-category extent bias on LiDAR families, using about 310–930 calibration objects per category (DERIVED). These labels can only fix excess compression.
- **Why it survived (3–0).** It is the only idea whose expected raw gain exceeds 3% outside a single domain. The repo's ruler negatives cover per-image or ungated rulers only (3.7% availability, optimal fusion weight −0.018), which is a different mechanism.
- **Expected gain.** MAGE paper Table 1, MEASURED: AbsRel 14.36 → 10.88 vs MoGe-2 (−24.2%), **with NYU 21% worse**. Our transfer, DERIVED ±30%: U −9% central / −16% optimistic; K −15% central / −27% optimistic, at about 35% confidence. Probability-weighted, that is about −3% (U) and −5% (K).
- **Cost.** About 209–242 Lambda GPU-h, $416–482 at $1.99/h (DERIVED). The MAGE dataset release was NOT FOUND, so the label pipeline would have to be rebuilt. 10⁵ frames is far beyond the 30 GB cap if fetched locally. Even the local F0 gate needs the V5 cohort and weights re-downloaded.
- **Decisive falsifier.**
  - F0: kill it unless, outside Middlebury, the per-domain LOFO slope term beyond the intercept gives ≥5% gain somewhere, or |μ_d|>0.03 under K.
  - S3 gate: ≥8% dev gain under K, no U regression, C≥B.
  - Binding per-domain NYU non-regression gate.
- **Owner decision.** GPU spend authorization. Nothing past F0 runs without it.

#### #5 — E29: Middlebury far-room label audit (F1 ruler-on-GT only)

- **What it is.** Five far Middlebury scenes have GT medians of 8.64–13.29 m (MEASURED) but are predicted at 2.5–4.9 m. Depth Pro also fails them, at −0.77 to −1.30 log (MEASURED, s9/external_per_image.csv). F1 back-projects known objects through the GT: the artroom door and handle, bandsaw stool and block courses, and pendulum seat and row pitch, with chess squares as a control. The quarantine already adopted stays in force: report near (2 scenes) and far (5 scenes) separately, and never rescale labels from model output.
- **Why it survived (3–0).** It decides a real fork. If the labels hold, these scenes are the only clean evidence of far-room range compression, which would justify model work. If they are inflated (P ≥2× on artroom, bandsaw and pendulum ≈ 50–80%, SPEC; thumbnail rulers give lower bounds of ≥1.8×, ≥2.6× and ≥2.4×, DERIVED), that line of work closes.
- **Expected gain.** 0 model gain. Benchmark correction only: Middlebury mean raw might move from 0.49 to about 0.09–0.15 (SPEC).
- **Cost.** The cached npz files were under the deleted `.scratch`, so the Middlebury 2021 GT for about 7 scenes must be re-downloaded (under 1 GB, SPEC). After that it is CPU geometry only. Drop F2 (floor-plane height), the artroom2/sibling-calib comparison and the K-harm sub-part. The K-harm question is already answered in §5.3: it occurs only on chess and skates, where |δ|≤0.022.
- **Decisive falsifier (pre-registered).** The labels are "inflated" if the median L_GT/L_nominal is ≥2 on at least 3 far scenes while chess stays within 1±0.2. The labels "stand" if the ratio is within 1±0.25.
- **Owner decision.** None beyond confirming the download budget. Public research downloads within budget are pre-authorized by AGENTS §3. Middlebury remains diagnostic-only. Any correction is written as a new record.

---

### 2. All survivors, ranked by judge consensus

Mean rank is the average across the 3 judges after merging E13 into E12 and leaving E59 unranked.

| Rank | ID | Idea | Panel vote | Mean rank | Role / scope cut |
|---|---|---|---|---|---|
| — | E59 | Reporting protocol + N9 triple + pinned num_tokens | 3–0 | standing rule | Adopt now |
| 1 | E01 | External K, gated per family, sized by P(K) | 3–0 | 1.0 | Only lever with a MEASURED ceiling (−17% composite, dataset K) |
| 2 | E12 (+E13) | E020 zoom reanalysis, N3 test; definition fix first | 3–0 / 3–0 | 2.3 | Gate for the zoom-fix branch; CPU only |
| 3 | E28 | DIODE K and z-vs-range audit | 3–0 | 2.7 | Free trace first; 2.77 GB only if needed |
| 4 | E53 | MAGE corpus ruler labels | 3–0 | 4.0 | F0 gate only until GPU is approved |
| 5 | E29 | Middlebury far-room label audit (F1) | 3–0 | 5.0 | <1 GB (SPEC) + CPU |
| 6 | E61 | Fresh far-indoor evaluation cohort | 3–0 | 6.0 | Evaluation only (~200 frames, ≤1 GB; ~760 frames for per-stratum power); training use dropped |
| 7 | E67 | F-D0 bias-calibrated committee gate | 2–1 | 7.0 | Free LOFO on E020+H001; ensemble and distillation runs eliminated |
| 8 | E76 | F-T0 offset vs per-image decomposition | 2–1 | 9.0 | S12 R158 part only; S7 SUN already ≈ half shift (MEASURED) |
| 9 | E02 | Focal-noise injection curve | 2–1 | 9.7 | Folded into E01; runs only if P(K)≥0.5 |
| 10 | E18 | P5 constant-rad/px crop test | 2–1 | 10.0 | Only if E12 leaves a zoom fix alive and ambiguous; N5 Metric3D arm dropped |
| 11 | E08 | Ground plane + rig height (driving) | 2–1 | 10.3 | Only the GT-only SD(log h*) check, and only if driving becomes a target |
| 12 | E06 | E-ρ ICC / oracle pooling from S7 CSV | 2–1 | 11.0 | Kill confirmation only; can't rescue E05 |
| 13 | E07 | Explain E0 / triangulation from V6/V7 tar | 2–1 | 13.3 | At most a grep of the 114 MB archive listing |
| 14 | E68 | F1b eta-share bound | 2–1 | 13.7 | Confounded by the systematic crop response |
| 15 | E71 | Fresh-family LiDAR fine-tune | 2–1 | 15.0 | Parked: licences, accounts, GPU, retraining |

---

### 3. Eliminated ideas (66)

One line each, giving the panel's main reason. Items marked "→ rule" leave the queue but their content is kept as a process or deployment rule.

| ID | Idea | Reason |
|---|---|---|
| E03 | Full-frame then crop / K_crop update | Δ=0 by construction for known crops, 0 on benchmarks; nothing to test → deployment rule |
| E04 | Self-calibrated K per session (SfM) | Multi-frame scope needs owner approval; focal mean error 3.7–15% halves the gain; E0 adverse |
| E05 | Session-shared scale pooling | Realised V6 E0 got worse (+3.9% / +8.5% LOO, 21% coverage, MEASURED); scope; gated on E06/E07 |
| E09 | Lane-width ruler | Shares the plane fit with height (correlated by construction); gain unquantified; driving only |
| E10 | Ego-motion sequence scale | Out of scope without protocol approval; E0 adverse; Marsal SfM anchors 0.093 vs 0.052 (MEASURED, paper) |
| E11 | Metric ego-motion training loss | Gain unknown, no falsifier, in-domain only, needs GPU and posed data |
| E14 | Family-oracle variance decomposition | Already answered: between-family share 3–12% (MEASURED), below its own 20% kill line |
| E15 | Selective prediction / abstention | Full-coverage AbsRel unchanged; V5/V6 found abstention never helped (minority note: free on E020 records) |
| E16 | Calibrated scalar-scale uncertainty | 0 accuracy gain; β-NLL already KILL; no downstream consumer |
| E17 | Precision-weighted cue-fusion framework | The only built fusion failed (ρ 0.43 > 0.39, weight −0.018); two passing cues never existed |
| E19 | Looped input-warp canonicalization | Neutral to worse raw; bias amplified by 1/r; consistency-only |
| E20 | Rank-1 zoom-equivariance head edit | CLS coupling fix moved |Δ| only 0.105→0.103 (MEASURED); capped by the 0.063 floor |
| E21 | Crop/zoom-consistency self-distillation | H27, E013/E014 and C4 already falsified it (E013/E014: accuracy +2–12% worse) |
| E22 | FGD focal-diverse fine-tune | Needs GPU; paper prior −4% avg, 0% DDAD; R8 KILL as zoom fix → N10/N11 kept as rules |
| E23 | WiSE-FT / scale-head refit (R158) | Untouched model dominates on Booster final; the token control already recovers the F1; R158 deleted |
| E24 | Token-split baseline | Pre-registered kill already fired (aligned worse at 3,600 tokens) → mandatory control |
| E25 | Zoom-Δ verifier | Even a pass gives a 1.5–3% gain at 20–30% odds; P3 coupling check null |
| E26 | Multi-crop scale averaging | Sign flips by site: DSEC −6.6% vs TUM +15.8% (MEASURED) |
| E27 | Leave-out median focal per camera | Removes variance, not the per-family bias; GeoCalib-style gain = constant-bias control |
| E30 | NYU index + raw-loader audit | 0 gain, no anomaly anchor, ~3.2 GB download; the free testNdxs check folds into E59 notes |
| E31 | Principal-point offset check | ~90% not the cause (SPEC); K harm only where |δ|≤0.022 |
| E32 | KITTI radial z-vs-range slope | Expected null (native calibration); data deleted |
| E33 | Range-compression Theil-Sen stop-test | No general compression on the cohort (β≈0.82–1.04); fixes already KILL; folds into E29 |
| E34 | Outdoor (s, γ) anchor fit | γ≈1 on KITTI/ETH3D; DIODE-out only, exposed; no deployable anchor |
| E35 | Spatial scale field | Frozen heads realised only 6–12% of oracle headroom, below its own 25% kill line |
| E36 | Fixed-weight CLS+FT blend | 0.3–1.5% SPEC; CLS refit worse on every split (MEASURED S7) |
| E37 | CNN edge decoder / L_anc / edge_loss 3.0 | Boundary refinement killed as a raw lever; E006 null; Depth Pro gradient-loss negative prior |
| E38 | CRF/graph boundary post-process | Shift-invariant (raw ≈ 0); target model R158 deleted and not adopted |
| E39 | ConvGRU shape refiner | ≤0.013 AbsRel analogue (Metric3D); duplicates E37 |
| E40 | Frozen ConvNeXt probe | ~75% no gain; head capacity on frozen encoders exhausted; 4 re-downloads |
| E41 | SESN scale-equivariant head | Consistency only, capped at the 0.063 floor; needs training |
| E42 | Internal K conditioning (FiLM/CSTM/ray PE) | Prior ≈ 0 beyond the existing K path; FiLM weakened; GPU training |
| E43 | Looped/DEQ head closure test | Data-processing inequality; ~85% expected null; padding |
| E44 | Data engine / coverage mining | Already PARK; R130→R158 confounded (2 of 8 frames); needs ~1,200 frames |
| E45 | Global focal de-shrinkage P2 | R5 KILL; family β 0.58–1.19 already trips its falsifier; only cost +1.3–2.6% at k=1 |
| E46 | Shrinkage-weighted focal fusion | Subsumed by killed recalibration/fusion; 0 to −3% SPEC |
| E47 | LLM residual reading | A process, not a mechanism; LOFO over ~4 families can't validate terms |
| E48 | RepE / steering diagnostic | 0 gain; contained within CLS probes that already failed |
| E49 | R158 seed variance | Already not significant (t≈−0.9, MPS nondeterminism 1.2%); needs retraining |
| E50 | Pooled/gated object rulers (FUMET, N6) | Multi-frame scope; per-image form ≈ acceptance × Δ < 1% |
| E51 | Fine-grained car rulers | Oracle floor SD 0.059 + 0.078 bias ≈ KITTI's whole σ_n; ~10% |
| E52 | Car CAD-model PnP | SPEC only, no falsifier, pose estimation out of scope |
| E54 | Humans as rulers / MfH prior | Benchmarks have almost no people; MfH ~2× worse on NYU; 8–10 GB |
| E55 | Indoor floor + ceiling priors (K) | SPEC −1 to −6% at ~30%; K-only, indoor-only; DIODE scans set n |
| E56 | Flip-TTA noise floor | ~0.2% expected; flip-trained base predicts ρ≈1 |
| E57 | EXIF focus distance / defocus | PARK ~15%; no testable cohort; revisit only alongside the E01 owner sample |
| E58 | Relative/metric decomposition framing | Framing only; "perfect relative depth" lever already KILL → kept as background |
| E60 | Label-free focal-response curve | Ceiling ≤1% under U; slope unidentified; premise data absent |
| E62 | Sparse LiDAR/ToF anchor | RGB+sparse is out of scope; −64% is the oracle ceiling |
| E63 | Geolocation + map registration | Already KILL: 1 m recall 8–16% with GPS (MEASURED, literature) |
| E64 | Distillation as initialiser | Student at most reaches teacher parity; no target architecture |
| E65 | ViT-L→ViT-B compression | Latency only; best case still worse than ViT-L; V4-A1 offset precedent |
| E66 | Teacher shape/boundary regulariser | SPEC gain; more tokens raised F1 but worsened raw 0.221→0.244 (MEASURED) |
| E69 | MetricAnything at native resolution | Handicap corrected to ~2×; not a candidate in any pipeline |
| E70 | Windowed EMA/SWA | ≤1.3% SPEC → rule: never use full-run EMA 0.999 (+47–59% scale error, DERIVED) |
| E72 | Stereo / VR180 labels | Jensen bias +0.05 log at 20 m; ToS issues; most expensive label source |
| E73 | Synthetic supervision | Metric arm MEASURED harmful (ARKit +13–23%); shape arm last in a deleted chain |
| E74 | Patchify-phase anti-aliasing | Gain is SPEC on |Δ|, not raw; the fix needs GPU backbone retraining |
| E75 | F-AA1 resize anti-aliasing | Branch already KILL (ceiling 0.009 on 0.105); no decision value |
| E77 | Domain normalisation / invariance | T3o LOFO −3.9% = constant offset −3.8% (MEASURED) → F-DI0 kept as a ledger note |
| E78 | Image-level robust loss | 0 to −1% SPEC; gated on E28 → hygiene default for future fine-tunes |
| E79 | SAM optimizer | ≈0 gain at 2× cost; cannot remove shared bias |
| E80 | Marigold/Lotus boundary source | Untouched MoGe-2 already at F1 0.5699 ≥ the 0.55 target; multi-GB download |
| E81 | R6-1 within-family partial correlation | Parent idea killed; inputs NOT FOUND |
| E82 | Depth Pro focal-response stop-test | Depth Pro focal worse than a constant (RMSE 0.2185 vs 0.1525, MEASURED) |
| E83 | F-ED0 edge threshold sweep | Already in SESSION12_REPORT and edges.csv (R158 worse at all 7 thresholds) |

---

### 4. Owner decisions needed

Ordered by how much each one unblocks.

1. **A sample of target images for P(K) (unblocks E01, E02, and the parked E57).** About 50–200 representative images from the intended deployment devices, with original EXIF intact. The agent only counts focal tags, sensor or 35 mm-equivalent fields, and crop evidence. No compute, no download. If P(K)<0.5, all K work stops.
2. **The download budget.** First confirm which ledger governs. The V6 cumulative ledger shows 22,833,268,137 B downloaded and 7,166,731,863 B remaining of 30 GB (MEASURED, `campaigns/v6_development_20261216/download_ledger.json`). The research_reset s2 allowance is separate (1,558,147,901 B left, MEASURED). Deleting `.scratch` did not reset downloaded bytes, and AGENTS §4 forbids download/delete/redownload loops. The shortlist's projected pulls, all sized SPEC except DIODE: MoGe-2 ViT-L ≈ 1.3 GB (shared by E01/E02/E18), Middlebury 2021 subset < 1 GB (E29), DIODE val 2.77 GB MEASURED (E28, conditional), fresh cohort ≤ 1 GB, or 1.8–3.6 GB for per-stratum power (E61). Everything together is about 4–9 GB, so priorities must be set.
3. **GPU spend for E53.** About 209–242 Lambda GPU-h, $416–482 (DERIVED). The free F0 gate runs first either way. A "no" parks E53 and leaves no non-domain-confined accuracy lever above 3% in the pool.
4. **Fresh evaluation cohort for E61.** Pick a source outside the AGENTS §10 exposed list, approve the download, and accept a pre-registered protocol with group IDs. Without this, no result can support a generalization claim.
5. **Scope decisions, each currently "no" by default.**
   - Multi-frame/session protocols (U+seq, metric-pose). E04, E05, E10 and E50 were eliminated partly on scope. Revive only with explicit approval, and only after E06/E07.
   - Whether driving with a known mount height is a deployment target. This revives E08's free GT-only check.
   - Whether a latency target exists. This would revive E65.
   - Whether to register for licences and accounts for nuScenes, Waymo or ScanNet++. This unparks E71; the agent may not create accounts or accept terms.
6. **The boundary goal.** No surviving idea targets it. The owner should say whether boundary quality is still a goal. If so, a new idea round is needed. The archive shows boundary refinement does not move raw AbsRel: Middlebury F1 0.295→0.407 with no raw gain (MEASURED).

---

### 5. Recommended next three actions for execution agents

All three run today at zero download and zero GPU, inside the campaign rules.

1. **Run E13, then E12, on the git-tracked E020 records, reporting under E59.** Resolve the ΔS definition from `E020_camera_consistency.py:116`, summary.txt and analysis.json, and record the resolution as a new note. Then compute the per-family β, the LOFO slope/intercept (centre crops, UniDepthV2 excluded) and the three N3 β estimates with scene-clustered CIs. Apply the pre-registered kill rule (k=1 worse by >1% on any held-out family, or |Δ| reduction <0.02). The output decides whether E18 and any zoom fix stay alive. In the same CPU session, run the free **F-D0 (E67)** LOFO comparison on the E020+H001 records against its kill rule: the combination must beat the best single model plus a bias offset by ≥5% in ≥3 of 5 families.
2. **Run the free parts of E28.** Trace the focal value passed to the Metric3D adapter, reconcile Metric3D ETH3D 0.117 vs 0.357 from archived records, and correct `research_reset/data/interface.py:241` from "verified" to "assumed", with a regression note. Write findings as a new record; do not edit historical numbers. Escalate to the 2.77 GB DIODE val download only if the trace is inconclusive and the owner has confirmed the budget (decision 2).
3. **Reconcile the download ledger and stage the owner-gated work.** Produce one authoritative remaining-budget figure from the V5, V6 and research_reset ledgers. Write a read-only EXIF/P(K) tally script that waits for the owner's sample (E01). Pre-register the E29 F1 protocol (object list, chess control, inflation thresholds) so the Middlebury pull (<1 GB, SPEC) can run the moment the budget is confirmed. Do not download anything until the ledger is reconciled.

#### Housekeeping update (2026-12-23, owner instruction: "just text and code")
- **Deleted permanently:** the archive `DepthModelMax_models_benchmarks_raw_20261223.tar.zst` (the models/benchmarks archive described above, so the restore command no longer applies), the V6/V7 research archive `.tar.xz`, every `.pt/.pth` weight file (research_pmcn runs and results, Depth-Anything-V2 ViT-S), every `.npz` array except the test fixture `research_reset/fixtures/parity/reference.npz`, and the Depth-Anything-V2 demo videos.
- **Kept:** before deletion, the V6/V7 archive's text, logs, CSV/JSON/JSONL results and figures were extracted to `DepthModelMax_Research/v6_v7_research_text/` (136 MB; V6 session reports, metric-evidence review, V7 proposal). References in this file to "the V6/V7 tar" now point there.
- Consequence: no model weights remain in the repository. Every experiment needs fresh downloads or retraining.
