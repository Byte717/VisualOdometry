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

---

## Round 10 (2026-12-23): what the research_autonomy campaign measured

*Context: another campaign (research_autonomy/, merged from the research-snapshot branch) ran real experiments. This round reads it and cross-checks Round 9. Read-only.*

### What the research_autonomy campaign found and what we can conclude

Sources: files under /Users/Shared/Code/Projects/VisualOdometry/research_autonomy/, as of 2026-12-23 around 17:46 EST. I only read files. I ran no project code, edited nothing and downloaded nothing. Unless a line says otherwise, every number uses this protocol: raw metric depth, camera (intrinsics) unknown, error |e| = |median ln(pred/true)| per image, averaged per site and then per data set, with data sets weighted equally. Intervals are bootstrap 95% intervals over sites or scenes. "Gain" means the percentage cut in |e| against the named comparator.

## 1. Bottom line

The campaign found no new method that improves single-photo metric scale. The one positive result on fresh data is a known technique. A fixed, equal-weight log-depth average of four existing models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) beat the comparator chosen in advance, MetricAnything, by 16.5% [5.2, 27.6] (Gate 1). Even that result is narrower than it looks. Against the best single model on the same photos (UniK3D) the gain is only 8.1% [-8.2, 21.1], which is not established. The pass also rests mostly on one campus (RELLIS-3D), where the ensemble does worse than two of its own members. Every attempt at something new failed, was stopped, or could not be read:

- the retrained scale branches (Block D and C1)
- multi-view labels (Gate 2)
- three RGB-only scale sources (Block B)
- 26 of 33 round-3 ideas
- the K-series kill tests

The registered search therefore closed, by its own rule fixed in advance, as a negative and diagnostic study. Two items remain open: the main "claim 1" test, which is not registered or run, and the X11 multilevel-training test, which is approved but has no result and does not involve depth. I found no scoring errors. The problems are in framing, bookkeeping and stale files.

## 2. What was tested and the verdicts

All results below are MEASURED. "Exposed" means the models or the team had already seen the data, so the result can reject an idea but cannot establish one.

| Idea | Number (protocol) | Verdict | File |
|---|---|---|---|
| R1.0: average of 5 models (MoGe-2, FoundationGeo, DepthPro2-L, UniDepthV2, UniK3D) vs leave-one-set-out best single model | .097 vs .126, 22.7% [17.6, 27.1]; vs fixed MetricAnything 15.6% [9.6, 20.3] (registered, exposed, 4,325 images, 7 sets) | Passed; the comparator is weak | experiments/R1/R1_0_RESULT.md, r10_dimed.json |
| Block A: fixed 4-model ensemble vs MetricAnything | .101 vs .115, 12.4% [5.4, 18.1]; worse on ETH3D and DDAD (registered, exposed, no bar set) | Descriptive | experiments/R2/A_RESULT.md, a_dimed.json |
| Gate 1: same ensemble vs MetricAnything on fresh ZEDD, RELLIS-3D, FIORD | .196 to .164, 16.5% [5.2, 27.6]; ZEDD 13.6 [-2.3, 27.3], RELLIS 20.5 [9.8, 32.6], FIORD 17.7 [-13.5, 51.9] (registered, fresh, 338 images / 70 sites) | PASS, the only fresh pass | experiments/R2/GATE1_RESULT.md, gate1.json |
| Gate 1 post hoc: ensemble vs UniK3D | 8.1% [-8.2, 21.1]; best single model per family, picked in hindsight, scores .154 vs the ensemble's .164 | Gain not established | experiments/R2/gate1_post.json |
| Gate 1 post hoc: true focal length given | Ensemble 28.1% [11.4, 49.3] worse; RELLIS-3D 152% worse | True camera can hurt badly | gate1_post.json |
| Gate 2: multi-view (SfM) labels vs ensemble | ETH3D indoor 30.8% [0.6, 49.5], outdoor 46.6% [25.8, 58.5] (5 scenes each); ARKit 11.2% [-0.8, 21.7]; Argoverse 2 -439% [-1005, -53] (registered, exposed) | NOT PASSED (ruling) | experiments/R2/G2_RESULT.md |
| Block D: small retrained scale backbone | .145 to .203, -40.1% [-58.1, -22.6], 3 seeds (registered, exposed) | FAIL (overfits) | experiments/R2/D_RESULT.md, block_d.json |
| Round 3: 33 ideas on exposed data | 26 killed, 5 inconclusive, 1 invalid, 1 ceiling-only (privileged-focal 10.3% [6.8, 13.7], true focal used as oracle) then dropped | Exhausted (gains of 1-4% at most) | experiments/R3_explore/RESULTS.md |
| A2: narrow lens raises error | Crop effect .02-.08 ln against a .10 bar (known camera, 709 exposed images) | KILLED, 0 of 5 models pass | experiments/R4_final/A_lens/RESULT.md |
| Block B: inserted ruler, VLM comparisons, real objects | B1 corr .63 (limit .3); B2 spread 3.34x (limit 1.5); B3 1.82x / .79 | All stopped at Stage 1 | experiments/R4_final/B_sources/RESULT.md |
| C1: larger retrained MoGe-2 scale branch | 11.1% [7.3, 14.9] vs MoGe-2; 3.8% [-1.3, 8.4] vs MoGe-2 plus one constant; 3.4% [-0.9, 7.4] without KITTI (registered, exposed, 3 seeds) | FAIL | results/r4_C1/verdict.json, experiments/R4_final/C1/RESULT.md |
| K23: did C1 learn places? | R = .405 [.363, .458]; on clean Hypersim rooms C1 .072 vs MoGe-2 .056 | C1 learned its training places | experiments/X3/K23/RESULT.md |
| K42: one constant on MoGe-2 | +.0407 gives 7.9% [5.4, 10.8]; 13 of 18 published runs are worse than that (exposed) | Description | experiments/X4/K42/RESULT.md |
| K2: do models trust object size? | Pasted objects get 3-10% of the weight they deserve; 3 of 5 models low (3 needed); holds in 62% of redraws (exposed) | PASS at the minimum margin | experiments/X1/K2/RESULT.md |
| K53: pool each camera's focal guess over its photos | 7.0% [2.3, 11.5] over the ensemble (exposed, multi-image) | Explanation only | experiments/X10/K53/RESULT.md |
| K13: stop signs as rulers | Spread .136 (kill line .12) | KILL | experiments/X2/K13/RESULT.md |
| K4, K6, K7, K25 | e.g. K4 spread 2.02x; K6 0.9%; K7 .252; K25 +0.4% | KILL | X1/K3, X1/K6, X1/K7, X3/K25 RESULT.md |
| K40: focal borrowed from Depth Pro 2 | 4.3% [-1.8, 10.2] | NOT SHOWN | experiments/X4/K40/RESULT.md |
| K1, K3, K22, K24 part 0, K5, K44, K50 | K22 control spread .349/.328 against a .20 limit | Not valid, not read, open or between | X1, X2, X3, X5, X8 RESULT.md files |

## 3. What is still open, running or blocked

**Main test, X6 "claim 1" (PLAN, nothing measured).** The claim is that two model lines, MoGe (MoGe-2 plus MetricAnything) and Uni (UniDepthV2 plus UniK3D), share part of their signed scale error from place to place on fresh Wanderland and TruckScenes data. The protocol header still reads "DRAFT, NOT REGISTERED". No depth model has seen a fresh photo, and the ruler error τ has not been measured. Before the run can happen, BLOCKERS.md lists these steps in order:

1. code fixes
2. independent code review
3. dry run on 4 unlisted scenes
4. truth for all photos
5. τ measured once (no run if τ_total > .025)
6. registration
7. rehearsal
8. one run

review:plan returned 2 blocking points and 13 minor ones. The project's own planning odds, simulated on exposed data, are about .18-.20 that both sets pass at τ = .02, and about 0.10 at .025. At least one set is refuted in about half the simulations. Those odds were computed with 78 truck places, and there are now 75. The ruler gate allows the run in only about 35-45% of simulated truck worlds at a true ruler error of .02 (PROTOCOL.md s.11). Even a full pass would show only partial sharing (c ≥ .15, a 24% cut against 29% for unrelated errors). Sharing is expected anyway, because the lines share DINO encoders and training sets. That last point is my opinion.

**X11, multilevel training by coupled weight groups (PLAN, no result).** The owner approved it at 17:45 (D96) with a 40 GPU-hour cap. It is a Fashion-MNIST MLP speed test, not a depth experiment. SPEC 16.9 says it does not settle anything about depth models. The planners' own odds, which are opinion, are that coupling beats random grouping about 1 in 4 or 5, and also beats the parallel rivals in less than 1 in 10. By the plan's arithmetic the speed ceiling is about 1.375x one GPU. GPU_HOURS.md has no rows, but PROGRESS_REPORT.md says 0.172 GPU-h were used in eight build jobs. The two files contradict each other.

**Stopped, not finished.** The owner stopped K11, K18, the K24 training arms, X1.4 and X1.9/K49. STOPPED_2026-12-23.md says they must not be counted as failures anywhere. Tests dropped on paper before any code ran (K10a, K10d, K11b, K26, K38, K39) were never tested. K16 and K10c are on hold, and K13c has no result.

## 4. What this means for the REASONED_IDEAS shortlist

None of the Round 9 shortlist has been run. The X12 folder planned in reports/PROMPT_REASONED_IDEAS.md does not exist. The two files also use different metrics (raw AbsRel on the V5 cohort against |e| on DIMED and Gate 1), so the comparison below is about direction only.

- **Confirmed:**
  - The object-ruler KILL verdicts (Round 4). B3 stops, B1 correlation is .63, K13 is killed and K2 is low. The mechanism REASONED derived, focal error passing straight into Z/f, fits B3's .70 focal-depth co-movement. Ruler availability was not the problem; correlation was.
  - The ceiling from true intrinsics in E01. MoGe-2 goes from .146 to .095 with the true camera on the 7 DIMED sets.
  - E76's offset concern, by analogy. C1's gain is almost all a per-set shift, and K25 drops from 14.4% to 6.0% after constants.
  - E13 is answered: the +0.405 belongs to DA3, not MoGe-2.
- **Contradicted or weakened:**
  - E01's premise that the archive has "no negative result for accurate external K" is wrong. With the true focal, Gate 1 gets 28.1% worse (RELLIS-3D 152% worse), K53 RELLIS-3D gets 166% worse and K40 HAMMER gets 14.3% worse. Gating per family would not have caught RELLIS-3D, because it was fresh.
  - E53 (MAGE-style ruler labels, rated "strongly supported"). About 54% of MAGE's gain comes from retraining with no ruler labels. Its lead over the best public model is about 8.5%, not 24%. Our analogue, C1, did not beat MoGe-2 plus a constant.
  - E67 (committee gate). The ensemble's lead over the best single model on fresh data is not established.
  - Round 3 session-pooled scale. Gate 2 L2 on ARKit went from .109 to .111, and on Argoverse 2 from .026 to .134, against predicted gains of 10-25% and 0-10%.
  - The VLM size cue (§4.5) predicted ρ ≥ .4 and measured .19.
  - E61's sample size counts frames. power.json says detecting 5% needs 300-2,983 independent sites.
  - E27's elimination reason is challenged by K53's 11.1% [6.1, 17.7] after set averages are removed. That figure is on exposed data and is explanation only.
- **Untouched:** E12 (per-family zoom reanalysis), E28 (DIODE intrinsics audit; research_autonomy's DIODE true-K rows inherit this open question), E29 (Middlebury), and P(K) in deployment. E59's reporting protocol is partly followed: U and K are reported separately, but aligned AbsRel is not.

## 5. Rigor concerns confirmed by the verifier

Refuted concerns are left out: the unexplained .028/.0265 constant, the possible K13 median code bug, and DATASET_PROVENANCE calling Gate 1 sets "fresh".

**Framing and overclaims**
- The R1.0 headline of 22.7% uses a comparator scoring .126. Fixed MetricAnything is better at .115, because the leave-one-set-out choice picked FoundationGeo for DDAD. The fairer figure is 15.6%.
- R1.0's five-model average contains no MetricAnything. The Gate 1 four-model ensemble does. The abstract does not say which members each uses.
- FINAL_REPORT leaves out that with the true camera the five-model average (.0855) only ties Depth Pro 2 H alone (.0858) (R1_0_RESULT.md).
- Gate 1 rests on RELLIS-3D. Without it the gain is 14.8% [-0.7, 29.3]. On RELLIS-3D the ensemble loses to UniK3D (-23.5% [-43.0, -6.7]) and FoundationGeo (-27.9% [-50.7, -7.8]). FIORD has 4 sites, and the team fitted its scale to laser scans.
- PROGRESS_REPORT 9.1 item 5 states "pasted objects barely move scale" firmly, but K2 is a minimum-margin pass that holds in 62% of redraws.
- C1 depends on choices. Condition 3 passes if images or frames are treated as sites (out3.txt: c1 2.07 [0.09, 3.98]). Condition 1 rests on ARKitScenes, which gives 8.2% [-5.2, 19.3] and 1.9% without the leak. The 8% bar is nearly met by a constant alone (8.5%). Under Amendment 1, C1 would have passed (disclosed). For C1 on RELLIS-3D, preprocessing moves the result from 2.4% to 12.5%. verdict.txt calls the already-exposed Gate 1 sets "fresh".
- The R4 PROTOCOL's pass chances (.32/.69/.79) cannot be traced to power.json. Its "70-500 sites" comes from assumed spreads; the measured spreads give 300-2,983.
- The round-3 summary figure "true focal cuts error 17-25%" is specific to exposed sets.

**Code and data defects**
- R3_explore/lib.py:64 truncates the pack lookup, which biases Argoverse by about +.015 and ETH3D by about +.005. Pack-based rows were not re-scored. relief/RESULT.md still prints -85%, where the checker estimates about -4%.
- depth_guard does not cover MoGe-3, b1_ruler.py, b3_objects.py or prep_ms.py.
- K42 was scored before its code was committed. It ran in .venv and reads a /private/tmp scratch path.
- C1 run b1 was never rerun. This does not change the FAIL.

**Bookkeeping**
- CURRENT_STATE.md is headed 15:06, and ACTIVE_JOBS.md is headed 14:07 and still lists finished jobs as running.
- HANDOFF point 1 contradicts the 17:45 approval of X11.
- The ledger has no X11 or X1.4 entries, and it never explains its 26-vs-33 count.
- FAILED_HYPOTHESES.md lists only K6 and K7 among the X tests.
- K13/result.json says "not run" while RESULT.md says KILL.
- The K53 2.057° / .0020 mismatch is unexplained, and K53 omits the true-lens rows.
- NUMBERS rows N016, N281, N282 and N287 are stale.
- "193 looks" is now 279.

**Main-test readiness**
- PROTOCOL.md still says "default settings", but the code uses resolution_level 9 and fp32. At 380 px this shifts UniK3D by .086 ln.
- BLOCKERS.md misses the 17:46 points.
- Unit counts disagree: 166/104 in the protocol against "105, 168" in the draft.
- PROTOCOL still has the rejected wording for c.
- c changes a lot with its definition (RELLIS-3D: .05, .85, -.24).
- **RUNBOOK.md and x6_predict/masks/lists/table.py are not in the repository at all.** The empty-map halt rule exists in no committed file. AGENTS.md §10 forbids a campaign from depending on uncommitted source.

**Resources and rules**
- Storage is understated. The download ledger shows about 360 GB kept on ilab3, but storage.csv shows 47.6 + 33 GB.
- compute_jobs.csv (42.63 GPU-h) has no rows for exploration tests or X11, so treat it as a lower bound.
- The "ilab3 only" claim is contradicted by jobs on ilab1 and ilab2.
- SANPO real (15 GB) sits on disk although D31 says not to use it.
- D5 replaces the AGENTS.md 30 GB cap with a 100 GB iLab quota.
- research_autonomy/ is a second record alongside DepthModelMax_Research/campaigns/.
- D1 says "nothing is pushed", but origin/research-snapshot-2026-12-23 was merged as 32a50b6. D1 is stale. The flagged commits b66b176 and 9ca7b80 do not appear on the remote; I did not audit the snapshot's contents.
- Every check was done by another AI agent. No human outside the project reviewed the results, and the C1 recount was not blind.
- MoGe-2, UniDepthV2 and UniK3D carry non-commercial licences (D9), which limits any distilled model.

## 6. What we can conclude, and next steps

**Supported by measurement:**
1. Averaging existing models reduces scale error against a pre-chosen single model, on exposed data and on one small fresh panel. It has not been shown to beat the best single model on fresh data.
2. Rescaling, reweighting or recombining existing predictions after the fact gives at most about 1-4% (Round 3). One constant offset is a strong baseline (7.6-7.9% on MoGe-2) that several apparent gains reduce to.
3. Retraining a scale branch on our data learns per-set shifts and training places, not scale that carries over (Block D, C1, K23).
4. Focal length is the largest nameable error term on exposed sets. But the true focal can hurt badly on new data (RELLIS-3D), and the cause is unknown.
5. Pasted objects, inserted rulers and VLM comparisons do not supply independent scale with these models.

**Not supported:** any claim of a new method, any claim that "the ensemble beats single models" in general, and any generalisation beyond 70 fresh sites.

**Recommended next steps:**
1. Fix the main test's provenance first. Commit RUNBOOK.md and the four missing x6 scripts. Apply the settings ruling to PROTOCOL.md. Update BLOCKERS.md and the unit counts. Recompute the odds with 75 places. Then continue the registration sequence. Before spending more, the owner should decide whether a likely outcome of "no run", "one set refuted" or "one set passes" is worth the effort.
2. Refresh the bookkeeping: CURRENT_STATE, ACTIVE_JOBS, HANDOFF point 1, the ledger (X11, X1.4, the 26/33 note), FAILED_HYPOTHESES, K13/result.json, the stale NUMBERS rows, storage.csv, compute_jobs.csv and the X11 GPU_HOURS conflict.
3. Correct the report wording. State the R1.0 gain against fixed MetricAnything. Name the ensemble members. Add the .0855/.0858 tie and the RELLIS-3D member losses. Soften 9.1 item 5.
4. Fix the lib.py truncation, or mark the affected pack rows as biased. Extend depth_guard to the uncovered scripts.
5. Run X11 within its cap as owner-sanctioned optimisation research, without expecting any bearing on depth.
6. For REASONED_IDEAS, revise E01's premise, E53's rating, E67 and the Round 3 pooling estimates against the measurements above. Before any K-gated method, run the cheap audits that are untouched (E28 DIODE intrinsics, E12) and explain the RELLIS-3D true-focal failure.
7. Longer term, any generalisation claim needs hundreds of independent fresh sites (power.json: 300-2,983 to detect 5%). If a focal predictor is pursued, gate it as the report proposes: stop if it cuts focal error by less than 25%.

Key files: /Users/Shared/Code/Projects/VisualOdometry/research_autonomy/experiments/R2/GATE1_RESULT.md, .../experiments/R2/gate1_post.json, .../results/r4_C1/verdict.json, .../experiments/X6_claim1/PROTOCOL.md, .../experiments/X6_claim1/BLOCKERS.md, .../experiments/X11_multilevel/SPEC.md, .../reports/FINAL_REPORT.md, .../reports/NUMBERS.md, .../reports/PROGRESS_REPORT.md.

---

## Round 11 (2026-12-23): revised shortlist after the research_autonomy measurements

*Context: Round 9 ranked ideas using estimates only. Round 10 found that the research_autonomy campaign had measured several of the same mechanisms on real data (its files are under `research_autonomy/experiments/`). This round re-ranks the Round 9 survivors against those measurements. **This shortlist replaces Round 9 §1–§2.** Round 9's elimination table still stands. Numbers below use research_autonomy's protocol unless marked: |e| = |median ln(pred/true)| per image, averaged per site and then per set, camera unknown, bootstrap 95% CIs over sites. Nothing here was run in this session.*

### 11.1 What changed and why

| Round 9 rank | Idea | Change | Measured reason |
|---|---|---|---|
| #1 | E01: external K, gated per family | **#1 → #3, conditional** | The premise "no negative result for accurate K" is false. With the true focal, Gate 1 got 28.1% worse overall and RELLIS-3D 152% worse (`R2/gate1_post.json`). K53 RELLIS-3D: 166% worse. K40 HAMMER: 14.3% worse. RELLIS-3D was fresh data, so gating per family could not have caught it. The ceiling still holds on exposed sets: MoGe-2 goes from .146 to .095 with true K on 7 DIMED sets. Now gated behind 11.2 #1. |
| #2 | E12 (+E13): E020 zoom reanalysis | **Stays near the top (#2)** | Untouched by research_autonomy. E13 is answered: the +0.405 belongs to DA3, not MoGe-2. Related evidence: A2 found the narrow-lens effect is only .02–.08 ln, against a .10 bar, with 0 of 5 models passing (`R4_final/A_lens/RESULT.md`). That caps how much a zoom fix can buy on accuracy, but not on consistency. Still CPU-only on git-tracked records. |
| #3 | E28: DIODE K / z-vs-range audit | **Merged into the new #1** | It is one case of the general question "when is a dataset's true K wrong or harmful?" |
| #4 | E53: MAGE-style ruler labels | **Demoted to PARK** | About 54% of MAGE's published gain comes from retraining with no ruler labels. Its lead over the best public model is about 8.5%, not 24%. Our closest analogue, C1 (a retrained scale branch), gained only 3.8% [−1.3, 8.4] over MoGe-2 plus one constant and FAILED. K23 shows it learned its training places. Rulers as cues were also measured as redundant with the model: B1 correlation .63, B3 .79, K13 killed. Revive only if a fresh-family pilot beats MoGe-2 + constant by ≥5%. |
| #5 | E29: Middlebury far-room audit | **Kept, #5** | Untouched. Still a benchmark-integrity check, not a model gain. |
| 6 | E61: fresh evaluation cohort | **Kept, resized** | `R4_final/power.json`: detecting 5% needs **300–2,983 independent sites**, not ~200–760 frames. Without that, a fresh cohort can reject ideas but not establish them. |
| 7 | E67: committee gate | **Demoted to PARK** | On fresh data the ensemble's lead over the best single model is 8.1% [−8.2, 21.1], not established. Without RELLIS-3D, Gate 1 itself is 14.8% [−0.7, 29.3]. Under true K, the 5-model average (.0855) only ties Depth Pro 2 H alone (.0858). |
| 8 | E76: offset vs per-image decomposition | **Answered, closed** | C1's gain is almost all a per-set shift. K25 drops from 14.4% to 6.0% once constants are removed. One constant on MoGe-2 gives 7.9% [5.4, 10.8] (K42), better than 13 of 18 published runs. |
| — | Round 3 session-pooled scale (E05) | **KILL confirmed** | Gate 2: ARKit .109 → .111, Argoverse 2 .026 → .134. Views share the same bias. |
| elim. | E27: per-camera median focal | **Revived as a watch item** | K53 pooled focal guesses per camera: 7.0% [2.3, 11.5] over the ensemble, and 11.1% [6.1, 17.7] after set averages are removed. Exposed data, explanation only, multi-image scope. It also failed badly on RELLIS-3D under true K. |

### 11.2 Revised shortlist

1. **NEW #1: K-validity audit. Why does the true focal hurt on RELLIS-3D, and is DIODE's K right? (absorbs E28)**
   - **What:** for RELLIS-3D, HAMMER and DIODE, check whether the "true" intrinsics match the images as fed to the models. Things to check: resize/crop history, principal point, rectification, z vs range in the GT, and the units of the model's K input. Then check whether the harm is a label or K provenance error or a real model behaviour.
   - **Why first:** every known-K idea (E01, E02, E18, K53) depends on it. One fresh family flipped from help to −152%, and the cause is unknown.
   - **Cost:** reading and CPU geometry on stored predictions. It needs no GPU. A DIODE val download (2.77 GB) is needed only if the stored records are inconclusive.
   - **Falsifier:** the "K provenance error" explanation is dead if the RELLIS-3D K is verified against the sensor calibration and the image pipeline, and the harm persists. Then known K is a model-behaviour risk, and E01 needs a learned trust gate, not a per-family switch.
2. **#2: E12 zoom reanalysis.** Unchanged, minus E13, which is answered. It gates every zoom-consistency fix. Kill rule: k=1 worse by >1% on any held-out family, or |Δ| reduced by <0.02.
3. **#3: E01 external K, conditional on #1.**
   - Runs only if #1 traces the harm to K provenance (so it is fixable) and P(K) ≥ 0.5 on owner photos.
   - The acceptance test must include a fresh family, and must report against the RELLIS-3D-style failure, not only the DIMED ceiling.
4. **#4: Mandatory baselines (extends E59, standing rule).** Every future candidate must beat all of these:
   - **MoGe-2 plus one fitted constant** (7.9%; K42);
   - **the best single model on the same photos, chosen without hindsight**, not a pre-picked comparator (the R1.0 22.7% → 15.6% correction);
   - the result **with and without its strongest single site** (the RELLIS-3D dependence).

   This costs nothing and would have flagged C1, R1.0 and Gate 1's fragility in advance.
5. **#5: E29 Middlebury far-room audit.** Unchanged.

**Resized:** E61 needs 300–2,983 independent sites to establish a 5% gain.

**Parked:** E53, E67, E71, and E27/K53 (watch: explanation only, multi-image).

**Closed:** E76 (answered), E05 (killed), E13 (answered).

### 11.3 What the evidence now says about where gains can come from

- **Post-hoc correction of existing predictions is spent.** Rescaling, reweighting, recombining and session pooling give at most about 1–4% beyond a constant (R3: 26 of 33 killed).
- **Retraining on the current data mix learns set offsets, not transferable scale** (Block D −40%, C1 FAIL, K23).
- **Image-only scale cues are mostly redundant with the models' own errors** (B1, B3, K2, K13).
- The one large measured lever remains **camera information**, and it is double-edged on fresh data. That is why the audit in 11.2 #1 comes first.
- **Boundary quality still has no candidate**, as noted in Round 9.

### 11.4 Next actions for execution agents (no GPU, no download)

1. **11.2 #1, the K-validity audit, on RELLIS-3D first.** Trace the K the models received from `research_autonomy` code and stored predictions to the dataset's calibration files. Write the findings as a new record; do not edit historical files.
2. **E12 on the E020 records.**
3. **Re-score the research_autonomy candidates against the three mandatory baselines,** using stored predictions only. Do this after the `R3_explore/lib.py:64` pack-lookup truncation is fixed or the affected rows are flagged.

---

## Round 12 (2026-12-23): looped layers and a smaller model at parity

*Context: the owner asked whether the trick some recent language models use could help us. That trick is "looping": one block of layers is run several times, and each pass feeds its output back in as the next pass's input. The goal is a smaller model that is on par with the big MoGe-2 ViT-L. The owner thinks we may already be on par, and that smaller memory alone would still be worth publishing. This is a different question from Round 2 §2.6. That section asked whether a looped head could add scale accuracy, and the answer was no: it has the same Bayes risk as an untied head of equal capacity. Here the question is whether looping can keep ViT-L accuracy with fewer stored weights. Three research notes, one design note and three hostile reviews produced this section. Nothing was executed, trained or downloaded. Labels: MEASURED = repo path or paper table; DERIVED = arithmetic shown; SPEC = estimate.*

### 12.1 Direct answer

**Are we on par with a smaller model? No.** No student model of any kind has been trained in this project: not looped, not distilled, not adapted. The only smaller model measured is the released MoGe-2 ViT-B (104.7M parameters), and it is clearly behind ViT-L:

| Protocol (MoGe-2, released weights) | ViT-B | ViT-L | Gap (DERIVED) | Source (MEASURED) |
|---|---|---|---|---|
| 191-image composite, unknown camera (U), raw AbsRel | 0.1403 | 0.1216 | +15.4% | `research_reset/FOUNDATION_MODEL_COMPARISON.md:26-27` (E001) |
| Same composite, known camera (K), raw AbsRel | 0.1264 | 0.1012 | +24.9% | same |
| V5 common protocol, U, 5-domain geo-mean, raw | 0.1823 | 0.1608 | +13.4% | `V5_RECONNAISSANCE.md:420-427` |
| Zoom 1.5× \|Δ\|, U (E020, 95% CI) | 0.126 [0.106, 0.145] | 0.105 [0.085, 0.124] | +20% | `research_reset/E020_AUDIT_REPORT.md:26,30` |

- ViT-B is better or level only in individual cells: HAMMER U and K, DIODE-in, and KITTI K (0.0947 vs 0.0952).
- Even exact parity would only match ViT-L. It would not beat the established models, which is the owner's stated goal.

**Is looping useful? Only for stored size, and not proven even there.**
- Looping cuts the weights you store. It does not cut compute or latency.
- No published work applies a looped encoder to metric depth, or to a decoder that reads intermediate layers as MoGe-2's does.
- Every reported case of parity needed distillation from the big model plus partial untying.
- Verdict: looping is a possible second-stage arm if the declared goal is memory or checkpoint size. It is not the main route to "on par but smaller".

### 12.2 What looping buys and costs

Looping means K unique blocks are run 24/K times, giving 24 effective layers. Each pass costs a full block's compute.

**Formulas used (DERIVED):**
- Parameters per DINOv2 block: 12d² + 15d. That is 12.60M at d=1024 and 7.09M at d=768.
- Encoder FLOPs: 2·L·(12·N·d² + 2·N²·d), with N = 1801 tokens. This gives ViT-L 1.407 TFLOP, ViT-B 0.426 and ViT-S 0.136.
- Latency estimate: a two-point MPS fit, latency = 0.434 s/TF × encoder TFLOP + 0.182 s. It assumes both decoders cost the same, so values from it are rough.
- Weight sizes are fp32, which is how the Mac runs.

| Design | Unique encoder params | ≈Total with decoder | Encoder FLOPs vs ViT-L | MPS latency | fp32 encoder weights |
|---|---|---|---|---|---|
| ViT-L, 24 untied (teacher) | 304.4M | 331M (MEASURED) | 1.00 | 0.793 s (MEASURED) | 1.22 GB |
| ViT-L at 1200 tokens | 304.4M | 331M | 0.62 (0.867 TF) | 0.468 s (MEASURED, n=50) | 1.22 GB |
| ViT-B, 12 untied | 86.6M | 104.7M (MEASURED) | 0.30 | 0.367 s (MEASURED) | 0.35 GB |
| L-width looped, K=12 ×2 | 153.2M | ~180M | 1.00 | ~0.79 s | 0.61 GB |
| L-width looped, K=6 ×4 | 77.6M | ~104M | 1.00 | ~0.79 s | 0.31 GB |
| + per-loop LoRA, r = 8/16/32/64 | +3.1/6.3/12.6/25.2M | — | 1.01–1.06 unmerged | +1–6% | — |
| + per-loop LoRA, r = 512 (Bae's parity setting) | +201M | ~380M | — | — | more than ViT-L |
| ViT-B run twice ("D") | 86.6M | ~105M | 0.60 | ~0.55 s (fit) | 0.35 GB |

Sources for the MEASURED rows:
- Latencies: `DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/runtime.md`.
- ViT-L at 1200 tokens: `INVESTIGATION_REPORT.md` §D.8, D004 token sweep.
- LoRA arithmetic: 16·d·r parameters per block application × 24 applications. At r=512: 16·1024·512·24 = 201M.

**Compute.** A looped L-width model costs exactly the ViT-L FLOPs, whatever K is. Weight reads do not change this.
- One pass reads 1.22 GB of weights. At 100 GB/s or more of memory bandwidth, that takes 12 ms or less, which is 1.5% or less of 0.79 s (DERIVED).
- So a looped ViT-L would run at ViT-L speed, within about 2% (SPEC on bandwidth).

**Memory, the one real benefit.** E001 measured MPS fp32 inference:
- Peak MPS memory: 2.9 GB for ViT-B vs 3.8 GB for ViT-L (MEASURED).
- The 0.9 GB difference equals the fp32 weight difference, (331 − 104.7)M × 4 B = 0.905 GB (DERIVED).
- So weights are about 35% of ViT-L's peak (1.32/3.8).
- A K=6 looped encoder would therefore cut peak inference memory by roughly 0.9 GB, about 24% (SPEC; activations are not reduced).
- In training, looping shrinks weights plus Adam state from about 4.9 GB to about 1.2 GB (DERIVED, 16 B/param). Activation memory stays tied to the 24 effective layers.

**Decoder taps.** MoGe-2 reads encoder layers 6, 12, 18 and 24. It applies one shared final LayerNorm, a 1×1 projection per tap, and sums the four. The scale head reads the CLS token of the last tap (MEASURED, `third_party/moge_pinned/moge/model/v2.py`).
- K=6 ×4 lines the taps up with the end of loops 1–4, which is the cleanest fit.
- K=12 ×2 makes taps 6 and 18 come from the same tied block applied to different inputs.
- Whether tapped looped states keep the decoder working is untested anywhere (SPEC).

### 12.3 Evidence from the literature

Only numbers re-checked by hostile review 1 against the source tables are included.

- **ALBERT** (arXiv 1909.11942, Tables 2 and 4), trained from scratch:
  - Sharing all layers at E=768 keeps an average of 79.8 vs 82.3, i.e. 97% of the score at 3.5× fewer parameters (108M → 31M).
  - Sharing the FFN hurts most (79.5). Sharing attention only gives 81.6.
  - ALBERT-xxlarge beats BERT-large (88.7 vs 85.2) at 0.3× the speed. It wins by spending more compute, not by being cheaper.
- **Relaxed Recursive Transformers** (Bae et al., arXiv 2410.20672), converted from pretrained Gemma 2B:
  - Original model: average 61.7.
  - Strict 2× tying with Stepwise init (15B tokens): 51.7, which keeps 84% of the original (DERIVED).
  - Relaxed version (LoRA r=512, 60B tokens, plus distillation): 58.4. That is level with the *uptrained* full model (58.6) but 3.3 points below the original.
  - The r=512 relaxed model has 1.60B parameters vs 1.99B, a 1.24× cut. Figure 8 and Table 2 numbers come from different settings and should not be mixed.
  - The claimed 2–3× throughput is a theoretical estimate that needs batching with early exit. It does not apply to single-image inference.
- **Mixture-of-Recursions** (arXiv 2507.10524, Table 3), trained from scratch at equal FLOPs:
  - 2 recursions: 167M params, val NLL 2.8079.
  - Vanilla: 315M params, val NLL 2.7824.
  - Its speedups come from token routing, not from weight tying.
  - The main text lists uptraining as future work. Appendix F has up-training results, which were not read.
- **Saunshi et al.** (arXiv 2502.17416, Table 3):
  - 12⊗2 looped: perplexity 7.90 vs 7.40 for 24 untied layers at equal FLOPs.
  - Closed-book QA falls from 11.2 to 9.3, and to 6.7 for 4⊗6.
  - Looping helps reasoning tasks and hurts memorisation. Single-image depth leans on stored visual priors, so the memorisation penalty is the relevant one (SPEC).
- **MiniViT** (arXiv 2204.07154), trained from scratch with pretrained teachers:
  - Sharing alone costs 1.6–2.2 ImageNet points (Table 1).
  - Gains above the original model come from distilling a stronger teacher.
  - Sharing scheme: DeiT shares every 2 layers; Swin shares all layers within a stage.
  - COCO box AP: 46.5 with sharing only vs Swin-T's 48.1. Parity (48.6) needed weight transformation, weight distillation and detection-level distillation together (Table 6).
- **Raptor** (arXiv 2512.19941, Table 1): weight-tied blocks fitted to frozen DINOv2 ViT-B.

  | Model | NYUv2 linear-probe RMSE | ADE20k mIoU |
  |---|---|---|
  | Raptor k=2 | 0.648 | 39.6 |
  | Raptor k=3 | 0.618 | 43.0 |
  | Raptor k=4 | 0.607 | 43.6 |
  | Untied DINOv2 ViT-S | 0.600 | 44.6 |
  | DINOv2 ViT-B (teacher) | 0.578 | 47.5 |

  - Every k is level with or worse than the cheaper untied ViT-S.
  - Parameter count is not reported.
- **reViT** (arXiv 2610.12448v1, Oct 2026): a single-version preprint, author names unverified.
  - Supervised: reViT-L stores 40.9M parameters vs DeiT III-L's 304.4M. ImageNet 83.8 vs 84.1 at about equal FLOPs.
  - Using one expert collapses B/16 to 76.4, so partial untying is essential.
  - Distilled from DINOv2-B, NYU RMSE:
    - E=8 matches the teacher: 0.554 vs 0.567 linear, 0.483 vs 0.486 MLP.
    - E=4 does not: 0.491 vs 0.486 MLP.
  - ADE20k drops 1.7–2.9 mIoU.
  - These are frozen probes reading only the final layer, in-domain.
- **Caution on probes.** Linear-probe NYU RMSE compresses capacity gaps.
  - DINOv2 ViT-S vs ViT-B differ by only 3.8% on Raptor's probe.
  - MoGe-2 ViT-B vs ViT-L differ by 21.8% on NYU raw metric AbsRel.
  - Raptor and reViT report different teacher RMSE (0.578 vs 0.567), so their numbers must never be compared with each other.
- **Not found:** any looped or shared-weight encoder for monocular metric depth. Recurrence in the depth literature sits in decoders (R-MSFM, RAFT-style refiners).

### 12.4 Candidate students compared

| Candidate | Params | Encoder FLOPs vs L | MPS latency | Expected gap to ViT-L (raw U) | Cost, 1M-sample pilot (SPEC, A100 bf16 at 125 TF/s) | Verdict |
|---|---|---|---|---|---|---|
| 0. ViT-L at 1200 tokens (no training) | 331M | 0.62 | 0.468 s (MEASURED) | 0.1261 vs 0.1277 at 1800 tokens, n=50 (MEASURED): noise-level | none | **Bar to clear first.** Re-measure on the composite and dev split |
| A. ViT-B distilled from ViT-L (init: released ViT-B) | 105M | 0.30 | ~0.37 s | +5–12%, confidence low–medium; parity unlikely | ~2.9 h with cached teacher outputs (3 × 0.426 TF per sample) | **Main path** |
| B. ViT-S distilled (init: released ViT-S, 35M) | ~35M | ~0.10 | not measured | +12–30%, confidence medium | ~4 h | Measure the released baseline first |
| C. Relaxed-recursive ViT-L, K=12×2 or 6×4, SVD-LoRA r≤64 | ~104–205M | 1.00–1.06 | ~0.79 s | **Unknown; no transferable evidence** | ~12.5 h (teacher tap features needed online) | Memory-only arm, after A |
| D. ViT-B run twice | 105M | 0.60 | ~0.55 s (fit) | Unknown | ~9 h | Long shot; dominated by ViT-L at 1200 tokens unless it beats 0.1261 |

Notes on the table:
- **A and B gap basis:**
  - Depth Anything V2 Base students are 2–9% behind on affine metrics (Table 2) and 7–13% behind after metric fine-tuning (Table 4).
  - UniDepthV2 Small loses about 20 δ1 points on ETH3D, TUM and Sintel.
  - In our case, scale dominates the gap: about 70% of it, on an oracle split that review 2 shows is not additive. Distillation transfers scale worst; DA3 Table 11 shows the teacher did not help metric scale.
- **C:** the only parity-level relaxed recipe (r=512) has no parameter saving at d=1024 (§12.2).
- **D:** it is not compression. It is ViT-B spending twice the compute. ViT-B at 2400 tokens already barely moves (0.1419 vs 0.1441, n=50, MEASURED), which suggests extra compute does not fix ViT-B (SPEC).
- **Licence:** MoGe-2 code is MIT (`third_party/moge_pinned/LICENSE`, MEASURED). The Hugging Face card gives the weights as CC BY-NC-SA 4.0 (not verified locally). Students initialised from MoGe weights inherit this. Whether a student trained only on teacher outputs inherits it is legally unsettled. A DINOv2-initialised student is the clean alternative (Apache-2.0, unverified here).

### 12.5 Recommended ladder with kill rules

**Before any run:**
- Build dev and confirmation splits with scene-group IDs and pass `depthModelMax/v5/selection.py::check_disjoint`. The 191-image composite is built only from exposed datasets (AGENTS.md §10), so it cannot rank candidates.
- Re-measure released ViT-B, ViT-L at 1800 tokens and ViT-L at 1200 tokens on dev, and express every threshold relative to those dev baselines.
- Write the thresholds to a hashed file and record `code_identity()`.

**Parity test (pre-registered).** Parity means non-inferiority:
- The upper 95% bound of the scene-bootstrapped paired log-ratio of AbsRel (student/teacher) must be ≤ log 1.02. This applies to U and K, on dev and on the V5 geo-mean.
- No domain may be flagged worse than +10%.
- Compute power first from the per-image E001 records. If a 2% margin cannot be resolved, enlarge the cohort or register a wider margin. A point estimate never counts as parity.
- Zoom |Δ| is reported but is not a gate. The E020 CIs overlap, so 191 images cannot resolve a 0.01 difference.

**S0. Scale-transplant ceiling** (Mac, possibly no inference at all)
- First check whether `research_reset/experiments/E001_foundation_diagnostics/records_moge2_vit{b,l}.jsonl` (sample_id, log_scale_pred, y*) are enough to compute it offline.
- Otherwise run it with both models loaded, using matched normalisation. The target is log s*_B = log median(D_L) − log median((z+t)_B) over valid pixels. D_L is the teacher's prediction, never ground truth.
- Expect regressions on HAMMER and DIODE-in, where ViT-L's scale is worse.
- **Kill rule:** if the transplant does not bring ViT-B within 5% of ViT-L on dev, scale-only distillation cannot reach parity. Skip S1 and go to S3. S0 success is only a ceiling.

**S1. Scale-head distillation** (Mac)
- Cache the ViT-B CLS token and teacher scalars: about 31 MB for 10K images (DERIVED, 768 × 4 B × 10K). Labelling takes about 3.25 h (10K × 1.17 s, DERIVED).
- Set step and time limits before launch.
- **Kill rule:** the dev gap must fall to +8% or less. Any domain beyond +10% (by bootstrap bound) blocks the result. V4-A1 is the precedent: it won KITTI and lost ETH3D (0.2943).

**S2. Released MoGe-2 ViT-S baseline** (Mac, inference only, ~140 MB download within budget)
- This runs independently of S0/S1.
- **Kill rule:** drop B if it is worse than +25% on dev. This threshold is registered before measuring.

**S3. ViT-B distillation pilot (A).** **BLOCKED: needs owner authorization for Lambda with a stated A100-hour cap.**
- Needs a named unlabelled image pool: licence, size, overlap checks against every exposed set, and any terms the owner must accept.
- **Kill rule:** kill if the pilot closes less than 30% of the dev gap, or if any domain regresses.

**S4. Looped arm (C, K=6×4 first).** Run only if the owner declares memory as the objective, and only after S3.
- **Kill rule:** kill unless it beats the S3 distilled ViT-B at equal GPU-hours **and** shows a measured peak-memory reduction (fresh process per model).
- D also requires beating ViT-L at 1200 tokens with measured latency ≤0.69× ViT-L.

**S5. Multi-teacher scale ensembling** (Round 7: about −5% realistic, −11% ceiling, SPEC), gated on F-D0. It is the only route here aimed at *beating* ViT-L.

**Reporting:** report every result on an accuracy × latency × parameters × peak-memory frontier, against ViT-L at 1800 and 1200 tokens, released ViT-B and distilled ViT-B.

### 12.6 Corrections from the hostile review that changed the conclusions

1. **Memory reversed.** The draft said looping "barely changes peak MPS memory", based on D004's 7.04 vs 6.83 GB pooled-allocator figures. E001's per-model 2.9 vs 3.8 GB is the cleaner measurement, and its 0.9 GB difference equals the fp32 weight difference. On it, weights are about 35% of peak. Memory is therefore looping's one defensible benefit. Re-measure before claiming it.
2. **New free baseline.** ViT-L at 1200 tokens measured 0.1261 vs 0.1277 at 1800 tokens, at 0.59× latency (n=50) and with no training. It dominates D and sets the bar for every student.
3. **D relabelled.** D is "ViT-B with 2× compute", not compression.
4. **Looped gap estimates withdrawn.** "+3–10% / +8–20%" mapped LLM accuracy retention onto AbsRel, which are different units. C and D are now "unknown". The only parity-level relaxed recipe (r=512) saves no parameters at d=1024.
5. **reViT corrected.**
   - E=4 NYU RMSE is 0.552 linear and 0.491 MLP. Only E=8 matches the teacher.
   - reViT-S costs 8.6 GFLOPs. The L/16 row is E=4.
   - Authors are unverified.
   - Frozen-probe results do not transfer to metric AbsRel.
6. **Zoom values.** 0.126/0.105 (E020) and 0.124/0.103 (E001) come from two experiments; they are not a conflict. Their CIs overlap, so zoom is no longer a gate.
7. **DAv2 parity narrowed.** Parity was shown for ViT-L from ViT-G, on affine-invariant depth, with a synthetic-only teacher. A Base student vs the teacher on NYU is +11%. DAv2 says nothing about metric parity.
8. **S0 kill routing fixed.** Failure now routes to S3, not S2.
9. **Cost of A halved.** With a cached teacher, A costs about 2.9 GPU-h per 1M samples, about 4.4× cheaper than C.
10. **S1 target and storage redefined.** The target is a scalar from matched normalisation, and S1 needs about 31 MB, not 8 GB.
11. **Kill rules moved off the exposed composite** onto a dev split, with a pre-registered non-inferiority test and a power check.
12. **Smaller items.**
    - Rank-512 relaxed Gemma is 1.60B.
    - MoR uptraining is covered in Appendix F (not read).
    - MiniViT sharing scheme corrected, and it was trained from scratch.
    - Raptor k=4 vs ViT-S is described as "level or worse".
    - Which ViT-L checkpoint E001 used (326M vitl or 331M vitl-normal) is unverified.
    - Still unverified: MDEQ, RD-ViT and MoGe-2 paper ablation values.
    - All GPU stages are blocked pending authorization.

Repo files cited:
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/FOUNDATION_MODEL_COMPARISON.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/E020_AUDIT_REPORT.md
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/FAILURE_MODE_ANALYSIS.md
- /Users/Shared/Code/Projects/VisualOdometry/V5_RECONNAISSANCE.md
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md (§D.8)
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/runtime.md
- /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/third_party/moge_pinned/moge/model/v2.py
- /Users/Shared/Code/Projects/VisualOdometry/research_reset/experiments/E001_foundation_diagnostics/records_moge2_vit{b,l}.jsonl

---

## Round 13 (2026-12-23): more intelligence per parameter — compact models on the same data

*Context: the owner asked for a brainstorm on how a model that is smaller in memory, and ideally in compute, could match the big models on the same data. Any method was allowed: distillation, pruning, quantization or a new architecture. This round collects 32 ideas from seven lenses: quantization, pruning, factorization, distillation, backbone choice, token budget and inference-time tricks. Each idea had one hostile review. Nothing here was run. Every number is labelled MEASURED (repo path or paper and table), DERIVED (arithmetic shown) or SPEC. Probabilities are subjective SPEC.*

### 13.1 Bottom line

**Facts that decide the ranking**

- **Weights.** ViT-L is 331M params: 1.324 GB in fp32 and 0.662 GB in fp16 (DERIVED). ViT-B is 104.7M params: 0.419 GB in fp32 (DERIVED). Parameter counts are from research_reset/experiments/E001_foundation_diagnostics/summary.txt.
- **Accuracy gap** (MEASURED, E001, 191-image exposed composite). Raw AbsRel for ViT-B vs ViT-L is 0.1403 vs 0.1216 with an unknown camera (U, +15.4%) and 0.1264 vs 0.1012 with a known camera (K, +24.9%).
  - About 70% of the U gap is global scale (DERIVED: 1 − 0.0056/0.0187).
  - The scale errors of B and L are correlated, corr 0.72 pooled (MEASURED, E001).
- **Peak memory on the Mac** (MPS driver max, MEASURED, E001): 3.8 GB for L and 2.9 GB for B.
  - The part that is not weights is about 2.48 GB for both models (DERIVED: 3.8 − 1.324 and 2.9 − 0.419).
  - So the 0.9 GB difference between B and L is all weights. The rest does not scale with width or depth.
  - MoGe-2's own Table B.3 (A100, MEASURED in the paper) gives 1.7 GB peak in fp32 and 0.96 GB in fp16 at 1200 tokens. There, weights are about 77% of peak.
  - The ~2.5 GB on the Mac is therefore probably allocator or driver overhead, not model activations (SPEC). Until tensor-level peak is measured, compressing weights can cut the Mac driver peak by at most about 35%.
- **Free baseline** (MEASURED, E001): ViT-L at 1200 tokens gives U 0.1189 at 0.48 s, against 0.1216 at 0.80 s at 1800 tokens. Under K it is 2.1% worse: 0.1071 vs 0.1049 (MEASURED, D004).
- **Missing prerequisite.** No scene-grouped dev split exists yet (Round 12 §12.5). The 191-image composite and the n=50 runs are exposed data, so they cannot rank candidates.

**The answer**

The most reliable way to get "smaller in memory and on par with ViT-L" is not a new architecture. It is **ViT-L itself, quantized**:

- fp16 activations
- int8 weights, then int4 if they hold up
- optionally run at 1200 tokens

This needs no training data at all, so the "same data" condition holds by construction.

- **Weights:** 0.33 GB in int8, 0.25x of fp32 ViT-L and below fp32 ViT-B's 0.42 GB (DERIVED: 331M × 1 B). Int4 GPTQ gives about 0.23 GB (DERIVED, see 13.2).
- **Odds of staying within 2% of fp32 ViT-L under both U and K:**
  - int8 with fp16 activations: about 85% (SPEC)
  - int4 PTQ: about 30% (SPEC; see the QuartDepth evidence in 13.6)
  - int4 after GPU QAT: about 60% (SPEC)

A model that is **genuinely smaller in architecture**, with fewer FLOPs as well, is about a **1-in-4 bet at best**. The best candidate is ViT-L pruned to about 180M params (0.56x FLOPs) and healed by distillation:

- P(within 2%) about 20–25% (SPEC), or about 30% if committee scale labels pass their test.
- It needs GPU authorization.
- It depends on keeping global scale intact.

A distilled ViT-B (0.30x FLOPs) has about a 10% chance on its own (SPEC).

**Novelty:** compressing MoGe-2 ViT-L gives a smaller copy of an existing model, not a model that beats it. Only the committee-scale route (C4.4) aims above ViT-L. Any model derived from MoGe-2 weights inherits CC BY-NC-SA (Round 12; not verified locally).

### 13.2 The recipe, step by step

**Stack A: the main deliverable. Mac only, no training.**

1. **Build the scene-grouped dev split** (check_disjoint) before measuring anything.
2. **Half precision (C1.1).**
   - MoGe-2 `infer()` already defaults to `use_fp16=True`: autocast fp16 around `forward`, outputs cast to fp32 afterwards (MEASURED in code, research_reset/third_party/moge_pinned/moge/model/v2.py l.278, l.284).
   - The repo's evaluation passes `use_fp16=False` (evaluation/dev_eval.py:66, prep/checks.py:105). So E001 is fp32.
   - Keep the CLS scale MLP in fp32. That needs a code change, because by default it runs inside the fp16 region.
   - Weights drop to 0.66 GB.
3. **Weight-only int8 per output channel (C1.2)** on all 24 blocks' Linears. Keep the patch embedding, the 1x1 tap projections, the decoder and the CLS head in fp16.
4. **Int4 GPTQ, g64–g128, with 128 unlabelled calibration images, if int8 passes.**
   - Block Linears (about 301M) take 301M × 4.5/8 = 0.169 GB.
   - The fp16 rest (about 30M) takes 0.06 GB.
   - Total about 0.23 GB, 0.17x of fp32 L (DERIVED).
5. **Token budget of 1200** (C5.3/C6.1 merged), only if it passes non-inferiority under both U and K. It cuts FLOPs to 0.62x (DERIVED: 0.867/1.407 TF) and latency to 0.60x (MEASURED: 0.48/0.80 s).

Expected results for Stack A:

- **Peak memory:** about 2.8 GB on the MPS driver metric (DERIVED: 2.48 + 0.33). On an A100-like runtime it would be about 1 GB or less, by analogy with B.3's 0.96 GB in fp16 (SPEC).
- **Compute:** unchanged at 1800 tokens. PyTorch MPS has no int kernels, so weight-only quantization gives no speedup. Real int4 kernels (MLX, Core ML, torchao) are not installed (MEASURED: pip list shows only torch 2.8.0).

**Stack B: the research route ("more intelligence per parameter"). Needs GPU.**

1. Run the Mac block-skip sensitivity sweep (C7.4/C2.1).
2. Drop about 6 of the least-sensitive non-tap blocks and halve MLP width in the remaining 18.
   - About 180M params (DERIVED: 331 − 75.6 − 75.5).
   - Optionally rank units by separate scale and shape Fisher importance (C2.3), as an ablation only.
3. Remap the decoder taps to the nearest surviving blocks. Keep the block that feeds the CLS scale path.
4. Heal by distillation from the frozen fp32 ViT-L: outputs, log-scale and tap features (C4.3 and C4.2 loss terms).
5. If F-D0 passes, replace the log-scale target with the committee scale (C4.4).
6. Quantize the result: int8, or int4 QAT reusing the same distillation loop.

Expected results for Stack B:

- **Weights:** 0.18 GB in int8 and about 0.10 GB in int4 (DERIVED: 180M × 4.5/8).
- **Encoder FLOPs:** 0.56x at 1800 tokens. At 1200 tokens about 0.33x (DERIVED: per block (8/12 + 0.195)/(1 + 0.195) = 0.721; × 0.75 for 18 of 24 blocks; × 0.616 for the token cut).
- **What it must beat:** int8 ViT-L (Stack A) and distilled ViT-B (Stack C) at equal measured memory.

**Stack C: the reference student. Needs GPU.**

- Distilled ViT-B (Round 12 arm A / C4.3) + multi-tap scale head (C4.1) + committee labels (C4.4) + int8.
- Weights 0.105 GB; FLOPs 0.30x (DERIVED).
- P(within 2%) about 10%, or 20–25% if F-D0 passes (SPEC). Label distillation copies the teacher's scale bias.

**How the pieces combine**

- Quantization and the token budget stack with everything.
- Pruning stacks with distillation and with QAT, and they share one teacher pipeline.
- Low-rank (C3.1), Monarch (C3.3) and width pruning overlap. Use at most one of them, chosen with the Mac frontier test (C3.5).

### 13.3 Ranked idea table

Gaps are relative raw U AbsRel against fp32 ViT-L at 1800 tokens, all SPEC unless stated otherwise. Memory figures are weights only unless stated otherwise.

| Rank | ID | Idea | Memory effect | Compute effect | Expected gap | Verdict | Cheapest test |
|---|---|---|---|---|---|---|---|
| 1 | C1.1 | fp16/bf16 ViT-L with an fp32 scale head | 0.66 GB (DERIVED) | FLOPs 1.0x | <0.5% | KEEP (baseline floor) | Paired fp32 vs fp16 on 50 dev images, ~5 min |
| 2 | C1.2 | Weight-only int8, then int4 GPTQ | 0.33 / ~0.23 GB (DERIVED) | ≤1.5% latency; none on MPS | int8 <1%; int4 +5 to +11% | KEEP (best memory path) | RTN fake-quant W8 and W4 g128, then GPTQ, <1 h |
| 3 | C2.5 | Rule: score every arm on measured peak memory and latency, against ViT-L@1200 and fp16 L | Rule, not a model | Rule | n/a | KEEP (governs all) | Per-module tensor and driver peak profile |
| 4 | C3.5 | Matched-parameter frontier: factorized L vs dense B/S | Diagnostic | Diagnostic | n/a | KEEP | Plot training-free variants with int8 L, L@1200, ViT-B |
| 5 | C7.4 | Prune ViT-L: drop blocks, halve MLP, distil to heal | ~180M, 0.72 GB fp32 (DERIVED) | 0.56x FLOPs (DERIVED) | +2 to +8% after heal | KEEP (best structural arm) | Identity block-skip sweep, ~15 min |
| 6 | C4.4 | Committee scale labels (MoGe-2 L, DA3-Metric-L, UniDepthV2-L, Depth Pro) | Student only | None at inference | −3 to +8% if F-D0 passes | KEEP (only route above L) | F-D0 leave-one-domain-out, offline |
| 7 | C4.3 | Label distillation of L into ViT-B | 0.42 GB fp32 (MEASURED count) | 0.30x FLOPs | +5 to +12% | KEEP (main student path) | Mac pilot vs GT control on 5K images |
| 8 | C4.1 | Multi-tap scale head on ViT-B trained on L log-scale | +4.7M params | Negligible | Ceiling ≤4.6% (DERIVED, optimistic) | KEEP (first cheap step) | S0 transplant, then ridge probe |
| 9 | C3.1 | Activation-aware low-rank MLPs (AAFM) | r=384: ~224M, 0.90 GB fp32 (DERIVED) | 0.73x FLOPs (DERIVED) | +3 to +12% free; +1 to +5% healed | KEEP | Energy sweep {99,98,95,90%} with plain-SVD control |
| 10 | C5.1 | DINOv3-B backbone under MoGe-2 decoder, distilled | ~105M, 0.42 GB (DERIVED) | 0.22x at 1378 tokens (DERIVED) | +3 to +10% | KEEP (strains "same data") | Frozen-head race, 4 encoders, ~4–5 h |
| 11 | C2.1 | Block skip sweep, then depth pruning | 8 blocks: 230M (DERIVED) | 0.67–0.75x | ≤4 blocks for parity | WEAKEN (diagnostic) | Same sweep as C7.4 |
| 12 | C2.2 | Minitron width pruning to ViT-B size, distilled | T2 ~95M; peak ~2.9 GB, not 1.6 (DERIVED) | 0.31x | +5 to +12% | WEAKEN (GPU after S3) | Importance scoring, forward only |
| 13 | C2.3 | Scale-aware Fisher importance | None | None | Unknown | WEAKEN (ablation inside C7.4/C2.2) | Jaccard of F_scale vs F_shape |
| 14 | C1.3 | Per-block sensitivity / mixed precision | Saves ~80 MB vs int4 | None | n/a | WEAKEN (32-min sweep only) | 24-block int3 sweep |
| 15 | C1.4 | QAT self-distillation int4/int3 | 0.186 GB int4 | None | int4 0–2% | WEAKEN (rescue if M3 fails; ternary killed) | Short int3 QAT pilot on GPU |
| 16 | C1.5 | W8A8 / W4A8 integer inference | Activations 8-bit | Compute only on int hardware | W4A8 KITTI +30% (MEASURED, QuartDepth T2) | WEAKEN (simulation only) | Fake-quant W8A8 + SmoothQuant, ~1 h |
| 17 | C5.3+C6.1 | Token-budget sweep 600–1800 (merged) | ~0 on weights | 0.62x at 1200 (DERIVED) | U ~0%, K +2.1% at 1200 (MEASURED) | WEAKEN (compute bar, not memory) | Fresh-process sweep, U and K |
| 18 | C6.4 | Static truncation of top blocks | 18 blocks: 255M (DERIVED) | 0.75x | +2 to +6% healed | WEAKEN | Ridge remap of layer-18 CLS |
| 19 | C3.3 | Dense-to-Monarch MLPs | b=4: ~230M | 0.74x (DERIVED) | Unknown | WEAKEN | Projection error + MPS bmm benchmark |
| 20 | C4.2 | Stitch ViT-B taps into L decoder (shape only) | ~116M | ~B | Unknown | WEAKEN (diagnostic; CLS unmapped) | Ridge stitch on ~300 images |
| 21 | C6.5 | Profile decoder, then slim | ≤27M params | Unknown | +0 to +2% | WEAKEN (profile only) | Per-module profile |
| 22 | C3.2 | Shared SVD basis across adjacent blocks | −10% (fc1) / −25% (QKV) vs per-layer SVD (DERIVED) | As C3.1 | Unknown | WEAKEN (extra column in C3.1) | Whitened error, no inference |
| 23 | C5.4 | ViT-S/S+ trunk with a large scale head | 0.14–0.20 GB | 0.10x | +12 to +30% | WEAKEN (frontier point) | ViT-S teacher-scale transplant |
| 24 | C4.5 | ViT-S via ViT-B teaching assistant | 0.14 GB | ~0.10x | +12 to +30% | WEAKEN | Round 12 S2 + scale probe |
| 25 | C5.2 | ConvNeXt / hybrid backbones | ConvNeXt-B 89M | FLOPs, not accuracy | +15 to +35% | WEAKEN (one cell in C5.1 race) | Add ConvNeXt-B to race |
| 26 | C6.2 | Tiny low-res scale branch + cheap shape model | ~127M | ~0.31x | +6 to +12% | WEAKEN (transplant diagnostic only) | Low-token L scale onto B shape |
| 27 | C7.1 | Low-res L scale pass + compact shape net | 0.47 GB with int8 L | 0.21x | +2 to +6% | WEAKEN (dominated by int8 L) | 257/400/600-token sweep |
| 28 | C7.2 | Hardness-gated cascade | Up (1.74 GB fp32) | 0.76x at f=0.3 (DERIVED) | Oracle −3.4% (DERIVED) | WEAKEN (offline only) | Oracle curve from E001 jsonl |
| 29 | C7.3 | Born-again rounds with GT anchor | Same as student | Same | 0 to −3% per round | WEAKEN (after S3 only) | Gen-2 vs gen-1 scale head |
| 30 | C2.4 | One-shot 50% / 2:4 sparsity (Wanda) | 0 on MPS | 0 on MPS | +3 to +15% | WEAKEN (15-min redundancy diagnostic) | Wanda 30/50/2:4 |

### 13.4 Killed ideas

- **C1.6 Non-uniform codebooks and entropy coding.** Entropy coding only shrinks storage and download size, not runtime memory. There is no MPS LUT kernel, and coremltools is absent. At most it is one extra k-means row in the C1.2 harness.
- **C3.4 Attention-only weight sharing (MiniViT).** It saves 0.20 GB fp32 (DERIVED: 12 × 4.19M), less than a third of free fp16 storage (0.66 GB). It changes FLOPs not at all (1.00x) and needs full GPU distillation. It fails its own arm-level rule even at zero accuracy loss.
- **C3.6 Factorized patch and position embeddings, hypernetworks.** The maximum saving is about 2.0M params, 0.6–0.7% (DERIVED: 602,112 + 1.40M). There is no ViT-scale hypernetwork evidence for dense prediction.
- **C6.3 Token merging with reconstruction (ToMe/Expedite).** It saves no memory, needs about a day of code to fork the MoGe forward, and has to beat free token reduction. The Expedite evidence comes from in-domain relative-depth models with no scale head.
- **C7.5 Scale retrieval tables and offloaded MoE.**
  - Retrieval repeats the place-memorisation failure seen in K23 (R=0.405) and C1 (Hypersim 0.072 vs MoGe-2 0.056).
  - Learned routers are 32.5% / 31.6% worse than labelled routing (REASONED_IDEAS.md:2013).
  - A 1M × 384-d fp16 table is 768 MB, which is larger than ViT-B's weights (DERIVED).
- **Ternary arm of C1.4.** It saves about 0.12 GB over int4 (DERIVED: 0.186 − 0.065), there is no dense-depth ternary evidence, and it costs GPU time at ViT-L scale.
- **Knapsack mixed-precision deployment (C1.3).** The gain is about 80 MB against a peak of 1.4–2.7 GB, and there is no mixed-bit kernel.
- **Vim/VMamba/EfficientViT/Hiera exploration (C5.2).** No pretrained checkpoint has published zero-shot metric depth results.

### 13.5 Experiment ladder

All accuracy claims use the dev split and paired scene-bootstrap tests. Non-inferiority means the upper 95% bound of the paired log-ratio is at most log 1.02 under both U and K, with no domain worse than +10%. Record `code_identity()` for every run.

**Mac only, inside the V5 local-inference scope**

- **M0 (1–2 h, gating).**
  - Build the dev split.
  - Profile ViT-L and ViT-B at 1200 and 1800 tokens on 20 dev images. Record tensor-level memory (current_allocated per module) and driver peak, plus latency for the encoder, projections, decoder, heads and solver.
  - Decision: if tensor-level non-weight memory is under 0.6 GB, report memory as weights plus measured activations, and treat the driver figure as overhead.
- **M1 (~5 min).** fp32 vs fp16 autocast with an fp32 CLS head, 50 dev images.
  - Kill: an upper bound above log 1.005 or any NaN/inf means moving layers back to fp32, starting with the head.
  - If more than the head plus 2 blocks must stay fp32, use bf16.
- **M2 (~1.5 h).** RTN fake-quant W8 per channel and W4 g128, plus the 24-block int3 sensitivity sweep (32 min). Report log-scale change separately and keep a separate outdoor cell.
  - W8 above log 1.01 means a bug or outlier channels.
  - W4 RTN above +10% means go straight to GPTQ.
- **M3 (~30 min).** GPTQ int4 g128 with 128 dev-train calibration images, CLS path and last block in fp16.
  - Kill int4 PTQ if the upper bound is above log 1.05, or any domain is above +10%, or mean |Δ log-scale| is above 0.02.
  - It must also beat released ViT-B and ViT-L@1200 on the same images.
- **M4 (1–2 h).** Token sweep: ViT-L at 600/900/1200/1800 and ViT-B at 1800, under U and K.
  - Kill the 1200 lever if its upper bound is above log 1.02 under U or K.
  - Drop settings below 1200 if 900 is worse than +5%.
- **M5 (~1 h).** Structure diagnostics:
  - identity block-skip sweep: 24 single skips plus windows of 4 and 8
  - AAFM low-rank sweep with a plain-SVD control and a shared-basis column
  - Monarch projection error plus an MPS bmm microbenchmark
  - the C3.5 frontier

  Kill rules:
  - Kill pruning if fewer than 4 blocks can be removed singly at under 2% raw U, or if greedy removal of 6 blocks costs more than +10% before healing.
  - Kill low-rank if the gap is above +5% at a 20% encoder cut.
  - Kill Monarch if it loses on whitened error and its MLP speedup is under 1.2x.
- **M6 (0–4 h).** Scale diagnostics:
  - C7.2 oracle routing from the E001 jsonl files (no inference)
  - S0 transplant (may need re-inference, because the records lack per-pixel maps)
  - F-D0 committee test, which needs about 4–6 GB of teacher downloads (SPEC) plus possibly about 1.7 GB of MoGe re-downloads. Check the ledger and budget first.

  Kill committee scale if it does not improve ViT-L's own dev AbsRel by at least 3% (leave-one-domain-out, upper bound below 0).
- **M7 (4–5 h, optional).** Frozen-head race: DINOv2-B, DINOv2-L, DINOv3-B, DINOv3-S+ and ConvNeXt-B.
  - The owner must personally accept the gated DINOv3 licence.
  - The owner must also decide whether a different pretraining set breaks "same data".
  - Kill if DINOv3-B closes less than 50% of the B-to-L gap, or is worse than DINOv2-B on scale.
- **M8 (~1 h, low priority).** Fake-quant W8A8 with SmoothQuant and fp16 attention. Kill above log 1.03 or any domain above +10%. Build no backend.

**GPU: each step needs explicit owner authorization with an A100-hour cap**

- **G1.** Distil into ViT-B (Round 12 S3 arm A). About 2.9 A100-h per 1M samples with a cached teacher (DERIVED, Round 12). Kill if it closes less than 30% of the dev gap.
- **G2.** Stack B heal of the 180M pruned L. About 3–5 A100-h per 1M samples (SPEC), with the same data, steps and seeds as G1.
  - Kill if it is not at least 5% better than G1.
  - Also kill if it fails non-inferiority and does not beat int8 L at equal memory.
- **G3.** Int4 then int3 QAT self-distillation, only if M3 failed. About 9.3 A100-h per 1M samples plus the teacher pass (DERIVED: 4.2e18 / 125e12 FLOP/s). Kill if int3 recovers less than 50% of its PTQ gap.
- **G4.** Committee labels inside G1/G2, only if F-D0 passed.
- **G5.** DINOv3-B student, only if M7 passed and the owner accepts the caveats. Final non-inferiority test; otherwise report it as a frontier point.

### 13.6 Corrections from review

**Quantization**

- **MoGe-2 fp16 default.** `infer()` already uses fp16 autocast by default, and the scale head runs inside it. An fp32 head is a code change. The E001 memory figure is MPS driver max, not tensor peak (v2.py l.278, l.284).
- **QuartDepth for a metric model.** The relevant row is Metric3D ViT-L in Table 1, not Depth Anything in Table 2. W4 OBS gives NYU 0.070 vs 0.067 (+4.5%) and KITTI 0.060 vs 0.054 (+11%) (MEASURED, arXiv 2503.16709). Expect +5 to +11% for int4 PTQ, worst outdoors.
- **QuartDepth Table 3 latencies.** The 584 → 223.5 → 167.9 ms figures come from an emulator of the authors' own 28 nm RTL accelerator. They are not measurements on real hardware.
- **FTerViT.** Ternary DeiT-S is 77.47% at 5.81 MB. The 82.43% at 6.09 MB figure is DeiT-III-S at 384 px with W2A8 (arXiv 2605.21171).

**Memory and pruning**

- **Activation memory does not scale with width.** E001 shows the same ~2.48 GB of non-weight peak for B and L.
  - The width-pruned T2 peak is about 2.9 GB, not 1.6 GB.
  - The claims "ViT-L@1200 ≈ 2.97 GB" and "T2@1200 ≈ 1.2 GB" are unsupported.
  - ViT-L@1200 peak has not been measured.
- **Mac mini-heal for C2.2 is not feasible as written.** Refitting LayerNorms needs backprop through the encoder. A T1 tap cache takes 7.4 MB per image, so 5K images would be 37 GB, above the 30 GB cap (DERIVED).
- **CSR storage.** 50% unstructured CSR (fp16 values + int16 indices) costs 2 B per original weight. That is 0.5x of fp32 and equal to fp16 dense, not "the same as fp32".
- **Basis Sharing.** The shared basis is input-side. For an fc1 pair the cost is 9216r vs 10240r (−10%) and for Q/K/V 3072r vs 4096r (−25%), not −40% (DERIVED). The 60–120M saving is withdrawn.
- **arXiv 2607.01987.** "Layer 21" was not found. The abstract says geometric precision peaks at intermediate layers. The "BI does not transfer" claim had no identifiable source.
- **arXiv 2610.15005.** It reports less than 1% relative *accuracy* loss after removing 20% of DINOv2 blocks.

**Token budget**

- **MoGe-2 Table B.3** was measured on an A100: 0.96 / 1.7 GB (fp16 / fp32) at 1200 tokens and 1.1 / 2.1 GB at 2500 tokens. Token cuts therefore barely change memory there.
- **KITTI at 1200 tokens.** Raw AbsRel "improves" (0.1044 vs 0.1203) but aligned AbsRel worsens (0.0481 vs 0.0450, +6.8%). The raw gain is a scale accident (MEASURED, D004, n=10).
- **The 31–51 ms figure** is the repo's solver plus the added heads' statistics, not the MoGe-2 decoder. The decoder's share of latency has not been measured.

**Distillation and scale**

- **C4.1.** B/L scale errors correlate at 0.72, and on DIODE-indoor ViT-B beats ViT-L (0.1636 vs 0.1946). Copying L's scale will hurt that domain, and the 4.6% ceiling is optimistic.
- **C4.2.** The stitch leaves the 1024-d final CLS unmapped (v2.py:204), so it tests shape only.
- **Distill Any Depth.** The paper does not state the architecture of its Table 5 student. "Same-size student beats teacher" is unsupported.

**Backbones**

- **Metric3D v2 Table III, matched CSTM_image rows.** ConvNeXt-L vs ViT-L is 0.268 / 0.144 / 0.342 vs 0.093 / 0.185 / 0.357 (DIODE-in / iBims / ETH3D). So ConvNeXt is not uniformly worse.
- **DINOv3-B FLOPs at N=1378** are 0.304 TF (0.22x), not 0.32 TF (DERIVED). The Table 14 NYU metric is probably RMSE but is unconfirmed.

**Inference-time tricks**

- **Cascade cost (C7.2).** Measured latency for B is 0.46x of L, not 0.30x. Full-L escalation at f=0.3 therefore costs 0.76x (DERIVED).
- **BAN CIFAR-10, full Table 1** (arXiv 1805.04770):
  - DenseNet-112-33: 3.84 → 3.61
  - DenseNet-90-60: 3.81 → 3.50
  - WRN-28-5: 4.13 → 4.03 (improved)
  - DenseNet-80-120: 3.37 → 3.54
  - WRN-28-10: 3.77 → 3.86 (worse)

**Unverified citations.** MuyBridge, RepQ-ViT, ERQ, arXiv 2611.37100, SPA-Q, QSCA, HetDPT and the ALGM figures were not verified. None of their numbers should be cited until checked.

Nothing in this round has been measured on the dev split.

---

## Round 14 (2026-12-23): research-worthy routes to a small model at parity

*Context: in Round 13 the owner rejected quantization and compression as not research-worthy. They asked for more creative ideas in which a much smaller model matches MoGe-2 ViT-L on the same training data. This round collects 21 ideas from seven lenses (geometry, subproblem decomposition, output representation, supervision, compute-for-parameters, knowledge localisation and wild cards). Each idea got a novelty search and one hostile review. Nothing was run. Numbers are labelled MEASURED (repo path, or paper and table), DERIVED (arithmetic shown) or SPEC. Probabilities are subjective SPEC. "p_match" means the chance that a model with at most 1/3 of L's parameters lands within 2% of ViT-L's raw AbsRel under an unknown camera.*

**Terms used below.**
- *Teacher/student:* the large trained model (ViT-L) supplies targets for a smaller model being trained (the student). Training on those targets is called distillation.
- *ViT-S/B/L:* small, base and large vision transformers. L has 331M parameters and B has 104.7M (MEASURED, E001).
- *U/K:* evaluation with an unknown or a known camera.
- *Raw AbsRel:* mean relative depth error with no rescaling.
- *Oracle-scalar AbsRel:* the same error after the single best global scale is applied, so it measures shape only.
- *CLS token:* the one summary vector from which MoGe-2 reads global scale.
- *Ridge probe:* a linear regression fitted on frozen features.
- *Scene-grouped split:* a train/dev split with no scene appearing on both sides.

### 14.1 Bottom line

**Facts that decide everything** (all from E001 unless stated):
- B vs L raw AbsRel is 0.1403 vs 0.1216 under U (+15.4%) and 0.1264 vs 0.1012 under K (+24.9%), MEASURED.
- About 70% of the U gap is global scale, i.e. "how big is the scene", not its shape. DERIVED: 1 − 0.0056/0.0187.
- Shape is close to its floor: oracle-scalar 0.0474 vs 0.0418, MEASURED.
- So an idea that improves only shape can at best reach about +10.8% behind L (DERIVED: 0.1216 + 0.0131). An idea that fixes only scale still leaves about +4.6% (DERIVED: (0.0474 + 0.0798)/0.1216).
- **Exact parity therefore needs both a scale fix and a shape fix. No idea in this round does both by itself.**

**Honest headline.** No idea scored above about 12% p_match. The best research bets are those that produce a publishable result whatever the outcome and that test the one question that decides parity: is the small model's scale deficit a *capacity* problem (it cannot compute the answer) or a *supervision/readout* problem (it could, but was never taught or asked properly)?

**Bet 1: FunMatch-Depth, separating data efficiency from capacity (N4.1, p_match 0.08–0.12).**
- *Plain version:* instead of training B once on fixed labels, let a frozen ViT-L teacher label endless variations of the same training images: crops, zooms, flips and colour changes. Teacher and student always see exactly the same view, and training runs for a long time. Learning curves at several training lengths show whether B's gap keeps shrinking (data efficiency, fixable) or stalls (capacity, not fixable at that size).
- *Why it could work:* in classification on ImageNet alone, this "patient and consistent" recipe took a ResNet-50 student to 82.31% against an 83.0% teacher, while fixed-view distillation fell to 76.95% (Beyer et al., arXiv 2106.05237, Table 3; as cited, not re-verified).
- *Why it may not:* distilling DINOv2-L from ViT-g closed about 90% of the ImageNet gap but only about 20% of the depth gap (DINOv2 arXiv 2304.07193, Fig. 5a; as cited, not re-verified). It is also unknown whether MoGe-2 B was already distilled from L.
- *Novelty:* the recipe is known (Beyer; Distill Any Depth uses shared crops for relative depth). Not found: a learning-curve decomposition of a small-vs-large *metric* depth gap, reported separately for shape and scale, with an L self-distillation control. A null result ("the gap is capacity") is publishable too.

**Bet 2: a capacity map of where L's parameters pay off (N2.1, diagnostic, gates everything).**
- *Plain version:* split metric depth into three sub-tasks: focal length (field of view), metric extent (scene size given the focal length) and shape. For S, B and L encoders at three token budgets, fit the same light readout for each sub-task. The result shows which sub-task actually needs a big model.
- *Why it matters:* the gap *grows* when the true camera is supplied (+24.9% under K vs +15.4% under U, MEASURED). So B mainly loses on scene size, not on field of view.
- *What else it settles:* one shared cached-feature probe answers whether *any* head on B's features can recover L's scale. That one probe settles five scale-head ideas at once (N2.2, N2.3-frozen, N5.1, N6.4, N7.1).
- *Novelty:* end-to-end size sweeps exist (DA-V2, UniDepthV2), as do scale-vs-structure failure statistics (arXiv 2611.20518, snippet only) and frozen field-of-view probes (Depth Pro 2 appendix, snippet only). Not found: a controlled per-sub-task capacity-and-resolution curve.

**Bet 3: put parameters where the gap is, a thin shape trunk plus a fat scale tower (N2.3, p_match about 3% at ViT-S, 8–12% at 0.45x with a ViT-B trunk).**
- *Plain version:* a standard model spends the same parameters on every image patch. Shape is cheap per patch, and scale is one number per image. Use a small trunk for shape, then pool about 64 summary tokens into a wide, deep "layout tower" that only estimates scale and focal. The tower sees 64 tokens instead of about 1800, so its parameters cost almost no compute.
- *Novelty:* Depth Pro 2 (arXiv 2611.26603, not verified here) already uses a dedicated 23.5M network for focal. Not found: a matched-parameter comparison (uniform ViT-B vs thin trunk plus fat tower vs ViT-B plus thin head) for metric scale.
- *Catch:* with a ViT-S trunk, shape becomes the binding limit. Measure S's oracle-scalar error first.

**Overall odds (SPEC).** At most about 15% that the combined programme reaches parity at ≤1/3 parameters. Close to 100% that it produces a clear, publishable answer about why small depth models lose.

### 14.2 Ranked KEEP/WEAKEN ideas

| Rank | ID | Idea in plain words | Core insight | Novelty vs closest prior work | p_match | Cheapest decisive test |
|---|---|---|---|---|---|---|
| 1 | N4.1 | Long, consistent distillation from L on endless views of the same data | Separates "B learns less from the same data" from "B can't compute it" | Beyer 2106.05237 (classification), Distill Any Depth (relative depth); the shape/scale asymptote decomposition is new | 0.08–0.12 | GPU learning curves 1x/4x/16x, three arms plus L self-distil control; Mac run is a smoke test only |
| 2 | N2.1 | Measure which sub-task (focal, scene size, shape) needs a big encoder | The K gap > U gap points to scene size as the capacity sink | 2611.20518, Depth Pro 2 FoV probe (snippets); controlled factorisation not found | n/a (diagnostic) | Ridge/MLP readouts on cached S/B/L tokens, 2–4 h Mac, about 2.6 GB cache (DERIVED) |
| 3 | N2.3 | Thin shape trunk plus wide scale tower over 64 pooled tokens | Spend parameters only on the global scalar | Depth Pro 2 separate FoV net; matched-budget scale study not found | ~0.03 (S) / 0.08–0.12 (B, 0.45x) | Towers of 0/2/4/6 layers on frozen B tokens, Mac; S oracle-scalar first |
| 4 | N1.1 | Student trained on crops to match L's *full-image* answer, re-expressed in the crop's camera | The full view is a better-informed label for each crop | "Zoom In, Scale Out" 2611.17903 and Zhong ICCV23 already do zoom self-consistency; cross-size full-view target is new | 0.05 | Skip the Mac test (E020 already shows the target is better). GPU pilot with 2611.17903 as baseline arm |
| 5 | N4.2 | Same as N1.1 plus a crop-scaled focal target, framed as privileged teaching | Each image becomes many scale problems | Overlaps N1.1 and 2611.17903; repo v6 T4o/T5o crop-consistency arms were worse | 0.04 | Run as an arm of N4.1; kill if k=1 scale error does not beat the plain cached-teacher arm |
| 6 | N2.2 | Small point-cloud network reads scene size from B's own 3D output | Explicit 3D layout might make scale a small-model problem | LeReS 2012.09365 (shift/focal only); retargeting it to scale not found | ~0.04 | Arms (b)/(c') of the shared probe, with a shuffled-points null and a per-domain constant |
| 7 | N6.1 | Distil only the feature directions L's depth head actually reads | Most of L's width may be irrelevant to depth | Hsu 2203.10163, Flex-KD, SubDistill; decoder-Fisher scale/shape split not found | ~0.05 | Truncation curve on L (top-k Fisher vs PCA vs random), Mac |
| 8 | N1.2 | Tie weights by mirror symmetry after finding the learned flip pairing in a pretrained ViT | Left/right symmetry is exact for depth | "Flopping for FLOPs" 2502.05169 does it from scratch for classification; discover-then-tie on a pretrained dense model not found | 0.08 (but about 0.5x params, misses 1/3) | Run the flip-TTA floor (E56) first, then fit an orthogonal involution per layer |
| 9 | N5.1 / N7.1 | Iterative, weight-tied scale head on a small trunk | Compute instead of parameters for one number | ScaleDepth, MoGe-2 heads; iteration is mathematically redundant for a global scalar (review) | ~0.03–0.04 | Folded into the shared probe; the iteration arm is a predicted null |
| 10 | N6.2 | Paste L's scale-attention pattern into B to test whether scale is a "where to look" policy | Pooling policy may carry little information | Attention transfer 2411.09702 (not verified); cross-model substitution not found | ~0.04 | Forward-only substitution on 100–200 dev images with artifact-masked controls |
| 11 | N4.3 | Supervise scale at every token and layer | Scale gets one gradient per image | Deep supervision is old; adds no information (review) | 0.03 | Per-layer ridge probe only; aux heads as an optional N4.1 arm |
| 12 | N7.2 | Check whether L hides scale in high-norm "artifact" tokens | Large ViTs repurpose tokens as memory (Darcet 2309.16588) | Scale tokens exist (DA-Next, UniDepth, DA3); the scale-vs-artifact probe is new | 0.02–0.03 | ~1 h probe: CLS vs CLS+artifact tokens, plus test-time register surgery |
| — | N7.4 | Record of killed wild cards | Prevents re-proposal | n/a | n/a | n/a |

### 14.3 One paper-sized programme

**Working title (SPEC):** *Where does a large depth model's advantage live, and how much can a small model recover on the same data?*

1. **Analysis section (Mac).** The capacity map (N2.1) plus one shared cached-feature probe with these arms:
   - final-CLS refit
   - multi-tap one-shot head
   - head plus statistics of the decoded shape
   - 3D point-set reader (N2.2)
   - layout towers of 0–6 layers (N2.3)
   - controls: an "L head on B features" cross-readout, a per-domain constant and a shuffled null

   Optional interpretability rows: the Fisher truncation curve (N6.1), the artifact-token probe (N7.2) and attention substitution (N6.2). Together these say whether L's scale knowledge is decodable from B.
2. **Main experiment (GPU).** FunMatch-Depth (N4.1). Arms: GT-only, fixed-view cached teacher, consistent online teacher, privileged full-view crops (N1.1/N4.2) and auxiliary scale heads (N4.3), plus an L self-distillation control. Fit an asymptote for the shape gap and for the scale gap.
3. **Method section.** Whichever lever the analysis supports:
   - If step 1 shows B's features hold L's scale, use the scale tower (N2.3) inside the FunMatch student.
   - If not, run the matched-parameter allocation study as the main table and report the capacity result honestly.
4. **Secondary claim.** A small student that is *more* zoom-consistent than its teacher at matched full-image accuracy (N1.1). L's own crop inconsistency is 0.105 (MEASURED, E020), so this is a place where a small model could beat a big one on a stated metric. Baseline: 2611.17903.
5. **Optional side paper.** Discover-then-tie mirror symmetry (N1.2): about 0.5x weights at L width, the first dense or metric-depth instance. It is not "much smaller".

### 14.4 Killed ideas

- **N1.3 camera height as the scale target:** the archive measured about 0 benefit indoors, and focal error still passes through 1:1.
- **N1.4 shared-weight pyramid on B:** this is Depth Pro. It costs more compute (1.5–6x L, DERIVED), and E001 already shows token count barely moves raw error.
- **N3.1 teacher-eigenspace output basis:** shape only, with a ceiling of +10.8% (DERIVED). Prior art: CDL 1501.04537 and 2012.11301.
- **N3.2 scale from layout code:** a weaker input version of N2.2, capped by the scene-type limit (−13%, MEASURED). Merged as an N2.2 arm.
- **N3.3 plane-slot decoder:** done before (Plane2Depth 2409.02494, PlaneRecTR), and shape only.
- **N3.4 frequency-band split:** gives cheap capacity to the high band, but the gap sits in the lowest band (scale). Prior art: PatchRefiner V2 and others.
- **N4.4 CLS-attention distillation:** depth attention KD already exists (DisDepth, ADU-Depth), the causal premise is unsupported, and the expected gain is 1–3%.
- **N5.2 tied recursion with per-token exit:** Vision-MoR already exists, the memory saving depends on unproven tying, and the FLOP arithmetic was unfinished.
- **N5.3 per-image LoRA mixing:** done before (2608.00415, AdaRoute), and learned routers failed in this repo (31.6–32.5% worse, MEASURED).
- **N5.4 focal-equivariance test-time training:** about 9x L's compute (DERIVED), peak memory may exceed L's, and per-image TTT was killed in Round 1.
- **N6.3 B-front/L-back stitching:** about 0.57x parameters (misses 1/3), and SN-Netv2 2307.00154 already did it for depth.
- **N6.4 CLS-only capacity growth:** 0.39x parameters and no shape fix. Its probe duplicates the shared probe.
- **N6.5 Theseus block replacement:** compression of L at 0.54x, done before.
- **N7.3 basis decoder:** decoder compression, shape only, done before (BA-Net, CodeSLAM).
- **N7.4 wild cards:**
  - Atmospheric haze: about 1% contrast at 50 m (DERIVED).
  - Light falloff and defocus: need metadata the data lack (SPEC).
  - Hopfield retrieval: same as the killed scale retrieval.
  - KAN: killed on 2407.16674's stated conclusion; its numbers were not verified.
  - Spiking/sparse activations: compute only.
  - Neural-ODE trunk: this is looping (Round 12).
  - Foveation: killed earlier.

### 14.5 Experiment ladder (Mac first; GPU only with owner authorization)

0. **Prerequisites, no compute.**
   - Build the scene-grouped dev split (check_disjoint). Nothing below can rank candidates without it.
   - Read the MoGe-2 paper to learn whether B/S were distilled from L.
   - Re-check in E001 which model pair the "0.72 correlation" refers to (see 14.6).
1. **Shared cached-feature probe plus capacity map** (N2.1, N2.2, N2.3-frozen, N5.1/N7.1, N6.4).
   - Re-download released MoGe-2 B and L, and S if it exists. This counts against the 30 GB budget and goes in the ledger.
   - Cache pooled multi-tap tokens: about 2.6–4.7 GB (DERIVED). Fit the arms listed in 14.3. 2–4 h on MPS.
   - **Kill rule:** if the best arm closes less than 30% of the B→L scale-error gap (upper 95% bound, paired scene bootstrap), close the whole "scale head on a small trunk" family. Capacity is then the limit.
   - **Go rule:** if it closes 50% or more, carry the winning head into the student.
2. **Cheap interpretability probes, about 1 h each, optional.**
   - N7.2 artifact-token probe. Proceed only if ΔR² ≥ 0.03 with a CI excluding 0, or if register surgery moves |Δlog s| by ≥ 0.01.
   - N6.1 truncation curve. Kill if the top-768 Fisher directions cost more than 2% on L, or if Fisher does not beat PCA.
   - N6.2 attention substitution. Kill if it closes less than 20%, or if the shuffled control gets at least half the gain.
3. **S shape check, inference only.** Measure ViT-S oracle-scalar error. Kill the ViT-S trunk variant of N2.3 if it is more than about 5% worse than L's 0.0418.
4. **Mac FunMatch smoke test.** LoRA on B: GT-only, fixed-view teacher and consistent online teacher arms at equal steps. This checks correctness and slope only. **Do not apply a kill rule here**, because a short pilot cannot tell patient training from fixed-view training.
5. **GPU (owner authorization).**
   - N4.1 learning curves with N1.1/N4.2/N4.3 as arms and an L self-distil control. **Kill** if the fitted B asymptote is above +8%. **Kill** the privileged-crop arm if its full-image (k=1) scale error is no better than the plain cached-teacher arm, or if k=1 AbsRel worsens by more than 1–2%.
   - N2.3 matched-parameter study. **Kill** if ViT-S plus tower does not beat uniform ViT-B under both U and K.
   - Cost: about 2.67e18 FLOP per 1M samples (DERIVED), about 6 A100-h at 40% of bf16 peak (SPEC). Beyer-style regimes need 10–100x more samples, so tens to hundreds of A100-hours (SPEC).

### 14.6 Review corrections

- **N1.1:** the proposed training-free test is redundant. In E020 (U, 1.5x crop), L-full restricted to the crop gives AbsRel 0.127 vs 0.181 for L-on-crop, and scale error 0.127 vs 0.196 (MEASURED). Restate the claim as "zoom robustness at 0.3x FLOPs", not parity.
- **N1.2:** with symmetric/antisymmetric block-diagonal layers, FLOPs halve too, not 1.00x (2502.05169 Table 1: ViT-H 632.1M→316.1M). Fit an orthogonal involution, not a channel permutation. L-width tying is about 0.49x, which misses 1/3.
- **N2.2:** use 0.88, not 0.87 (0.0418/0.0474). Full attention over 4096 points adds about 34 GFLOP (DERIVED). LeReS states that it does not recover metric scale.
- **N2.3:** drop the "7x more scale examples" claim. Crops are correlated labels, not new information.
- **N3.3 / N1.1:** B vs L zoom |Δ| CIs overlap (0.126 [0.106, 0.145] vs 0.105 [0.085, 0.124]). E001 gives 0.1235/0.1028 and E020 gives 0.126/0.105, so quote the source used.
- **N3.4:** the "oracle 4x4 field −15.4% (S8)" figure equals the B-L U gap exactly. Check for a mix-up before citing it.
- **N4.1:**
  - At 312 TFLOP/s bf16 (SPEC), 1M samples is about 2.4 h at peak and about 6 h at 40%, not 6 h and 15 h. State the FLOP convention.
  - Demote the Mac kill rule (see 14.5, rung 4).
- **N4.3:** MAGE gained from *new* labels, so drop it as evidence. The 0.72 B/L correlation is contested. Several reviews found it in E001 summary.txt:21, but the audit at REASONED_IDEAS.md:393 says a digest's 0.72 was ViT-L vs FoundationGeo. Re-verify the pair before citing.
- **N5.1:** the ALBERT-xxlarge comparison uses more FLOPs than BERT-large, so it is not a parameter-for-compute analogy. p_match must agree with the idea's own best case of +4%.
- **N5.2:** the FLOP estimate was unfinished, so the 0.70x figure is unsupported.
- **N5.3:** a fc1+fc2-only LoRA at r=16 is 122,880 parameters per block, not 196,608.
- **N5.4:** E020 zoom fields cover 111 of 191 images.
- **N6.1:** the scale Fisher is rank 1 per image, so passing the scale truncation test is expected and is not evidence.
- **N6.2 / N7.2:** MoGe-2 fine-tunes its encoder, so Darcet's "artifacts only in ViT-L+" finding may not hold. Measure B rather than assume it is a negative control. A null attention-substitution result cannot separate "no policy knowledge" from "incompatible values".
- **N7.1:** iterating on s·P adds no information for a global scalar, so drop the predictive-coding framing.
- **N7.3:** the decoder size for a smaller trunk is SPEC until counted.
- **N7.4:** the KAN kill rests on a stated conclusion, not measured numbers. Defocus and light-falloff kills are SPEC.
- **Not verified this round:** Depth Pro 2, DepthART, the tables of 2611.17903, the 2611.20518 snippets, Proteus Tables 6/9, 2411.09702, Beyer Table 3, DINOv2 Fig. 5a, the DToP/Expedite tables and Jiang et al.'s depth results. Label them "as cited, not re-verified" wherever they are used.

---

## Round 14b (2026-12-23): borrowing from the leading models

*Context: the owner allowed us to borrow parts of how the leading models (MoGe-2, Depth Pro, UniDepth, Metric3D, Depth Anything) were built. The goal is unchanged: a model with at most ~100M parameters that matches MoGe-2 ViT-L (331M) on metric-depth benchmarks and is trained on the same data, with teacher outputs allowed and no quantization. Six paper dissections and three blueprints went through a hostile review. Nothing was run. Labels: MEASURED means a paper table or a repo file, DERIVED means our arithmetic, SPEC means judgement.*

### 14b.1 What the review changed

**Numbers re-checked against the papers this session (they hold):**
- MoGe-2 Table 4 (ViT-B ablations).
- Depth Pro Table 14 (focal accuracy, δ25%): 60.0 / 74.4 / 63.6 / 78.2.
- Depth Pro Table 13 (curriculum). The column alignment of row 3C is still uncertain.
- UniDepthV2 Tables VIII, XI and XII, and the SUN-RGBD and iBims values in Table I.

**Corrections:**

1. **The MoGe-2 scale head's gain was quoted against the weakest baseline.**
   - Against SI-log, the CLS-MLP head improves metric-depth Rel from 17.9 to 16.5 (−7.8%).
   - Against the better entangled baseline (shift-invariant) it is 16.9 to 16.5 (−2.4%).
   - On metric *point* Rel the CLS-MLP head is worse: 9.20 vs 8.99.
   - Raw real labels beat refined labels on metric depth: Rel 15.8 vs 16.5, δ1 75.7 vs 72.8 (MEASURED, MoGe-2 Table 4, ViT-B).
   - So for the scale target, use raw metric labels.

2. **The Depth Pro parameter count was misdescribed.** Blueprint B said Depth Pro is "two ViT-L, about 504M total".
   - The repo configures three DINOv2-L encoders: patch, image and FOV.
   - The paper says the patch encoder is shared across scales and the image encoder is separate.
   - That does not add up to 504M (Table 5). The per-part breakdown is NOT FOUND. Do not cite 504M as any particular split.

3. **There is no "zero steps" result for Metric3D v2's refiner.**
   - Table XIII only compares 2, 4, 8 and 16 steps. ViT-S KITTI goes from 0.102 at 2 steps to 0.088 at 4 (−14%, DERIVED). The 4-step number does not match Table I (0.070), and the difference is unexplained.
   - The only on/off test is Table XI, "w/o recurrent block": NYU 0.127 → 0.114 (−10%) but DIODE 0.309 → 0.304 (−1.6%). It uses one run per variant.
   - This file already ruled the ConvGRU out as a *scale* lever in an earlier round (§ lines 424 and 2027).

4. **The 70%-scale premise is not settled.** Two local composites disagree:
   - **191-image composite (E001), unknown camera:** B vs L raw AbsRel is 0.1403 vs 0.1216 (+15.4%). About 70% of that gap is scale (DERIVED). With a known camera the gap *grows* to +24.9% (0.1264 vs 0.1012).
   - **V5 five-domain composite:** the gap is +13.4% raw (0.1823 vs 0.1608) and +14.6% aligned (0.0785 vs 0.0685). Here the aligned gap is 47% of the raw gap, so scale is about half (DERIVED).
   - Both sets are exposed data, so they cannot be used to rank candidates.
   - A fix that only addresses scale may therefore close somewhere between half and 70% of the gap, and less under the known-camera protocol.

5. **UniDepthV2's "δ1" is ambiguous.** The text names δ1SSI as the main metric, but the tables show plain δ1. Our reading that the numbers are unaligned metric values is DERIVED. The V2-S/B/L ladder (SUN-RGBD ARel 10.5 / 8.4 / 6.8; iBims 13.5 / 11.1 / 7.8) still shows a large same-recipe gap with model size.

6. **Prior art was missed.** It mainly weakens the novelty claims of blueprints A and B:
   - **Round 13 C4.1 (this file):** a multi-tap scale head on ViT-B, trained on ViT-L's log-scale. This is already Blueprint A's core. Its ceiling was estimated at ≤4.6% (optimistic). ViT-B beats ViT-L on DIODE-indoor, so copying L's scale hurts there.
   - **Apple Depth Pro 2 (arXiv 2611.26603; HF model card `apple/DepthPro2-focal`):** ships a *separate 23.5M focal-length estimator* that runs on its own. The card gives no accuracy numbers and no design. It has a research-only license.
   - **DepthART (arXiv 2607.17099, ACM MM 2026):** tiny models with a frozen distilled encoder and camera-conditioned metric fine-tuning. Zero-shot NYU δ1 0.964 for DepthART-S (abstract). It does not claim parity. MoGe-2 is not compared.
   - **ZipDepth (arXiv 2607.08771):** 6.1M parameters, distilled from DA-V2-L on about 14.1M images, *relative depth only*. It stays well behind its teacher, e.g. KITTI AbsRel 12.3 vs 7.7.
   - **Hwang et al. (arXiv 2512.08700):** distills a foundation model into a light student for surround-view metric depth, with metric bin centers learned by the student.

**Parameter arithmetic** (DERIVED; all sums check):
- A: 86 + 7 + 1 + 2 + 1 = 97M.
- B: 22 + 22 + 3 + 12 + 2 = 61M.
- C: 86 + 6 + 4 + 1 = 97M.
- MoGe-2 CLS-MLP head: d² + 2d + 1 gives 1.05M at ViT-L, 0.59M at ViT-B and 0.15M at ViT-S.
- The neck sizes are SPEC budgets. MoGe-2 ViT-B is 104.7M against an ~86M trunk, so its neck plus heads is about 18M (DERIVED).

### 14b.2 Borrowed elements

| Element | Source | Measured effect | Helps scale? | Transfers to ≤100M? |
|---|---|---|---|---|
| Decoupled scale × affine map (CLS-MLP) | MoGe-2 T4, ViT-B | Metric-depth Rel −2.4% vs best entangled; −7.8% vs SI-log; metric point Rel worse (9.20 vs 8.99) | Yes | Yes (0.15–0.59M); already in MoGe-2-B |
| Raw real metric labels for scale | MoGe-2 T4 | Depth Rel 15.8 vs 16.5 (refined); synthetic-only 21.7 | Yes, the largest data effect | Yes, free |
| Dedicated focal encoder | Depth Pro T14 | Focal δ25%: 60.0 (trunk features) → 74.4 (own encoder) → 78.2 (both) | Yes, via focal | Costs an encoder; Depth Pro 2 ships a 23.5M estimator. Depth effect NOT FOUND |
| Focal-normalised (canonical) label space | Metric3D v1/v2 T7/IX | KITTI AbsRel 0.568 → 0.081, reduced setting | Yes, *known K only* | Free; needs a predicted focal under unknown K |
| Camera conditioning of the decoder | UniDepthV2 T XI, ViT-S, 100k steps | δ1 49.3 → 54.5 | Mostly | Yes, shown at ViT-S |
| Decoupled angles + log-depth output | UniDepthV2 T XII, ViT-S | δ1 49.1 → 60.0 (with the edge loss in the same row) | Both | Yes, free |
| Detached camera gradient | UniDepth V1 T5, ConvNeXt-L | OOD δ1 57.06 vs 46.60 without detach | Yes, OOD | Yes |
| Geometric-consistency loss | UniDepth V1 T5 | OOD δ1 52.89 → 57.06; SIlog flat | Yes, OOD | Yes, training only |
| Teacher pseudo-labels | DA2 T5 (affine protocol) | ViT-B NYU 0.062 → 0.049 | No; DA3 T11: teacher labels *worsened* NYU/KITTI metric (0.066 → 0.073, 0.067 → 0.086) | Shape only |
| Same-size teacher distillation with a stronger teacher | MetricAnything T5 | 326M student: 14.90 → 9.81 AbsRel | Yes | Not shown below 326M; different data |
| Feature alignment with a margin | DA1 T12/13, ViT-S | Mean AbsRel 0.180 → 0.175; α = 1 worse (0.188) | Not measured | Yes |
| SSI-gradient loss on clean targets only | Depth Pro T11 | Apolloscape AbsRel 0.339 → 0.235 (single run) | Indirectly | Yes, free |
| Weight-shared ConvGRU refiner | Metric3D v2 T XI/XIII | On/off: NYU −10%, DIODE −1.6% | Ruled out earlier for scale | Cheap; shape |
| Multi-scale tiling | Depth Pro T9 | Boundaries up, δ1 flat, ~36× compute | No | Not for this goal |

### 14b.3 Corrected blueprints

**A. ViT-B + scale specialist (~97M).** This is a re-assembly, already filed as Round 13 C4.1 plus Round 12 arm A.
- Frozen or distilled DINOv2-B trunk.
- A ~2M scale head with cross-attention over all patch tokens, outputting a global log-scale plus a coarse residual field.
- Gradient into the trunk scaled by ×0.1.
- Scale target: raw real metric labels where they exist, otherwise ViT-L teacher log-scale.
- Geometric-consistency loss across crops and zooms.
- **What is new:** only the measured question "how much of the B-to-L scale gap does a teacher-distilled spatial head recover?". No dissected paper reports that.
- **Expected result (SPEC):** +5 to +12% behind ViT-L raw. Parity is unlikely (~15%), because the scale-only ceiling is ≤4.6% on the 191-image composite and about half the gap on the V5 composite.
- **Verdict:** keep it as the first, cheapest experiment, not as the headline result.

**B. Twin-small: ViT-S shape trunk + separate low-resolution scale/camera encoder (~61M).**
- Borrows Depth Pro's parallel focal encoder, canonical labels, and post-hoc stage-2 training with the shape trunk frozen.
- Known K overrides the predicted focal, so one model serves both protocols.
- **Novelty is reduced** by Depth Pro 2's 23.5M separate focal estimator and by DepthART.
- **What is left that is research-worthy:** a controlled comparison at equal parameter count of a separate scale pathway vs a larger shared trunk, at ≤100M, scored on depth AbsRel rather than focal accuracy. Depth Pro only reported focal accuracy.
- **Expected result (SPEC):** +12 to +25% behind ViT-L, held back by the ViT-S shape gap (Metric3D v2 affine S vs L is +33–39% without a teacher).
- **Verdict:** run it as an analysis probe only. It is not a parity candidate.

**C. Looped-B refiner (~97M).**
- The scale-state part repeats an idea already ruled out for scale (§ lines 424 and 2027).
- Round 12 found no looped encoder for metric depth, and found that looping saves stored weights, not compute.
- **What survives:** a ~4M shape-only refiner, tested by whether its gain shows up in raw AbsRel and not only in aligned AbsRel.
- **Verdict:** downgraded to an add-on to A. Fold it in only if the test below passes.

**Overall:**
- None of the three is likely to *match* ViT-L. Matching is a 1-in-4 bet at best (Round 13).
- The owner's real goal is to *beat* established models. Parity with a smaller model would be a compression result, not a win over them.
- The research-worthy contribution is the measured *decomposition*: how much of the small-model gap scale distillation, a separate scale pathway, and recurrence each recover.

### 14b.4 Cheapest-test ladder

0. **Prerequisite.** Build a scene-grouped dev / confirmation / final split, and fix the protocol labels: native or common, unknown or known K, raw or aligned.
1. **T0, inference only.**
   - Combine B's affine map with L's *predicted* scale, and separately with L's oracle scale.
   - Compare against L raw on dev, under both unknown and known K.
   - If B with L's predicted scale stays more than 8% behind L, drop A and B as parity routes.
2. **T-A.** Freeze MoGe-2-B and train only the ~2M scale head on teacher plus raw-label targets.
   - Kill if it recovers less than 40% of the gap that T0 shows scale can close, or if it does not beat MoGe-2's own CLS-MLP head retrained on the same targets.
   - Check DIODE-indoor separately, since that is where copying L's scale is expected to hurt.
3. **T-C.** Attach the shape refiner to frozen B and evaluate at 0, 2 and 4 steps.
   - Kill if 4 steps gains less than 3% raw.
   - Kill if the gain shows up only in aligned AbsRel.
4. **T-B.** Run only if T-A shows that scale-head capacity matters.
   - Give the same head features from (i) frozen B, (ii) frozen S, and (iii) frozen S plus a second frozen S at 0.25× resolution.
   - Kill if (iii) does not beat (ii) beyond the paired confidence interval.
5. **Any parity claim** needs a full student trained on GPU (Lambda). MacBook runs cannot support it.

Sources checked this round: arxiv.org/html/2507.02546 (MoGe-2 T4), arxiv.org/html/2410.02073 (Depth Pro T5, T13, T14), arxiv.org/html/2502.20110 (UniDepthV2 T I, VIII, XI, XII), arxiv.org/abs/2607.17099 (DepthART), alphaxiv.org/abs/2607.08771 (ZipDepth), huggingface.co/apple/DepthPro2-focal and arxiv.org/abs/2611.26603 (Depth Pro 2), arxiv.org/abs/2512.08700 (Hwang et al.). Local files: /Users/Shared/Code/Projects/VisualOdometry/V5_RECONNAISSANCE.md (lines 420–427) and /Users/Shared/Code/Projects/VisualOdometry/reasonedIdeas/REASONED_IDEAS.md (Rounds 12–13; lines 424, 2027, 2055).

---

## Round 15 (2026-12-23): VO-Depth — our own architecture and build brief

*Context: the owner wants to build an original single-image metric-depth model. It must not be a MoGe copy and must not carry the MoGe name. It must be at least 25% smaller than MoGe-2 ViT-L and should match or beat the established models. A panel judged three candidate designs, and three hostile reviews (originality, arithmetic, protocol) then checked this brief. This round replaces the MoGe-derived build plan discussed in chat.*

Paths are relative to /Users/Shared/Code/Projects/VisualOdometry.
- **NEW** marks a file or folder that does not exist yet.
- **UNVERIFIED** marks anything not confirmed in repository files.
- **MEASURED** numbers cite a repo path or a paper table.
- **DERIVED** numbers are arithmetic shown here.
- **SPEC** marks judgement.

### Plan of record and naming

- **This section is the plan of record. The owner's rule is one file.** PLAN_1PAGE.md, PASS_MARKS.md and the P1 decision memo, if produced, are generated verbatim extracts of this section. Each is headed with the sha256 of the snapshot of this section and the line "source of truth: REASONED_IDEAS.md, Round 15". None of them is ever edited on its own. REVIEW.md and LEAD_CHECK.md are review records, not plans.
- **Where the name MoGe may appear.** It appears in this plan only as:
  - (a) the frozen teacher;
  - (b) the baseline or a comparator;
  - (c) a prior-art citation;
  - (d) an existing third-party code path, which cannot be renamed.

  The student's files, configs, classes, checkpoints and logs never carry the name.
- **"VO-Depth" is a working name.** "VO" does not mean visual odometry. The model is single-image only. The owner may choose a different name before any paper.
- **The trunk is not our own architecture.** VO-Depth is a compressed, relaxed-tied DINOv2-L trunk (Meta's architecture and weights) plus our own decoder, camera/focal module and scale module.

### Glossary

- **Teacher / baseline**: the released MoGe-2 ViT-L, frozen. **Student**: VO-Depth.
- **U / K**: unknown camera (the model estimates the focal length) / known camera (focal length taken from ground-truth intrinsics).
- **AbsRel**: mean of |pred − gt| / gt over valid pixels.
  - **Raw**: the metric output, with no alignment.
  - **Aligned**: diagnostic only.
- **Application**: one run of a transformer block.
- **Tied pair**: two applications that share one weight set. Each application keeps its own biases, norms, LayerScale and a rank-r LoRA.
- **Tap**: an application output that the decoder reads.
- **T\***: the training and sweep token count (default 1200).
- **T_off**: the teacher's official evaluation token count. It is taken from the upstream all-benchmarks config, else 3600, and is fixed before P0.5.
- **dev-select**: the split used for every choice.
- **dev-estimate**: read once, on the frozen candidate.
- **Confirmation**: the exposed 10-benchmark protocol. It is a one-shot gate and never ranks.
- **Ranking families**: ARKitScenes, Taskonomy, Argoverse 2 (AV2).
- **Diagnostic families**: Hypersim and TartanAir. They are used in training but are exposed and diagnostic-only (AGENTS §10).
- **Controls.** Each is trained with the identical decoder, heads and recipe:
  - **G-L**: an untied DINOv2-L trunk;
  - **G-B**: a DINOv2-B trunk;
  - **G-noT**: the frozen VO-Depth spec trained without the shape teacher.
- **R**: the geometric mean, over ranking families, of (student mean raw-U AbsRel / teacher mean raw-U AbsRel), on a fixed hashed monitoring list.
- **A (teacher agreement)**: the same mean, of AbsRel(student depth, teacher depth).
- **Group ID**: the group key used in the split hash. It is the cluster unit for every bootstrap.
- **VOD-E###**: experiment IDs. **D###** is kept for DECISIONS.md entries only.

### Repository facts this plan relies on (read-only checks)

**Teacher identity**
- MoGe-2 ViT-L has 330,901,544 parameters (MEASURED, research_reset/architecture_v1/s11/results/replay.json:39).
- Weight file: 1,323,815,904 B, SHA-256 280741fd…, HF `Ruicheng/moge-2-vitl-normal`, rev b135031b… (depthModelMax/v5/models.py:9-12).
- A find over the repo turned up no MoGe-2 or DINOv2 weight file. DepthModelMax_Research/models/ and .scratch/ do not exist (MEASURED, review 2).

**DINOv2 code and weights**
- The DINOv2 ViT code is Meta's DinoVisionTransformer (Apache-2.0 header, models/vision_transformer.py:1-4). It is vendored, with light modifications, in the MoGe repo at research_reset/third_party/moge_pinned/moge/model/modules/dinov2/. That repo is MIT. One modification is `onnx_compatible_mode` at :201 (MEASURED).
- `dinov2_vitl14` is at hub/backbones.py:78. It strict-loads `_DINOV2_BASE_URL/…_pretrain.pth` (:57-59). Defaults: img 518, patch 14, LayerScale init 1.0, no registers.
- DINOv2 code and weights are Apache-2.0 according to the github.com/facebookresearch/dinov2 README, read 2026-12-23. The XRay-DINO and Cell-DINO exceptions are not used. The model card is re-checked before download.

**Teacher FLOPs and training cost**
- MoGe-2 forward FLOPs (MEASURED, research_reset/COMPUTE_BUDGET.md:47):
  - ViT-L: 1,080 / 2,116 / 3,173 GFLOP at 1,200 / 2,400 / 3,600 tokens;
  - ViT-B: 498 / 976 / 1,464.
- MoGe-2 ViT-L training cost was 3,840 A100-h (MoGe-2 paper, via COMPUTE_BUDGET.md:120).
- The implied MoGe-2 throughput is 0.6–2.2 img/s/GPU (COMPUTE_BUDGET.md §2).
- The data loader runs at 1.9 samples/s per worker (COMPUTE_BUDGET.md, MEASURED).

**Loaders and evaluation**
- Teacher loader: `load_moge2` (research_reset/models/moge_adapter.py:63, with `RR_CKPT_VITL` at :38-40 and `recover_depth` at :165).
- Other loaders: research_autonomy/code/models.py `load` (:77) covers UniDepthV2, MetricAnything, UniK3D and FoundationGeo. There is **no loader for Depth Pro, Metric3D v2 or DA3-Metric**.
- The teacher's forward does not depend on fov_x (moge_pinned/moge/model/v2.py:276-300).
- dev_eval:
  - `evaluate` (research_reset/evaluation/dev_eval.py:82) runs U and K at zooms (1, 1.5, 2), with max_area 400,000.
  - `_infer` reads `o['depth']` and `o['intrinsics']` (:66-69).
  - :59 computes `sqrt(max_area/(h*w))`, so `max_area=None` raises a TypeError.

**Training code and data preparation**
- research_reset/training/trainer.py:1 calls itself a port of the upstream MoGe training script. training/data.py:1-3 drives the unmodified upstream data pipeline. Both are reused third-party MIT code, used here **only as a data pipeline and for optimiser, EMA and checkpoint utilities**.
- research_reset/prep/taskonomy.py:
  - lines 70-88 download a whole point_info tar per building, plus byte-prefixes of the rgb and depth tars;
  - :61 drops buildings whose rgb tar is larger than 3.0 GB.
- research_reset/deploy/prepare_data.sh requires `$RR_DATA/LICENCES_ACCEPTED.json`. Only the owner runs `accept`.

**Splits and evaluation tools**
- The V6 split rule is SHA-256('v6split1:'+dataset+':'+group) mod 100, with train <60, dev <80, confirm <90, else final (depthModelMax/v6/data.py:7-22).
- `group_bucket` is at research_reset/data/interface.py:195.
- `check_disjoint` and `winners_curse` are in depthModelMax/v5/selection.py:98 and :116.
- `code_identity` is at depthModelMax/v5/config.py:70.
- Flip rule: cx' = (W−1) − cx.

**Mac**
- The Mac has 32 GiB of RAM (MEASURED).
- The S11 run hit 15.28 GB and the swap cap after 8 full-encoder updates.
- MPS LayerNorm fix: research_reset/architecture_v1/s11/train.py:50-58, 72-82.

**Measured findings this design responds to** (all in this file)
- ViT-B is behind ViT-L by +15.4% (U) and +24.9% (K) in raw AbsRel.
- Global scale is about 50–70% of the B-to-L gap.
- Cross-model scale-error correlation is 0.68–0.85.
- True focal made Gate 1 28.1% worse and RELLIS-3D 152% worse.
- ViT-L zoom inconsistency is 0.105 log-median at k=1.5 under U.

---

### 0. Mission, pass marks, size and memory gates, scope

**Mission.** Build VO-Depth in four steps:
1. Initialise it from DINOv2-L/14.
2. Compress it by relaxed weight tying, with an optional drop of 2 blocks.
3. Add our own decoder, camera/focal module and scale module.
4. Train it on the same public data families the established models use. Losses come from ground truth (GT), with MoGe-2 ViT-L as a frozen shape teacher. A mandatory teacher-free control (G-noT) runs alongside.

The goal is parity with MoGe-2 ViT-L under U and K. Beating it is a stretch goal.

**Primary estimand.**
- For each ranking family d: r_d = log(M_d(student) / M_d(teacher)), where M_d is mean raw AbsRel on dev-estimate.
- Δ = mean over d of r_d.
- Uncertainty: cluster bootstrap by group ID, 10,000 resamples, seed recorded. "Upper bound" means the one-sided 95% bound.
- **Primary comparison: student at T_off vs teacher at T_off.** Secondary: both at T\*. Only the primary comparison decides parity.

**Parity.** All of these must hold:
- upper bound of Δ ≤ log 1.02 = 0.0198 under U, and the same under K;
- exp(r_d) ≤ 1.10 for every ranking family, under U and under K.

Both models run on the same device, session and precision, with `apply_mask=False`, identical GT-valid pixels and identical K information.

**Beat.** Parity holds, and under both U and K the upper bound of Δ is below 0 against both:
- (i) the raw teacher;
- (ii) "teacher + constant": a per-family, per-U/K log-scale constant fitted on train-bucket labels.

Every beat statement is printed next to G-L.

**Worthwhile-method mark.** VO-Depth beats G-B and the released MoGe-2 ViT-B: upper bound of the log-ratio below 0, under U and K.

**Own-model statement.** Claims of originality are made from G-noT vs G3r (with and without the teacher). If G-noT reaches parity on its own, it is the licence-clean release candidate. A is reported next to R in every table.
- A student with A much tighter than the teacher's own seed-to-seed spread is "teacher-like".
- That spread is "not measured" unless it is measured.
- A never enters a decision rule.

**Field claim.** A claim against the wider field is allowed only through the P6 confirmation protocol, and only for models actually run under it. Every other model is "not measured". Published numbers appear only as a labelled reference column.

**Size gate (blocking, asserted in code for every build).**
- Unique parameters ≤ 0.75 × 330,901,544 = **248,176,158**, all heads included.
- Weight bytes at equal precision ≤ 0.75× the teacher (DERIVED from the parameter gate).

**Peak-memory pass mark** (pre-registered here). The pass mark is a peak of ≤ 0.85× the teacher on Mac MPS fp32 at T\*, batch 1, measured in the same session.
- If it fails, the report says "parameter-smaller; peak memory −X% (measured)" and makes no memory claim.
- GPU fp16 peak memory, GFLOPs (FlopCounterMode, as in COMPUTE_BUDGET.md:47) and latency (median of 50 runs after 5 warm-ups) are reported per device.
- "Cheaper" may be claimed only against ViT-L at 1200 tokens.

**Speed pass mark.** Latency at T\* ≤ 1.0× the teacher at T\* on the same device. This is reported as pass or fail.

**Exposure statement** (printed next to every dev number). MoGe-2 trained on all five families, with unknown splits. This favours the teacher and any student distilled from it. Dev numbers are not evidence of generalization.

**Out of scope:**
- quantization or low-bit weights (owner ruling);
- weight-sparsity pruning;
- copying or pruning MoGe-2 weights or modules;
- healing against MoGe-2 features;
- SLAM, flow, pose, video;
- foundation training from scratch;
- a separate focal encoder;
- X6 fresh sets and V6 locked buckets;
- generalization claims;
- Lambda, unless O-1 names it.

---

### 1. Architecture

#### 1.1 Diagram

```
RGB --> patch-embed 14px + pos-emb (DINOv2-L) --> [T* tokens, d=1024]
          |
          v  TRUNK (default "T22")
   app 1    : block B0 (untied)
   app 2..21: 10 tied pairs from B1..B22 minus 2 dropped blocks
              (each app: shared W_s + own bias/norm/LayerScale + LoRA r=32)
   app 22   : block B23 (untied)        taps at apps 6, 11, 16, 22 (+ CLS)
          |
          |-- TAP FUSION: per-tap LN + 1024->256, concat (1024) -> 1x1 -> 512,
          |     per-pixel softmax gate over the 4 taps
          |          |
          |          v
          |   DECODER: ConvNeXt pyramid 512->256->128->64->32 (pixel-shuffle x2 each)
          |     RGB stem (full-res input, 3->32->64) resized and added at the 64-ch stage,
          |     and via 1x1 64->32 at the 32-ch stage;
          |     every stage FiLM-modulated by RAY CODE(f*, cx, cy, sigma*) [camera detached]
          |          |
          |          v
          |   SHAPE HEAD -> ell(u) (canonical log-depth, per-image mean removed) + mask logit,
          |     bilinearly resized from 16/14 x input to the input size
          |
          |-- FOCAL HEAD (CLS + mean tap-3, grad x0.1) -> (mu_f, log sigma_f) of log f_n
          |     K mode: fuse with observation log f_K at learned precision tau_K
          |     -> f*, sigma* (inverse-variance)
          |
          '-- SCALE MODULE (input = concat projected taps, grad x0.1 at its input):
                64 learned queries cross-attend -> A_k maps
                4 transformer blocks @512 over [64 anchors + SCALE token]
                -> anchors (a_k, log pi_k), global prior (mu_s, log var_s)
                closed form: s* = [pi_0 mu_s + sum_k pi_k (a_k - ellbar_k)] / (pi_0 + sum_k pi_k)

OUTPUT: log D(u) = ell(u) + s* + alpha(sigma*) * log(sg(f*)/f_c),  alpha = sigmoid(a - b*sigma), b = softplus(b')
        points = D(u) * ((u-cx)/f*, (v-cy)/f*, 1); outputs depth, points, intrinsics, mask,
        plus sigma_f and the scale variance as uncertainties.   sg = stop-gradient
```

**Definitions.**
- f_n is the focal length divided by the half-diagonal, 0.5·√(W²+H²).
- f_c is the train-bucket median of f_n, computed in P0.

**Scale-solve details.**
- A_k is the cross-attention map of query k, averaged over heads.
- It is upsampled bilinearly to the resolution of ell.
- It is masked to GT-valid pixels in training and to predicted-mask pixels at inference.
- It is then renormalised to sum to 1.
- ell̄_k = Σ_u A_k(u)·ell(u).
- The precisions π are clamped to [1e-3, 1e3] (SPEC).

**Gradient paths.**
- log f* enters the depth output through a stop-gradient, so L_gt never trains the focal head against L_focal.
- b ≥ 0 through softplus, so α cannot learn to trust the focal more when σ is larger.
- The ×0.1 gradient scale sits at the input of the scale module, after the shared tap-fusion projections. The focal head's ×0.1 sits on its CLS and tap-3 inputs. So the trunk and the tap-fusion projections receive 0.1× gradient from the scale and focal losses.

#### 1.2 Parameters (d = 1024; one ViT-L block = 12d² + 15d = 12,598,272, DERIVED)

| # | Component | Parameters (DERIVED) | Source |
|---|---|---|---|
| 1 | Patch embed, pos-emb, CLS, mask token, final norm | 2,010,112 | DINOv2-L |
| 2 | Untied boundary blocks B0, B23 | 25,196,544 | DINOv2-L init (untied, because tying is most likely to hurt at the ends; SPEC) |
| 3 | 10 tied pairs: shared 125,829,120 + per-app bias/norm/LayerScale 307,200 + LoRA r=32 on qkv, proj, fc1, fc2 (20 × 524,288) 10,485,760 | 136,622,080 | Mechanism: Relaxed Recursive Transformers (arXiv 2410.20672), MiniViT (2204.07154). Weights: DINOv2-L |
| 4 | 2 dropped blocks (chosen in P1) | 0 | Generic layer dropping |
| 5 | Tap fusion (4 × LN + 1024→256; 1x1 1024→512; gate 1024→4) | 1,586,692 | Ours; the gate weights are also a tying-damage diagnostic |
| 6 | Decoder: ConvNeXt 4@512, 2@256, 2@128, 2@64, 2@32 (10,500,704); upsamplers 698,240; RGB stem 3→32→64 19,392; 1x1 64→32 2,080 | 10,672,416 | Ours (generic ConvNeXt block); not a MoGe neck |
| 7 | Ray code (35 Fourier/ray channels + σ*) → 1x1 36→64 2,368; zero-init FiLM per stage 128,960 | 131,328 | Prior idea: camera-conditioned decoder and stop-gradient camera from UniDepth/UniDepthV2 (cited). FiLM on Fourier rays and the σ channel are ours |
| 8 | Focal head, 2048→256→2 | 525,058 | FoV-head idea from Depth Pro (cited); the σ output is ours |
| 9 | τ_K, a, b' | 3 | Ours: known focal treated as a noisy observation |
| 10 | Scale module (input LN+proj 526,848; 64 queries + LN 33,792; cross-attention 1,050,624; SCALE token 512; 4 blocks @512 12,613,632; two heads 4,100) | 14,229,508 | Decoupled global scale × scale-free shape is prior art in ScaleDepth and MoGe-2 (cited in related work). Canonical-focal labels: Metric3D/DA3. Ours: self-predicted anchors (no external metric input) fused in closed form with a global prior. Closest work: image-adaptive scale fields with least-squares anchor weights (arXiv 2605.07418, external anchors) and query/bin heads (AdaBins, ZoeDepth, ScaleDepth). Not found in our searches, which were not exhaustive |
| 11 | Shape/mask head | 9,314 | Generic |

**Total, default T22, r=32: 190,983,055** (DERIVED).
- That is 0.5772× of 330,901,544, i.e. **−42.3%**.
- Margin under the cap: 57,193,103.

**Pre-declared variants, all under the cap (DERIVED):**

| Variant | Unique params | vs MoGe-2 L |
|---|---|---|
| T22, r=64 | 201,468,815 | −39.1% |
| T24 (no drop; 11 pairs; taps 6, 12, 18, 24) | 204,645,263 | −38.2% |
| T24, r=64 | 216,179,599 | −34.7% |
| F9 fallback (9 pairs on B1..B18; B0 and B19–B23 untied) | 227,713,935 | −31.2% |
| Arm +RayIn (zero-init ray adds at the trunk input and before application 12) | +133,120 | — |
| Arm −anchors (s* = μ_s) | unchanged | — |

#### 1.3 Compute and memory

**Encoder (DERIVED).**
- Per application at 1200 tokens: 36.10 GF.
- Unmerged LoRA adds 1.26 GF per tied application. The boundary blocks have no LoRA.
- T22 encoder = 22 × 36.10 + 20 × 1.26 = **819.4 GF**, vs 866 GF for the 24-block ViT-L encoder.
- T24 encoder ≈ 894 GF, i.e. more than ViT-L's encoder.

**Decoder plus heads (DERIVED, at 1200 tokens, 640×480 output).**
- ConvNeXt stages ≈ 64.2 GF;
- upsamplers ≈ 5.0;
- RGB stem ≈ 11.3;
- shape head ≈ 5.7;
- tap fusion ≈ 3.8;
- total ≈ **90 GF**. The scale module is ≈ 3 GF.

**Whole model ≈ 913 GF vs 1,080 GF MEASURED for MoGe-2 L at 1200 tokens (≈ 0.85×).** This is a memory win first; the compute saving at equal tokens is small. P2 re-measures every FLOP figure.

**K mode reuses the U pass.** The trunk taps, focal head and scale-module anchors and priors are cached. K mode re-runs only the focal fusion, α, FiLM, decoder, shape head and the closed-form solve. Two full forwards are needed only in the +RayIn arm.

**Weights (DERIVED).**
- fp32: 0.764 GB vs 1.324 GB (MEASURED file).
- fp16: 0.382 vs 0.662 GB.
- Weights plus Adam: 3.06 vs 5.29 GB.

**Peak inference memory (SPEC).**
- Mac: ≈ 3.2 GB vs 3.8 GB MEASURED for L, i.e. about −15%. That is borderline against the 0.85× pass mark.
- Activations shrink only by about 8%.
- Measure per device.

#### 1.4 Initialisation (no MoGe weights anywhere)

**DINOv2 code.**
- Copy the DINOv2 module into NEW research_reset/vodepth/third_party/dinov2/.
- Keep both the Apache-2.0 headers and the MIT LICENSE.
- Record a diff against upstream facebookresearch/dinov2 at a pinned commit.
- The student never imports through the `moge` package.

**DINOv2 weights.**
- The single source is the hub `.pth` (`dinov2_vitl14_pretrain.pth`). Do not use the HF transformers-format repo, whose keys will not strict-load (SPEC).
- Load with `torch.load(weights_only=True)`.
- Meta publishes no checksum, so record a self-computed sha256 on first fetch.

**Trunk.**
- Boundary blocks are copied as they are.
- Each pair: W_s = (W_a + W_b)/2.
- LoRA_u = rank-r truncated SVD of (W_u − W_s), with √σ split across the two factors, and alpha = r.
- Biases, norms and LayerScale are copied per application.

**Decoder.**
- trunc-normal 0.02;
- the last conv of each stage is zero-initialised;
- FiLM is zero-initialised;
- the tap gate starts uniform.

**Heads.**
- Focal bias = train-bucket mean log f_n; log σ_f bias = log 0.3.
- μ_s and a_k biases = train-bucket median canonical log-scale; log π_k bias = log π_0 − log 64.
- a = 0; b' = −4 (b ≈ 0.018, SPEC).
- log τ_K starts at the median log(1/σ_f²) of the initialised head.

---

### 2. Gates, owner questions, standing rules

#### 2.1 Blocking gates

**O-0, track precondition.** Either:
- (a) research_autonomy/experiments/X6_claim1/PROTOCOL.md reads "REGISTERED", with a date, in its own commit (it currently reads "DRAFT, NOT REGISTERED"); or
- (b) the owner's own words waive that precondition.

In addition, the owner states that VO-Depth replaces or extends D83(5)'s plan to "copy the four-model ensemble" (OWNER_2026-12-23d point 5; STOPPED_2026-12-23.md).

**O-1, owner authorization.** A D-entry after D97 in research_autonomy/DECISIONS.md quotes the owner's reply, with its date and its source file in context/driver/. The reply:
- reconciles D83(5), D92 and STOPPED_2026-12-23.md;
- extends the AGENTS §3 Mac exception to VO-Depth P0, P1 (naming P1e and P1f) and P4;
- names the GPU machine and GPU type, and gives a device-hour cap;
- says Lambda yes or no.

**Until O-0 and O-1 exist, nothing is built, downloaded or run** (X11 precedent, D94/D95).

First action after O-1: append the owner's VO-Depth messages, verbatim and dated, to campaigns/v5_macos_20261216/RULES.md under "VO-Depth session", and hash them into events.jsonl.

**O-2, plan and review.**
- PLAN_1PAGE.md is a generated extract (see the plan-of-record rules). It contains every D83(5) item, or names each item the owner waived:
  - measured time and memory of the teacher and of each comparator on the same GPU;
  - allowed training data;
  - a licence line for each model;
  - GPU hours;
  - the cheap first test (P1);
  - the speed and memory pass marks set in advance (§0);
  - a "best single released model" comparison row.
- REVIEW.md (owner, or a reviewer agent the owner authorises) and LEAD_CHECK.md, as for X11.
- P4 and all GPU work wait for the owner's reply.

**O-3, licences.**
- DINOv2: Apache-2.0 for code and weights, per the README. Re-check the model card before download.
- MoGe-2 weights are CC BY-NC-SA (D9). Every checkpoint trained with L_shapeT is **NC-SA-pending**: VO-Depth, G-L, G-B and the ablations. It is legally unsettled whether weights trained on a model's outputs count as adapted material, and this plan claims neither answer.
- Only G-noT, and the S0 stage that uses the DINOv2 teacher alone, are free of MoGe-2-output lineage.
- DINOv2 initialisation keeps the weights' lineage clean but removes no obligation that comes from distillation.
- Dataset terms (Hypersim, TartanAir, Taskonomy, ARKitScenes, AV2) also bind any release. Hypersim and TartanAir terms are UNVERIFIED.
- Nothing is released.
- Executors never type "I ACCEPT".

**O-4.** The owner names a fresh final cohort, or the report says "no final test".

**O-5.** Hypersim and TartanAir count in ranking only by an owner D-entry.

#### 2.2 One owner question sheet (default is NO on silence)

Send these questions once:
- (a) Waive or keep the X6 registration precondition? Does VO-Depth replace or extend D83(5)?
- (b) Mac scope: P0, P1 (including P1e and P1f) and P4, with a **5.4 GB** download cap?
- (c) GPU type, machine and device-hour cap? Lambda yes or no?
- (d) Are MoGe-2-distilled checkpoints accepted as research-only and NC-SA-pending?
- (e) Final cohort, or "no final test"?
- (f) Hypersim and TartanAir in ranking? (Default: no.)
- (g) Optional committee arm G5 and new comparator adapters? (Default: no.)
- (h) Is a reviewer agent authorized for REVIEW.md?

**Owner answers so far:**

| Question | Answer | Owner's words, verbatim | Date |
|---|---|---|---|
| (b) Mac scope | **YES**: P0, P1 (including P1e and P1f) and P4, with a 5.4 GB download cap. All other AGENTS §3/§4 limits still apply (30 GB campaign cap, one compute job at a time, memory monitoring). | "Approve Mac phases" | 2026-12-24 |
| (a) X6 registration precondition | **WAIVED** for VO-Depth. X6 may stay DRAFT; VO-Depth does not wait for it. | "Waive it" | 2026-12-24 |
| (a) second part: does VO-Depth replace or extend D83(5)? | Not answered. Until the owner answers, VO-Depth runs **alongside** D83(5) and replaces nothing. | — | — |
| (c)–(h) | Not answered; default NO | — | — |

Effect on the gates:
- **O-0 is satisfied** by option (b), the owner's own words waiving the precondition. An executor records the waiver as a D-entry in research_autonomy/DECISIONS.md, quoting "Waive it" with its date. The waiver changes nothing in X6 itself, and does not register its protocol.
- The (b) answer covers the Mac-scope part of O-1. An executor records it as a D-entry as well, quoting the line above, before acting.
- **The Mac phases P0, P1 and P4 are unblocked**, once both D-entries exist. The parts of O-1 for the GPU machine, the GPU type and the hour cap stay open. They block only GPU work.
- Nothing GPU-side is authorized. The P4 Mac smoke run is in scope; P5/P6 GPU training is not.

**Owner rule, cleanup after the Mac phases** ("delete the downloaded stuff after ok?", 2026-12-24):
- When P0, P1 and P4 are finished, or stopped for good, delete every campaign-downloaded or campaign-created data file in DepthModelMax_Research/.scratch/v5_macos_20261216/:
  - DINOv2-L and teacher weights;
  - dataset subsets;
  - caches;
  - temporary checkpoints, including P4 smoke checkpoints.
- Keep only text: results, logs, configs, manifests, per-image CSVs, summaries, hashes and code. This matches the repo's text-and-code-only state.
- Before deleting, flush and verify the metrics and records (AGENTS §4). Record each deleted path, its size and its sha256 in download_ledger.json with cleanup status "deleted".
- Delete only ledger-listed paths verified to be inside the scratch root. Do not follow symlinks, and do not touch pre-existing user data or shared caches.
- A later phase that needs the weights downloads them again within its own approved budget.

Report to the owner only at a pass, an important failure or a decision (OWNER_2026-12-23d). Keep about 15% of usage in reserve.

#### 2.3 Standing rules

**Environment.**
- Prefix every Python command with `source /Users/Shared/Code/Globals/globalEnv/bin/activate && python …`.
- No new venv, no upgrades. New main files use the AGENTS §1 template.
- No `torch.cuda` on Mac paths; use depthModelMax/v5/backend.py.

**Mac limits.**
- One heavy job at a time, batch 1, fp32, explicit step and time limits.
- Stop if free memory drops below 20% or swap grows by more than 768 MiB.

**Ledger and storage.**
- The only active ledger is campaigns/v5_macos_20261216/download_ledger.json. It currently records downloaded_bytes_total 2,437,784,663 and limit_bytes 30,000,000,000.
- Add a header entry that quotes both prior totals.
- Remaining Mac budget = min(30e9 − all bytes ever recorded in both the v5 and v6 ledgers, 7,166,731,863 B per v6 download_ledger.json:1038).
- Record the formerly retained 676,163,601 B cohort as "absent at VO-Depth start; not re-downloaded".
- Write each ledger entry before the download.
- Mac download cap for this build: **5.4 GB**.
- Create the scratch directory DepthModelMax_Research/.scratch/v5_macos_20261216/ and register it in the ledger. Set HF_HOME, TORCH_HOME and TMPDIR inside it.
- Caches such as the P1e tap cache count against the 30 GB temporary limit.
- No download/delete/redownload loops. Never touch shared caches.

**Code.**
- New code only in NEW research_reset/vodepth/.
- Do not edit V2–V4, trainer.py, cli.py, moge_pinned or the archives.
- Run `grep -ri moge research_reset/vodepth/{model,tied,camera,scale,decoder,losses}.py`; it must return nothing. Loaders and teacher wrappers are exempt.

**Commits.**
- Use explicit pathspecs only, for example `git add research_reset/vodepth research_reset/tests/test_vodepth.py research_reset/configs/vodepth_*.json`.
- Never `git add -A` or `commit -a`. Never push.
- Never commit reasonedIdeas/REASONED_IDEAS.md. Snapshot it to campaigns/v5_macos_20261216/historical_analysis/REASONED_IDEAS_snapshot_<sha256>.md and record the hash in events.jsonl.
- Record `git rev-parse HEAD` and `code_identity()` with every run.

**Data firewall.** Never train, select or estimate on:
- the 10 benchmarks, VKITTI2, RELLIS-3D or X6 fresh sets;
- Booster, SPECTRA, ZEDD, FIORD, or the RealX3D, ZüriPano and Holo360D reserved data;
- locked ETH3D;
- any group whose V6 bucket is confirm or final.

If the V6 keys for ARKit, AV2 and Taskonomy cannot be reproduced exactly from the V6 fetch scripts, exclude every group whose V6 bucket is ≥ 60 under both candidate key spellings, or stop and ask.

**Previously evaluated groups.** Compile the list from two sources:
- S6, S7, S11, S12, the E-series and V6;
- research_autonomy: EXPERIMENT_LEDGER.jsonl, the per-test group files, C1/R4 training, K22/K23/K41/K1b, the X6 rehearsal on DDAD and AV2, and the D84 AV2 check.

Hash the list and exclude it from both dev splits. If any source cannot be resolved to group IDs, exclude that whole family from ranking (not from training) and say so. Never guess. Run `check_disjoint` with the clone map VKITTI2→KITTI.

**Selection discipline.**
- dev-select makes every choice. dev-estimate and confirmation are each read once.
- Scoring code is reviewed and committed before scoring.
- Loss weights, learning rates and arm definitions may be amended only by a dated entry made before the arm they apply to starts. Never mid-arm, and never after any dev-select number for that arm exists.

**Cluster.**
- The default target is iLab Slurm.
- Before every sbatch, read ACTIVE_JOBS.md and X6 PROTOCOL.md. If X6 has a queued or running job, or its next step needs GPUs, do not submit.
- Use `--nice`. Never cancel or touch X6 or X11 jobs.
- At most 4 GPUs per job and at most 7 days.
- Copy checkpoints from /freespace/local to /common/users, within its 100 GB quota.
- The owner runs `ilab login`; never ask for a password.
- Weights go to `$VO/weights/hf`, with HF offline inside jobs.

**Teachers.** Frozen, in `eval()`, no gradients. Logs of record are `.txt`.

**Never open credential files.**

#### 2.4 Records

- **Authoritative state:** NEW research_autonomy/experiments/VODEPTH/STATE.md.
- research_autonomy CURRENT_STATE.md, HANDOFF.md and ACTIVE_JOBS.md each get one line per phase change.
- **Mac raw artefacts:** campaigns/v5_macos_20261216/experiments/VOD-E###_<name>/, pointed to from STATE.md. Each folder holds config.json, command.txt, stdout.txt, stderr.txt, per_image.csv, summary.json and environment.json. After each experiment, update results.csv and events.jsonl.
- **GPU records:** research_autonomy/experiments/VODEPTH/. They hold GPU_HOURS.md (every job counts, including failed ones), `<arm>/log.txt`, EXPERIMENT_LEDGER.jsonl and context/COMMIT_CONTEXT.md.
- Every number states its protocol (common/native, U/K, raw/aligned), tokens, precision and device.
- Verify the real exit status of every run.

---

### 3. Phases with kill and go rules

**Order:** O-0 → O-1 → P2a → P0 → P1 → P2b → O-2 reply → P3 → P4 → P5 → P6.

#### P2a. Code needed before measurement (CPU tests on tiny random ViTs only)

All files are in research_reset/vodepth/.
- `third_party/dinov2/`: the vendored copy described in §1.4.
- `tied.py`:
  - `SharedWeights`: matrices only.
  - `TiedApplication`: owns its biases, norm1/norm2, ls1/ls2 and LoRA. It computes `F.linear(x, W_s, b_u) + (alpha/r)(x A_uᵀ)B_uᵀ`. drop_path is 0.
  - `build_trunk(state, spec)`, with spec `{drop, pairs, untied, rank, init}`. Taps are given as application indices.
- `count.py`: sums `p.numel()` over `parameters()` and asserts ≤ 248,176,158.
- `sweep.py`: tap fidelity (per-tap cosine and relative MSE, CLS cosine) and the P1d ridge probe.
- `devpanel.py`:
  - first runs a **dry-run plan** that calls `size_of` (net.py:71) for every candidate group and prints the projected bytes per family;
  - has its own byte cap;
  - refuses to run without LICENCES_ACCEPTED.json;
  - writes dev_eval index files.
- `profile.py`:
  - latency;
  - peak memory: MPS driver memory max and RSS, CUDA `max_memory_allocated`;
  - FlopCounterMode GFLOPs.
- `baseline_teacher.py`: the teacher at a chosen token count, with one forward giving U and K.

Tests 1–4, 9, 10, 15 below.

#### P0. Setup and baselines (Mac)

**P0.1 Pre-registration.** Extract this section's §0, all P1 and P5 rules, the T_off rule and the peak-memory mark into PASS_MARKS.md, and hash it into events.jsonl before any data are seen. Two amendments are recorded:
- drop the "V5 geo-mean" condition (that cohort was deleted in 24e1dfd);
- E020 and H001 are not used for decisions.

**P0.2 Environment.** Record torch, MPS, disk and RAM. Run `python -m pytest research_reset/tests -q`:
- record the actual pass/fail;
- list pre-existing failures by test id;
- the new tests must not change their status;
- never weaken tests.

**P0.3 Existing assets, then downloads.**
- Search for a file with SHA 280741fd… via `RR_CKPT_VITL` and the campaign paths. Download only if none is found.
- Fetch T_off from upstream commit 74fbce05 (a tiny ledger entry). If that fails, T_off = 3600. Fix it before P0.5.
- Abort any item more than 15% over its estimate. Cap 5.4 GB ≈ 1.15 × 4.69 GB (DERIVED).

| Item | Estimate | Use |
|---|---|---|
| DINOv2-L/14 `.pth` | ≈ 1.22 GB (DERIVED) | Student init, S0 teacher |
| DINOv2-B/14 `.pth` | ≈ 0.35 GB (DERIVED) | G-B probe row |
| MoGe-2 ViT-L | 1,323,815,904 B (MEASURED), SHA verified | Teacher and baseline |
| MoGe-2 ViT-B (optional) | ≈ 0.42 GB, abort above 0.6 | Compact baseline row |
| Dev-select panel | ≤ 0.6 GB, set by the dry run | P0/P1 evaluation |
| Train-bucket frames | ≤ 0.6 GB, set by the dry run | P1e, P1f, P4 |

Taskonomy has a per-building tar overhead: about 40 MB or more per building, SPEC. 48 buildings could cost about 1.9 GB, so the default is about 12 buildings × 4 frames, unless the dry run shows otherwise. Per-family caps are written from the dry run before any fetch.

**P0.4 Splits.**
- b = `group_bucket(dataset, group, salt='vod1')`: train [0, 79], dev-select [80, 89], dev-estimate [90, 99].
- Apply the firewall; run `check_disjoint` and test 10.
- From dev-select, take a hashed 120-image fidelity subset and a hashed 64-image monitoring list.
- Do **not** apply the Taskonomy rgb-tar > 3.0 GB filter when sampling dev-estimate groups. Record that filter as a training-mix bias.

**Power.** n = ((1.645 + 0.84)·σ / 0.0198)², with σ estimated from P0.5, P1 and P4. Compute joint U ∧ K ∧ per-family power by simulation. If power is below 80%, the owner either registers a wider margin or a larger dev-estimate before P5; otherwise stop.

**P0.5 Baselines** (cap 4 h wall-clock; any row not reached is recorded "not run"). MPS fp32, batch 1, on dev-select, with U and K from one forward each:
- MoGe-2 L at 1200, 1800 and T_off;
- MoGe-2 B at 1200 and T_off.

Profile each model in a fresh process. Freeze f_c and the focal and scale priors from train-bucket frames.

**T\* rule.** T\* = 1200 unless L@1200 is more than 2% worse than L@1800 under U or K. In that case T\* = 1800, and 1200 stays as an arm.

#### P1. Cheap Mac decisive tests (heuristics, never parity claims)

- Total cap 11 h; P1f alone has a 6 h cap.
- Results are checkpointed per configuration. Anything not reached is recorded "not run".

| Step | Question | Configurations | Data | Cost (SPEC) |
|---|---|---|---|---|
| P1a | Exactness | Full-rank tied T24 vs untied DINOv2-L, **float64 on CPU**, max\|Δ\| ≤ 1e-6 × RMS(tap) per tap | 8 images | minutes |
| P1b | Which 2 blocks to drop | Single-block skip of B1..B22, then greedy second drop | 120 images | ≈ 35 min |
| P1c | Zero-shot tying fidelity (diagnostic only) | T22 and T24 × {svd32, svd64}, plus F9-svd32 | 120 images | ≈ 5 min |
| P1d | Do tied features carry depth? | Ridge probe of mean-removed log-depth from 4 taps; untied L, the variants, untied B; group-wise 5-fold CV; G = SI-log RMSE, with group-bootstrap CIs on G(X) − G(L) and G(B) − G(L) | 240 images | ≈ 30 min |
| P1e | Is the anchor solve worth its parameters? | On **cached** fp16 untied-L taps (≈ 9.8 MB/frame, DERIVED; ≈ 2.9 GB for 300 frames of scratch), with GT shape: anchors vs an equal-size single-μ_s module, ≤ 3,000 steps each, identical cached tensors | train-bucket set; dev-select | ≈ 2 × 1 h |
| P1f | Can tying be healed? | Train LoRA, per-application biases, norms and LayerScale on L_heal; T22-r32 (or the P1 survivor); ≤ 3,000 updates of batch 1 × accumulation 4; per-application gradient checkpointing; only the DINOv2-L teacher loaded. Log s/update over the first 20 updates and re-plan (≈ 6.4 s/update gives ≈ 5.3 h, DERIVED); log the peak before update 10 and abort if it exceeds 12 GB | train-bucket set | ≤ 6 h |

**Rules** (pre-registered):
1. **Exactness.** P1a fails → stop.
2. **Drops.** Drop the 2 blocks with the lowest mean tap relative MSE. If either drop raises tap-4 relative MSE by more than 2× the median single-skip value, T24 becomes the default.
3. **Zero-shot results.** P1c and P1d zero-shot results are diagnostic only and never kill the route. They set the order in which variants are tried and the rank.
4. **Rank.** r = 64 if svd64 closes more than 30% more of the B→L probe gap than svd32; otherwise r = 32. If the CI of the B→L gap includes 0, the probe is "uninformative". Use tap-fidelity order instead and keep r = 32.
5. **Anchors.** Keep anchors if the upper bound of the paired group-bootstrap log-scale-error difference (anchors − single) is below 0. Otherwise the default becomes −anchors, and anchors become an arm. A non-significant result is not evidence either way. Report the training-set size and the anchor attention entropy.
6. **Healing kill (the only route kill).** It applies to a healed trunk that finished its planned budget, either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap: (G(B) − G(healed)) / (G(B) − G(L)) ≥ 0.7.
   - If it fails, try the next milder variant (T22 → T24 → F9) once.
   - If all fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design.
   - If P1f was truncated, not authorized, or the probe is uninformative, the result is "not decided; GPU S0 and G1 decide".
7. **Decision memo.** Write it (frozen spec JSON + sha256) before P2b.

#### P2b. Full implementation

All files are in research_reset/vodepth/.

- `camera.py`:
  - `RayCode`;
  - FiLM;
  - `FocalHead`;
  - `fuse_focal(μ_f, σ_f, log f_K | None, τ_K)`;
  - `alpha` (b via softplus);
  - the flip rule.
- `scale.py`: `ScaleModule` and `solve_scale`, as specified in §1.1.
- `decoder.py`: includes the 1x1 64→32 stem adapter and the bilinear output resize.
- `model.py`:
  - `VODepth.forward(image, num_tokens, K=None)`;
  - `infer(image, num_tokens, fov_x=None, use_fp16=False)` returns `depth`, `points`, `intrinsics`, `mask`. fov_x is routed as the K observation. The trunk outputs are cached for the K-mode rerun.
- `losses.py`.
- `train_vodepth.py`: its own train_step, adapted from trainer.py:243-305. It reuses only the optimiser, scheduler, EMA, atomic save/resume and loader members.
- `preflight_vod.py`, run on the target GPU:
  - 8 samples, bf16 vs fp32 loss within 1%;
  - peak memory, img/s and the largest batch B;
  - at least 4 loader workers per GPU;
  - writes a pass/fail JSON.
- Evaluation wrappers: `baseline_vodepth.py`, `baseline_teacher.py`, `score_relative.py`.
- `vodepth.sbatch`: an iLab chain with `afterany` dependencies, resume, checkpoints every ≤ 30 min, and refusal to submit at the cap.
- **Lambda.** No Lambda code or launch unless O-1 names Lambda; research_reset/deploy/train.sh cannot launch this model.
- Configs: research_reset/configs/vodepth_{T22,T24,F9}.json, marked "NOT APPROVED" until the owner signs.

**Tests** (research_reset/tests/test_vodepth.py; CPU; tiny random DINOv2 with depth 6 and dim 64):
1. Output shapes at 2 aspect ratios and 2 token counts.
2. Identity: full-rank tied equals untied (float64, relative bound); zero-init FiLM changes nothing; τ_K → 0 gives f* = μ_f.
3. Deleting a block with remapped taps equals Identity substitution.
4. The parameter count equals §1.2 for every variant and rank, and is under the cap.
5. Ties survive deepcopy, `AveragedModel` and save/load, and are counted once.
6. Gradient checkpointing wraps TiedApplication only.
7. LoRA and bias gradients are isolated per application.
8. Gradient paths:
   - no gradient flows to the trunk through the rays;
   - log f* is stop-gradient in the depth output;
   - b ≥ 0;
   - the scale/focal gradient into the trunk and the tap-fusion projections is exactly 0.1×.
9. No `torch.cuda` on Mac paths.
10. The firewall rejects known confirm/final groups.
11. Every parameter is in exactly one optimiser group.
12. U mode receives no GT-derived quantity.
13. Zoom: a crop by k gives f_n' = k·f_n, and the target log-depth is unchanged.
14. The scale solve equals a brute-force weighted mean, with the A_k pipeline of §1.1.
15. After `VODepth(...)` is built:
    - no `moge.model` module is in `sys.modules`;
    - no state_dict key contains "moge";
    - the grep rule passes.

**Kill:** any test fails → no P4. Any configuration over the cap → redesign.

#### P3. Teacher signals

- **Stage-0 teacher: frozen untied DINOv2-L**, run online on the same tensor.
  - L_heal = Σ over the 4 taps of [(1 − cos) + ‖f − f^T‖² / ‖f^T‖²] + (1 − cos) on CLS.
  - Plus a per-pair term: each pair's output vs the teacher's original two-block output.
  - Healing never uses MoGe-2 features.
- **Stage-1 shape teacher: frozen MoGe-2 ViT-L**, online and never cached.
  - Same tensor and token count.
  - Recovered depth under the same camera policy, mean-removed log-depth ellT, and the teacher mask.
  - Dense depth plus mask is ≈ 1.2 MB per view at 640×480 fp16 (DERIVED). The older 9.8 MB figure was the size of the four encoder taps.
- **Scale and focal come from GT only.** All five families carry metric GT and intrinsics.
- **Optional committee arm G5:** owner OK required; marked "outside same data".
- **Guards** (every step on the Mac, every 100 steps on the GPU):
  - teacher input equals student input;
  - teacher `training == False`;
  - no gradients through the teacher;
  - equal token counts;
  - a fixed probe reproduces stored teacher outputs to ≤ 1e-3 every 1,000 steps;
  - ARKit `depth_unit` = 1;
  - no R3_explore sampling and no UniDepthV2 stretch path.

#### P4. Mac smoke training (after the O-2 reply; correctness only)

**Setup.**
- Frozen P1 spec, MPS fp32, batch 1 × accumulation 4, T\*.
- Losses on CPU, with the MPS LayerNorm fix.
- Per-application checkpointing is **on**.
- Load only the teacher the current stage needs: DINOv2-L in S0, MoGe-2 in S1. (DERIVED: without these measures, the peak is ≈ 13–14 GB.)

**Trainable:** LoRA, per-application parameters, decoder, heads and camera. Shared and boundary weights are frozen.

**Steps.**
- 150 updates of S0.
- Then 300 updates of S1, or 60 min, whichever comes first.
- Checkpoint at S1 update 150; kill and resume once.
- T24 and −anchors run 100 updates each, for code coverage.

**Stops.**
- Peak above 12 GB (checked before update 10, and throughout).
- Swap grows by more than 768 MiB.

**Checks.**
- All losses finite.
- A improves on 20 monitoring images.
- The guards and tests 5–8 hold on the real model.
- Resume reproduces the next loss within 1e-6.
- s/update and peak memory are logged.

**Failure rule.** Any check fails → fix it, add a regression test, rerun P4 once. A second failure → no P5; report to the owner.

#### P5. GPU training (after O-1 with a cap, the O-2 reply and preflight)

**Preconditions.**
- The device is named, and the cap is in **device-hours of that GPU type**.
- X6 checks are clear.
- LICENCES_ACCEPTED.json exists.
- Preflight passed.
- Power passed, or the owner registered a wider margin or a larger dev-estimate.

**Throughput anchor.** Planning anchor: C1 ran at 13.6 img/s at 1200 tokens on an RTX 4500 Ada (MEASURED, research_autonomy RESOURCE_LEDGER.md:11). C1 is a different model, so the G0 measurement replaces this figure. A 3090 has roughly 0.2–0.25× the bf16 throughput of an A100 (SPEC).

**Data.**
- Check the existing staged data on the host first. Write the ledger entry in research_autonomy RESOURCE_LEDGER.md / DATASET_PROVENANCE.md before any fetch.
- Pilot: `prepare_data.sh pilot 30000` (≈ 47 GB download, ≈ 15 GB prepared), byte cap 50 GB, abort at the cap.
- Each frame is filtered through the vod1 roles.
- Growing to ≥ 100k frames (≈ 157 GB download, ≈ 50 GB prepared; DERIVED, linear) needs an owner-approved cap, a per-host disk check, and prepare-then-delete-raw per group.
- Family weights: Hypersim .139, TartanAir .139, ARKit .239, Taskonomy .278, AV2 .206. These initial values come from a published recipe (cited); any change is chosen on dev-select only.
- ARKit and AV2 use `finite_depth_mask: only_known`.
- The Taskonomy > 3.0 GB building exclusion is stated.
- The train-frame count is reported beside every result.

**Camera augmentation.**
- K mode on p = 0.5 of samples, else U.
- In K mode, with p = 0.3, perturb log f_K by N(0, 0.15²) (SPEC).
  - Honest limit: this cannot teach the unknown cause of the RELLIS-3D harm.
- Crop/zoom k ∈ [1.25, 2], with an exact intrinsics update and the flip rule.

**S0 (heal).**
- Trunk only, L_heal, 0.3M samples at T\*.
- LR 2e-4 for LoRA and per-application parameters; 2e-5 for shared and boundary weights.
- **Gate to S1:** tap-4 cosine ≥ min(0.95, P1f healed value − 0.01), AND rule 6 holds on the S0 checkpoint. If P1f did not run, the bar is a fixed 0.95, and the record says "healing untested on Mac".

**S1.**
- S1a (first 10%): trunk frozen.
- S1b: all parameters.

L = L_gt + 1.0·L_shapeT + 0.5·L_scale + 0.2·L_focal + 0.1·L_featT + 0.1·L_zoom

- **L_gt** = mean |log D − log D_gt| + mean |ell − (log D_gt − mean log D_gt)| + 0.5 × multi-scale log-depth gradient L1. The gradient term applies to the synthetic families only.
- **L_shapeT** = mean |ell − ellT| + 0.5 × gradient L1 against ellT, over teacher mask > 0.5. It is set to 0 in G-noT.
- **L_scale.**
  - s_gt = mean_valid(log D_gt − ell) − α·log(f*/f_c), with every right-hand term detached.
  - L_scale = (s* − s_gt)² + 0.5·NLL(μ_s, var_s; s_gt) + 0.5·mean_k NLL(a_k, π_k; a_k^gt).
  - a_k^gt = the A_k-weighted mean of (log D_gt − α·log(f*/f_c)), detached.
  - The anchor term is dropped in −anchors.
- **L_focal** = Gaussian NLL of (μ_f, σ_f) against log f_n^gt.
- **L_featT** = L_heal on 25% of steps.
- **L_zoom** (25% of steps):
  - metric log-depth agreement on the overlap;
  - + (log f*_crop − log f*_full − log k)²;
  - + 0.1 × anchor agreement, for anchors with more than 50% of their attention mass inside the overlap (SPEC).

**Optimisation.**
- AdamW (0.9, 0.999); weight decay 0.01 on matrices only.
- Learning rates:

| Parameter group | LR |
|---|---|
| Shared and boundary trunk weights | 1e-5 |
| LoRA and per-application parameters | 1e-4 |
| Decoder, heads and camera | 2e-4 |

- 1k-step warm-up, then cosine to 0.1×.
- Clip 1.0; skip non-finite steps.
- bf16, with checkpointing per test 6.
- EMA 0.999; SWA after the plateau.
- Global batch 32.
- **G2 only:** random tokens in [T\*, T_off] for the last 20%, with the teacher at the same T. All other arms run at T\*.
- Atomic sha256 checkpoints every 2% of an arm and every 30 min.
- Monitor: every loss term, img/s, memory, R and A, τ_K, α, anchor entropy, tap-gate weights, hours vs cap.

**Arms** (same seed and data order unless stated):

| ID | Arm | Samples |
|---|---|---|
| G0 | Throughput calibration | 2 h |
| S0 | Heal | 0.3M |
| **G1** (decisive) | VO-Depth vs G-L | 0.3M each |
| G3r / G-L | G1 arms continued | to 0.6M |
| G-B | DINOv2-B trunk | 0.6M |
| **G-noT** (mandatory) | Frozen spec, L_shapeT = 0, L_featT kept | 0.6M |
| G3a | −anchors (or +anchors) | 0.6M |
| G3b | Known K as override, α ≡ 1 | 0.6M |
| G3c | −zoom/equivariance | 0.6M |
| G4 (optional) | G3r, seed 1 | 0.6M |
| G2 | Main: frozen spec, full recipe, seed 0, **from scratch** (not continued from G3r) | 2.4M |
| ctl | Teacher + train-bucket constant (CPU) | 0 |

**Compute** (planning, DERIVED, UNVERIFIED until G0).
- An S1 sample costs ≈ 6.1 TF: student 3.65 + teacher 1.08 + zoom 1.18 + L_featT 0.22.
- An S0 sample costs ≈ 4.14 TF.
- Optimistic throughput is 6 img/s per A100, which totals **≈ 355 A100-h**: G0 2, S0 9.3, G1 28.5, extensions 28.5, G-B 27.8, G-noT 27.8, G3a–c 83.3, G2 132.4, evaluations ≈ 15.
- **The planning value is 3 img/s**, since COMPUTE_BUDGET.md implies 0.6–2.2 img/s for the MoGe-2 recipe. At that value the total is **≈ 690 A100-h**. This figure goes into GPU_HOURS.md.
- The owner sets the real cap in device-hours. If the cap binds, cut in this order: G4 → G3c → G3b → G3a → the length of G2.
- G-L, G-B and G-noT always match G3r's sample count. Never exceed the cap.

**Kill and go rules.**
- **G0:** below 3 img/s → re-plan and ask the owner.
- **G1:** paired dev-select comparison, raw AbsRel, U and K, bootstrap by group ID. Kill the tied design if the upper bound of log(VO / G-L) exceeds log 1.03 under U or K, or any ranking family exceeds 1.10. Fallback: T24, then F9, each with one more 0.3M pilot if the cap allows.
- **Project kill:** G1 R vs the teacher above 1.25, or above 1.20 with less than 2% improvement over the last 25% of the pilot.
- **G2 interim** at 25%, 50% and 75%: stop if the log-sample fit projects R(100%) > 1.02 × (1 + e).
  - e = |log R_actual(G3r at 0.6M) − log R_projected from G1's 0.3M curve|, minimum 0.01.
  - e is computed before G2 starts.
- **Divergence:** restore the last checkpoint and halve the LRs once. A second divergence stops the arm.
- **Cap reached:** stop and checkpoint.
- **Frozen candidate** = G2 if it completes. Otherwise G3r, labelled "0.6M, G2 not run".

#### P6. Evaluation

1. **dev-select.**
   - VODepth.infer at T_off and T\*, U and K, zooms {1, 1.5, 2}.
   - Native protocol: max_area = the largest h·w in the panel. Otherwise the protocol is labelled "common ≤ 0.4 MP".
   - Choose EMA / SWA / raw, then freeze.
2. **dev-estimate (read once).**
   - Rows: frozen VO-Depth, teacher, teacher + constant, G-L, G-B, G-noT, MoGe-2 ViT-B.
   - Primary at T_off, secondary at T\*, U and K.
   - Δ with bounds; `winners_curse`.
3. **Confirmation (one shot; never ranks).**
   - Run the vendored eval_baseline.py with the two wrappers on `Ruicheng/monocular-geometry-evaluation`, rev 574610d7…, via prep_mogeeval.py, with the config from 74fbce05 (hash recorded).
   - **Gate (a):** raw AbsRel and δ1 on NYU, KITTI, ETH3D-unlocked, iBims-1, DDAD, DIODE and HAMMER, U and K. Equal-weight mean log-ratio with upper bound ≤ log 1.02; no benchmark above 1.10.
   - **Gate (b):** relative geometry on all 10 benchmarks.
   - **Field rows:** MoGe-2 L/B, UniDepthV2, MetricAnything (pointmap), UniK3D, FoundationGeo, plus the best single released model. Depth Pro, Metric3D v2 and DA3-Metric are "not measured" unless the owner approves adapters.
   - The benchmarks are exposed; state this.
4. **Final test:** only on an owner-named fresh cohort; otherwise "no final test".
5. **Size, memory and compute:**
   - unique params and weight bytes (gated);
   - peak memory at T\* and T_off, MPS fp32 (pass mark) and GPU fp16;
   - GFLOPs and latency, same device and session.
6. **Also report:**
   - zoom inconsistency vs L's 0.105 at k=1.5;
   - focal error under U;
   - τ_K, α, anchor entropy and tap-gate weights;
   - A next to R;
   - ablations as paired Δ vs G3r, counted helpful only if the upper bound is below 0 AND |effect| > |G3r − G4| (if G4 was run; otherwise "seed noise not measured");
   - all failures and coverage.
7. **results.csv:** one row per (model, split, dataset, U/K, raw/aligned, tokens, precision, device), with status and protocol fields. Negative results are kept.

---

### 4. Risks and fallbacks

| Risk | Mitigation or fallback |
|---|---|
| Tying damages dense features. A dense precedent exists only for segmentation (RD-ViT, arXiv 2605.03999, trained recurrent from the start); there is no precedent for converting a pretrained trunk for metric depth | P1f/S0 healing with rule 6; the T24 → F9 fallbacks; the G1 tied-vs-untied kill |
| LoRA rank too small | r=64 variants, chosen by rule 4 |
| Drop plus tie stacked | Rule 2 switches to T24 |
| Recipe gap vs the leaders | G-L measures it. Parity odds (SPEC): ≈ 0.15–0.25; beating MoGe-2 L ≈ 0.05; beating the field < 0.05 |
| Result is "MoGe-2 distilled into DINOv2" | G-noT is mandatory; A is reported; originality is claimed only from G-noT vs G3r |
| Anchors collapse to one region | P1e gate; entropy monitor |
| α or τ_K collapse | G3b; U and K reported separately |
| Memory win smaller than the weight cut | Weights −42.3% (DERIVED); peak has a pre-registered mark; Mac ≈ −15% (SPEC) |
| Mac out of memory | Checkpointing; one teacher at a time; abort before update 10 if the peak exceeds 12 GB |
| Throughput half the plan | 3 img/s planning value; cut order; G0 is the authority |
| Licences | O-3; no release; G-noT as the licence-clean candidate |
| Storage | Teachers online, no dense caches; 5.4 GB Mac cap; 50 GB GPU pilot cap |
| bf16 preflight fails | fp32 (≈ 2× hours); shrink ablations first |
| Cluster | sbatch chain with resume; X6 priority rules |

### 5. Deliverables

- **Code** (committed by pathspec, not pushed):
  - research_reset/vodepth/: tied, count, camera, scale, decoder, model, losses, train_vodepth, sweep, devpanel, profile, preflight_vod, the baseline wrappers, score_relative, vodepth.sbatch and third_party/dinov2;
  - the tests;
  - the configs, marked "NOT APPROVED".
- **Mac records:**
  - PASS_MARKS.md (extract) and its hash;
  - the REASONED_IDEAS snapshot;
  - vod_splits.json;
  - the P0 baselines;
  - the P1 tables, figures and data;
  - the P1 decision memo and its hash;
  - the P4 report;
  - ledger updates;
  - closeout cleanup of ledger-listed scratch only.
- **GPU records:**
  - STATE.md, PLAN_1PAGE.md (extract), REVIEW.md, LEAD_CHECK.md, GPU_HOURS.md;
  - per-arm logs and sha256 checkpoints;
  - the dev and confirmation tables;
  - the size/memory/latency table;
  - ablation CIs.
- **FINAL_REPORT section:**
  - parity / beat / fail under U and K at T_off and T\*, next to G-L, G-B, G-noT and the constant control;
  - parameter count (190,983,055 default, or the variant used);
  - measured memory;
  - exposure statement, licence status and negative results.
- **Owner handoff** (one page), ending with the single next command.

**Originality statement.** VO-Depth is a new combination; no single part is new:
- relaxed (per-application LoRA) tying of a *pretrained* DINOv2-L trunk, for *single-image* metric depth, with dense multi-tap decoding;
- self-predicted anchors fused in closed form with a global prior;
- known focal as a noisy observation, fused by inverse variance and gating the canonical-focal relabel;
- a controlled decomposition: tied vs untied (G-L) and teacher vs no teacher (G-noT).

Closest work, to be cited:
- Relaxed Recursive Transformers (2410.20672);
- MiniViT (2204.07154);
- RD-ViT (2605.03999);
- Déjà View / DVLT (Burzio et al., arXiv 2605.30215; multi-view, looped shared block, DINOv2-B initialisation per its model card as summarised in search, not read in full);
- Image-Adaptive Scale Fields (2605.07418);
- AdaBins, ZoeDepth, ScaleDepth, UniDepth, Depth Pro.

P0 task: read the DVLT paper and model card. Record its backbone, its outputs and whether it can run on a single image. If it outputs single-image metric depth, add it as a comparator, run only with owner OK.

**Still UNVERIFIED:**
- the owner's O-0 and O-1 records;
- the DINOv2 HF/model-card re-check;
- LICENCES_ACCEPTED.json;
- Hypersim and TartanAir terms;
- the V6 keys for ARKit, AV2 and Taskonomy;
- the previously evaluated group lists;
- T_off;
- per-group download sizes for ARKit and AV2;
- all throughput and s/update figures;
- data still staged on ilab3;
- comparator adapters.

### Changes after review

- **MoGe naming and lineage.**
  - The vendored DINOv2 is described as a MoGe-modified copy. It is re-vendored into vodepth/third_party with both licences, and test 15 plus a grep rule keep MoGe classes and names out of the student.
  - MoGe is named only as teacher, baseline, citation or path.
  - trainer.py and data.py are declared as reused third-party code.
  - The trunk is not called our architecture.
  - A "VO" disclaimer was added.
- **Prior art and licences.**
  - The DINOv2 licence is resolved to Apache-2.0.
  - The DVLT citation was corrected and the trunk novelty claim narrowed.
  - RD-ViT, Image-Adaptive Scale Fields and the query/bin-head lineage are cited.
  - Row 7 wording was fixed.
  - NC-SA-pending now covers every checkpoint trained with the teacher.
- **Teacher-free control.** G-noT is mandatory (G4 becomes optional), and A is reported next to R.
- **Arithmetic.**
  - Added the 1x1 64→32 stem adapter: total 190,983,055, variants updated, still −42.3%.
  - FLOPs corrected: encoder 819.4 GF, decoder ≈ 90 GF, whole model ≈ 0.85×; the "vs L@1800" claim was deleted.
  - The 9.8 MB figure was relabelled.
  - Download cap raised to 5.4 GB; the 4.3 GB cap was below its own table.
- **Under-specified mechanics.** The scale solve, the gradient paths (stop-gradient focal in the output, b ≥ 0, ×0.1 placement) and K-mode tap reuse are now specified.
- **P1 rules.**
  - Zero-shot P1 results are diagnostic only. The only route kill is the healed-trunk rule.
  - P1f gets a 6 h cap within an 11 h P1 cap.
  - P1a now runs in float64 with a relative tolerance.
  - Probe CIs were added, plus an "uninformative" fallback.
  - P1e uses cached taps.
- **Mac memory.** Checkpointing and one teacher at a time in P1f and P4, with an early peak abort.
- **Data.** A Taskonomy dry-run sizing step was added, along with the > 3 GB building bias note. GPU data caps and prepare-then-delete-raw were added.
- **GPU budget.** The token schedule is limited to G2 (132.4 h). Planning throughput is 3 img/s (≈ 690 A100-h; 355 optimistic). The cap is in device-hours of the named GPU, with the iLab anchor. Lambda is excluded unless named. X6 priority is made operational.
- **Gates.**
  - Added O-0 (X6 registration or waiver; D83(5) reconciled).
  - Nothing runs before O-0 and O-1.
  - The Mac scope extension and the RULES.md prompt record were added.
  - D83(5) items were added to the plan, along with one owner question sheet.
- **Records.** One active ledger (v5_macos) with the min-budget rule; one STATE.md; VOD-E### IDs. PLAN_1PAGE, PASS_MARKS and the memo are extracts of this section. Commits use pathspecs only.
- **Pre-registration fixes.**
  - Fixed the S0 cosine bar.
  - The primary comparison is at T_off.
  - Defined e and the frozen-candidate rule; removed the "size-only option".
  - Added a P4 failure rule, a P0.2 test-baseline rule and an amendment-timing rule.
  - One bootstrap unit (group ID); a P0.5 cap.
  - The previously evaluated list now includes research_autonomy use; a V6 key fallback was added.
  - The existing MoGe-2 weights are checked for before download; one DINOv2 source.
- **New gates.** Weight-bytes gate; pre-registered peak-memory (≤ 0.85× MPS) and latency marks.
- **G2** starts from scratch.

## Round 16 (2026-12-24): beating the size-scaling line with input information and retrieval

*Context: the owner asked two things. Is there a mathematical limit to how much a smaller model can hold? And could other layer types, other inputs or combinations help VO-Depth (190,983,055 parameters, about 191M) match the larger model? This round looks at two routes: (1) more information in the input, meaning camera metadata that comes with a single photo; and (2) retrieval and external memory. Each route got a literature digest, a maths pass, a design pass, one adversarial review and a final integrity check. Nothing was run or downloaded, and no file other than this section was changed. Numbers are tagged MEASURED (repo path, or paper and table), DERIVED (arithmetic shown) or SPEC. Probabilities are subjective SPEC. Protocol unless stated: raw AbsRel or per-image log-scale error, common protocol. U = unknown camera. K = dataset-calibrated true intrinsics, which is not the same as deployment EXIF. Multi-frame, SLAM, pose, flow and video are out of scope and appear only as excluded.*

**Terms used below.**
- *Floor (Bayes floor):* the lowest scale error any model can reach from a given input. No architecture can beat it on that input.
- *DPI (data-processing inequality):* anything computed from the image cannot carry more information about the true scale than the image itself.
- *Scale part / shape part:* the shape part is the oracle-scalar error; the scale part is raw error minus oracle-scalar error. This is a bookkeeping split. AbsRel combines the two sub-additively.
- *e_f, e_s:* log-focal error and log-scale error, each defined as predicted minus true.
- *g:* the "focal term", U error minus K error, per image.
- *Bank:* a stored table of keys and values used for lookup at test time. It is not weights, but it is deployment memory.

### 16.1 Bottom line

- **In plain words: storage capacity is not what limits a smaller model. The size-scaling trend is.**
  - A 191M model can store far more than the scale prior needs. Using the language-model figure of about 2 bits per parameter (Allen-Zhu & Li, arXiv 2404.05405, abstract; measured on language models and not verified for vision), 191M parameters give about 47.8 MB of knowledge (DERIVED: 191M × 2 / 8).
  - A scale prior to 0.03 log precision needs about 6.6 bits per entry. That is about 83 KB for 1e5 entries (DERIVED).
  - What limits a small model is how well it *computes* scene size from pixels. The measured trend is error ∝ N^−0.125 (DERIVED from E001; low confidence, two points). That gives +7.1% at 191M under U, with a band of +5.6% to +8.6%.
- **There is a hard limit, but it is about information, not parameters.**
  - No model can beat E[Var(log scale | image)] from the image alone.
  - Anything computed from the image cannot lower that floor: a focal head, a caption, a retrieval key or a second network. They can only bring a weaker model closer to it.
  - **Only metadata that is not a function of the pixels lowers the floor.** Examples: EXIF focal, focus distance, IMU gravity, rig height.
- **Even a perfect focal leaves most of the scale error.**
  - About 71% of ViT-L's U scale part survives true K (DERIVED, E001 with a transferred oracle-K).
  - About 58.5% of the log MSE survives (DERIVED, V5: 0.1344²/0.1757² = 0.585).
  - What remains is scene-size ambiguity, and most of the B→L gap sits there: about 70% of it under U and about 76% under K (DERIVED).
- **Supplying the true focal can hurt, and we know a mechanism that explains it.**
  - If a model's scale guess was quietly cancelling its own focal error, removing the focal error exposes the scale error.
  - RELLIS-3D is the example: the frozen-four ensemble got 152% worse with true K (MEASURED, post hoc, research_autonomy/experiments/R2/GATE1_RESULT.md).
  - This is not a reason to drop K. Across ten exposed sets, true K changes mean |e| by −2.6% [−14.5, 7.3] versus no camera, i.e. it is 2.6% worse on average with an interval that includes zero. The loss comes only from RELLIS-3D (−166%) and HAMMER (−31%); in the other eight sets the point value favours K (MEASURED, research_autonomy/experiments/X10/K53/RESULT.md).
- **No design here closes the +7% U deficit on unlabelled web photos.** Metadata designs help only under a labelled metadata protocol, and only in proportion to how often photos carry usable metadata. That availability has not been measured (E01).
- **Route 1 survivors, all tiny in parameters:**
  - C1-lite: tell the scale module whether the focal is measured or guessed. 2,560 parameters. P(held-out K not worse AND U within 0.5%) ≈ 0.5. P(removes ≥ 50% of a RELLIS-type loss) ≈ 0.15.
  - C2: robust EXIF focal fusion. 164 parameters. Conditional on P(K) ≥ 0.5, P(≥ 3% raw better than a learned τ_K on real EXIF photos) ≈ 0.25.
  - C5: EXIF focus distance. Parked, ≈ 0.15. It is the only cue whose error does not depend on focal error under U.
  - C3: rig height plane anchor. An existing KEEP; the handheld branch is parked.
- **Route 2 survivors cannot beat the teacher.**
  - D1, a teacher-residual kNN bank: about 10% odds of closing half the deficit, about 1% of full parity.
  - D2 and D3 are conditional or parked. Retrieving metric depth itself remains killed.
- **Overall (SPEC):** about 5% that these routes alone bring VO-Depth to U parity. The likely value is protection against K harm and a clear measured answer on whether a bank can transfer teacher scale.
- **Route 3, layer types (added from a parallel workflow, see 16.R3):** no layer swap alone meets the owner's ≤0.75× peak target. Leaner or strip-tiled full-resolution decoder stages (R3-6, KEEP) plus low-rank shared MLPs in the tied pairs (R3-2, about 146M params) reach ≈0.73× of the teacher's peak on paper (SPEC, needs the P2a profile). Mixture-of-experts, linear attention, SSM trunks, hypernetworks and memory layers are killed.

### 16.2 The mathematics (corrected)

**16.2.1 Why scale is ambiguous, and what the floor is.**
- Write log D(u) = z + r(u), where z = log s is the per-image scale and r is the mean-removed shape.
- Under an ideal pinhole, multiplying the scene by λ leaves the image unchanged. So the geometric Fisher information about z is 0 (DERIVED; agrees with §4.1).
- The image therefore informs z mostly through a learned prior: "how big are scenes that look like this". Weak physical cues also exist (defocus with aperture metadata, haze, noise, flash falloff). They are not measured here and are probably small (SPEC).
- Floor: min over estimators of E[(ẑ − z)²] = E_I[Var(z | I)].
- DPI: I(z; φ(I)) ≤ I(z; I). Metadata M that is not a function of I gives I(z; I, M) = I(z; I) + I(z; M | I) ≥ I(z; I).
- Measured upper bounds on the floor (V5, 200 images, ViT-L; MEASURED, DepthModelMax_Research/campaigns/v5_macos_20261216/report_tables/focal_partition.md, ALL row):
  - image only: log RMS 0.1757;
  - image + true K: 0.1344.
  - Lower bounds: not measured.
- Bits view (exact only for Gaussian posteriors): K is worth log2(0.1757/0.1344) = 0.39 bits about z (DERIVED). Reaching 0.03 from 0.1344 would need log2(4.48) = 2.16 more bits (DERIVED).
- Caveat: DIODE K is 1321.38 in cohort_v1.json but 886.81 in depthModelMax/v2/camera.py, ln ratio 0.399 (MEASURED, §4.0 l.1391; l.1232 notes 886.81 is a devkit design value, 512/tan 30°). Part of the DIODE "floor" may be a label error.

**16.2.2 What a perfect focal removes (E001, 191 images; MEASURED research_reset/FOUNDATION_MODEL_COMPARISON.md §2).**

| | ViT-B 105M | ViT-L 331M |
|---|---|---|
| Raw, U | 0.1403 | 0.1216 |
| Raw, K | 0.1264 | 0.1012 |
| Oracle-scalar, U | 0.0474 | 0.0418 |
| Oracle-scalar, K (transferred from geo5 ratios ×1.067 / ×1.070; SPEC) | ≈ 0.0507 | ≈ 0.0446 |

- Shape gets mildly worse under K. On geo5, oracle-scalar goes ViT-L 0.0417 → 0.0445 and ViT-B 0.0471 → 0.0504 (MEASURED, report_tables/composite.md).
- ViT-L scale part: U 0.1216 − 0.0418 = 0.0798. Left under K: 0.1012 − 0.0446 = 0.0566, so K removes 0.0232 of it (29%) and **71% survives** (DERIVED). The raw drop is smaller, 0.0204 (16.8%), because shape worsens by about 0.0028.
- ViT-B scale part: U 0.1403 − 0.0474 = 0.0929. Left under K: 0.1264 − 0.0507 = 0.0757, so K removes 0.0172 (18.5%) (DERIVED). The raw drop is 0.0139.
- B→L gap:
  - U: 0.0187 = 0.0131 scale (70%) + 0.0056 shape.
  - K: 0.0252 = 0.0191 scale (76%) + 0.0061 shape (DERIVED).
  - geo5 cross-check: 74% (U), 78% (K) (DERIVED from composite.md: U 0.0205 − 0.0054 = 0.0151; K 0.0269 − 0.0059 = 0.0210).
- **K widens the B→L scale gap** (0.0131 → 0.0191). This suggests the capacity lost by shrinking sits in the scene-size prior, which no focal can fix. It is supported for two models of one family only.
- Bridge from log RMS to AbsRel (empirical, not structural): within one cohort (V5 ALL row), (raw − aligned AbsRel)/log RMS = (0.1265 − 0.0471)/0.1757 = 0.452 (U) and (0.1054 − 0.0502)/0.1344 = 0.411 (K) (DERIVED). This section uses 0.44 ± 0.02.

**16.2.3 The scaling line and its uncertainty (all DERIVED; ln(331/105) = 1.1482, ln(331/191) = 0.5498).**

| Exponent | Value |
|---|---|
| α_U = ln(0.1403/0.1216)/1.1482 | 0.125 |
| α_K = ln(0.1264/0.1012)/1.1482 | 0.194 |
| α_shape = ln(0.0474/0.0418)/1.1482 | 0.110 |
| α_scale,U = ln(0.0929/0.0798)/1.1482 | 0.132 |
| α_scale,K = ln(0.0757/0.0566)/1.1482 (transferred oracle-K, SPEC) | 0.253 |

- Predictions at 191M:
  - U: 0.1216·e^{0.0685} = 0.1302, +7.1%.
  - K: 0.1012·e^{0.1065} = 0.1126, +11.2%.
  - At 248M: +3.7% (DERIVED: 0.125 × ln(331/248) = 0.0361).
- Uncertainty:
  - Two points leave no internal error estimate, and the paired bootstrap has not been measured.
  - A ±3% uncertainty on the B/L ratio (SPEC) gives α 0.099–0.150, i.e. **+5.6% to +8.6%** at 191M (DERIVED).
  - B and L may differ in more than size (whether B was distilled: not verified).
  - VO-Depth is a tied-pair DINOv2-L with LoRA, so unique parameter count may be the wrong x-axis.
  - Treat +7% as a planning figure only.
- Gap to close at 191M under U: 0.1302 − 0.1216 = 0.0086 AbsRel. As pure scale, that is ΔRMS_log = 0.0086/0.44 = 0.0195, about a 10% cut in log RMS (DERIVED: 0.0195/0.188).

**16.2.4 Why supplying the true focal can hurt.**
- Per image, U error = e_s + g and K error = e_s.
- E[U²] − E[K²] = E[g²] + 2E[e_s·g]. **K hurts if and only if E[e_s·g] < −½E[g²]** (DERIVED). For our teacher-type (MoGe-2) solvers g ≈ c·e_f with c ≈ 0.8; the range 0.742–0.873 is MEASURED in report_tables/elasticity.md.
- No noisy K is needed for this. A correct K removes one of two errors that were cancelling.
- RELLIS-3D (MEASURED, research_autonomy/experiments/R2/gate1.json and gate1_post.json; ensemble family means; GATE1_RESULT.md shows +.13 / +.34 rounded):
  - e_K = +0.341, U = +0.125, so g = −0.216.
  - e_K·g = −0.0737, which is below −½(0.0467) = −0.023, so K hurts.
  - |e| is 152% worse [130, 181]. Pooled over three families it is 28.1% worse [11.4, 49.3], all of it from RELLIS-3D. ZEDD improves 18.1% [−14.3, 41.8] and FIORD 22.5% [8.1, 27.3].
  - This was a post hoc side analysis, scored once, not registered, on external models, not on VO-Depth.
  - The identity (0.341 − 0.216 = 0.125) holds by construction and verifies nothing.
- V5 pooled (DERIVED from focal_partition.md): 0.1757² − 0.1344² − 0.1191² = −0.00138 = 2E[e_s·g].
  - Non-centred E[e_s·g] = −0.00069, i.e. ρ ≈ −0.043. Centred cov = −0.0021, ρ ≈ −0.16 (MEASURED via §4.1).
  - The cross term is small next to E[g²] = 0.0142, which is why K helps on average there.
- The cause of the RELLIS result is still open:
  - The narrow-lens explanation is rejected: crops to half the view angle move depth by only +.019 to +.075, and 0 of 5 models pass (MEASURED, research_autonomy/experiments/R4_final/A_lens/RESULT.md).
  - The calibration is only partly checked. GATE1_RESULT.md reports lidar points landing on trees at both image edges, so it is "not a calibration slip as far as we can tell". Full rectification and resize history has not been independently verified (the K-validity audit, l.2934).
  - A second explanation is a HYPOTHESIS, not tested: the scene-size prior is too large on off-road vegetation, and under U a too-short focal guess masks it.
- A joint (focal, scale) correction cannot rescue this out of distribution.
  - The best β is E[e_s·g]/E[g²]. On V5 it is −0.00069/0.0142 ≈ −0.05 in focal-term units, worth about 0.1–1.3% (DERIVED).
  - RELLIS would need β ≈ −1.58 (DERIVED: −0.0737/0.0467).
  - Even a γ fitted with hindsight on ZEDD + RELLIS only reaches mean |signed e| 0.138, vs U 0.1425 (−3%) (DERIVED). ZEDD wants γ = 0.43 and RELLIS wants γ = 1.58; no single value fits both.

**16.2.5 Fusing predicted focal with a metadata focal.**
- Noise model (all SPEC):
  - network log f error σ_f = 0.12;
  - metadata (1 − p)·N(0, 0.02²) + p·N(0, 0.5²) with p = 0.10.
  - Measured pooled focal error including bias is 0.133 (DERIVED from focal_est.md), so σ_f = 0.12 is slightly optimistic.
- Mixture weight on the good branch (DERIVED):

| r | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 |
|---|---|---|---|---|---|---|
| w(r) | 0.974 | 0.965 | 0.914 | 0.683 | 0.188 | 0.0004 |

- Gaussian Monte-Carlo, 4e5 samples, seed 0 (DERIVED/simulated, not an experiment). Depth log RMS = √(0.1344² + (0.8x)²), assuming independence:

| Strategy | log f RMS | Depth log RMS |
|---|---|---|
| Ignore K | 0.120 | 0.165 (the measured U value is 0.1757; the model omits bias and the cross term) |
| Trust K blindly | 0.159 | 0.185 |
| Single τ_K as trained in Round 15 (30% at N(0, 0.15²), effective σ_K ≈ 0.082) | 0.115 | 0.163 |
| Single τ_K ideally calibrated (σ_K,eff = 0.159) | 0.096 | 0.155 |
| Hard gate \|r\| < 0.3 | 0.065 | 0.144 |
| Two-branch mixture | 0.057 | 0.142 |

- Blind trust beats ignoring K only if p < 0.0140/0.2496 = 5.6% (DERIVED). This cliff applies only when τ_K is pinned to the clean σ_K. A learned τ_K has no cliff.
- **Caveat that changes the design:** a gate that only looks at the residual r cannot separate "K helps" from "K hurts".
  - ZEDD's true view is 38° and the models predict 52–61°, so |r| = 0.35–0.54 (DERIVED from MEASURED angles, GATE1_RESULT.md).
  - At σ_f = 0.12 the mixture would discard the true K that improved ZEDD by 18%.
  - The outlier probability must therefore come mainly from EXIF provenance, together with a per-image σ_f calibrated on fresh groups.
  - With a realistic fresh-data σ_f = 0.3, blind trust breaks even up to p < 35.9% (DERIVED: (0.09 − 0.0004)/0.2496).

**16.2.6 EXIF focus distance as a direct scale observation.**
- Thin lens: σ_log u ≈ u/(√3·H), with H = f²/(N·c). Valid for u ≪ H (DERIVED).
- Phone (SPEC: 4.3 mm, f/1.8, c = 2 µm): H = 5.14 m. σ = 0.112 at 1 m and 0.169 at 1.5 m.
  - At 3 m the interval is [1.89, 7.21] m, i.e. −0.46/+0.88 log, and the linear form no longer holds (DERIVED).
- DSLR (SPEC: 50 mm, f/2.8, c = 30 µm): H = 29.8 m. σ = 0.058 at 3 m and 0.194 at 10 m (DERIVED).
- This conflicts with §4.5's σ = 0.044·g (l.1217), which gives 0.066 at 1.5 m. Both are SPEC, and the difference is unresolved.
- The focus-distance error does not depend on focal error. Fused with the U network (σ_n = 0.1757) at 1.5 m: σ = 0.122, **−30%**. Under K (σ_n = 0.134): −22% (DERIVED, independence assumed, SPEC).
- Indoor K range: NYU −3%, DIODE-in −37% (DERIVED; DIODE-in is heavy-tailed, ±50%).

**16.2.7 Retrieval: what a bank can and cannot do.**
- Memory is cheap. Keys at K·d·2 bytes: 1e5 × 256 = 51.2 MB; 1e6 × 256 = 512 MB (DERIVED).
- By the DPI, a bank keyed on the image adds stored capacity, not test-time information. Its ceiling is set by whatever produced its values, e.g. the teacher. It never reaches below the floor.
- **Corrected threshold.** Let the student's scale be corrected by a predicted teacher-minus-student residual δ̂ that explains a fraction R² of δ (SPEC: uniform).
  - Then Var(e_S + δ̂) = σ_S² − R²(σ_S² − σ_T²) (DERIVED).
  - So R² is the fraction of the variance gap closed, and **parity needs R² → 1**.
  - With σ_S = 0.188 (SPEC: 0.1757 × 1.071) and σ_T = 0.1757: R² = 0.44 gives 0.1827, closing 43% of the RMS gap; R² = 0.25 closes 24% (DERIVED).
- Used instead as an independent second estimator (two-estimator fusion law, Var = σ₁²σ₂²(1 − ρ²)/(σ₁² + σ₂² − 2ρσ₁σ₂)):
  - Reaching σ_T from σ_S needs a variance ratio ≤ (0.1757/0.188)² = 0.872.
  - With σ_r = σ_n this needs (1 + ρ)/2 ≤ 0.872, i.e. ρ ≤ 0.74. With σ_r = 1.2σ_n it needs ρ ≤ 0.50 (DERIVED; corrected in the final check from 0.62 / 0.39).
  - Measured model-to-model log-scale correlations are 0.68–0.85, and 0.72 for ViT-B/ViT-L (MEASURED, research_reset/FAILURE_MODE_ANALYSIS.md:18). So it is marginal at best for an equally precise retriever and unlikely for a weaker one. A retriever's own error correlation has not been measured.
- kNN variance is cheap: k = 16 adds 3% (DERIVED: √(1 + 1/16)). On fresh scenes the quality of the keys matters most.
  - 62–80% of the target variance lies between views of the same scene (MEASURED, FAILURE_MODE_ANALYSIS.md:18). That is where the risk of memorising places comes from.
  - Measured examples of that risk: K23 R = .405 [.363, .458] (MEASURED, research_autonomy/experiments/X3/K23/RESULT.md); Depth Transfer (Karsch et al., arXiv 2001.00987; paper existence verified) on NYU 0.350 → 0.806 with an off-domain bank (Table 2 values not re-verified this round).

### 16.3 Route 1 designs: more information in the input (KEEP/WEAKEN only)

| Rank | ID | Idea in plain words | Verdict | Added params (DERIVED) | U-mode gain | Metadata-mode gain (SPEC) | Odds (SPEC) |
|---|---|---|---|---|---|---|---|
| 1 | C1-lite | Tell the scale module whether the focal is measured or guessed, and by how much they disagree | WEAKEN (keep conditioning; Σ head diagnostic only) | 2,560 (8,706 with all optional parts) | ≈ 0 | Removes the s* compromise; size unknown | 0.5 not-worse; 0.15 halves RELLIS-type loss |
| 2 | C2 | Robust EXIF focal: trust it when provenance is clean, fade it when crop/zoom/edit flags suggest otherwise | WEAKEN (keep, re-sized) | 164 + external sensor table | 0 | ≈ −0.006 to −0.009 AbsRel × P(K) | 0.25 for ≥ 3% vs learned τ_K, given P(K) ≥ 0.5 |
| 3 | C5 | EXIF focus distance as a near-field scale anchor | KEEP, parked | 1–2 | −30% log RMS near-field × availability (the only U-mode route) | −22% (K) | ≈ 0.15 |
| 4 | C3 | Gravity + camera height ground-plane anchor in the closed-form solve | WEAKEN: rig branch only; handheld PARK | 163 | Small; shares ε_f | Rig −5 to −12% raw (Round 2 #5, l.489, ≈ 60%) | Handheld ≈ 0.1 |

**C1-lite. Mode-aware scale module.**
- *Why it is needed.* In Round 15, log D = ℓ + s* + α(σ*)·log(sg(f*)/f_c). s* comes from the taps only, and K mode reuses the cached anchors and prior (l.4003). Training runs K mode on p = 0.5 of samples (l.4432). One s* must therefore serve two modes:
  - in U samples it learns to cancel focal-head error;
  - in K samples that cancellation is harmful.
  This diagnosis comes from the formula (DERIVED). It has not been measured.
- *Mechanism.*
  - q = [log f* − log f_c, log σ*, 1{K}, r], with r = log f_K − μ_f (r = 0 if there is no K).
  - q enters the SCALE token through a zero-initialised linear layer: 4·512 + 512 = 2,560 parameters. With no K, the output equals the U model exactly at initialisation.
- *Optional arm.* FiLM on the 64 anchor queries, 5,120 parameters (DERIVED: 4·1,024 + 1,024). This changes the queries, so in K mode only the tap K/V stay cached and the query-side cross-attention is recomputed: < 2 GFLOP extra (SPEC).
- *Optional Σ head* (2 outputs, 512·2 + 2 = 1,026 parameters): **diagnostic only.**
  - Train it with a Gaussian NLL on (e_f, e_s), with e_x = predicted − true.
  - Log ρ̂_sf per family.
  - Apply the correction s*_K = s*_U − β̂·e_f, with e_f := μ_f − log f*, only if a held-out fresh family shows |β̂| > 0.2 with a stable sign. By §16.2.4 this is not expected.
- *Overlap.* §2.8 C (l.518, full-covariance fusion), the killed R6-1 partial-K blending (l.2190; centred gain 0.00035) and the killed K-reliability detector (l.2193; AUROC ≈ 0.54). C1-lite does not claim to detect bad K. It only stops one s* serving two modes.

**C2. Robust EXIF focal (merged with D4 parts a and b).**
- *Mechanism.* Parse EXIF to get log f_K. Prefer FocalLengthIn35mmFilm, giving f_n = f35/21.63 mm with no sensor table needed (DERIVED: half of the 43.27 mm diagonal). Fall back to FocalLength plus a make/model sensor row.
- *Eight provenance features:* focal present, 35 mm present, consistency between the two, EXIF PixelX/Y vs delivered pixels vs sensor aspect, DigitalZoomRatio, software/edited tag, orientation mismatch, and camera found in the table.
- A quality MLP (8→16→1, 161 parameters) gives p_bad, plus 3 scalars (σ_K, σ_bad, prior bias).
- The two-branch posterior replaces the single τ_K. It uses VO-Depth's per-image σ_f calibrated on fresh groups, and p_bad comes mainly from provenance, not from r alone (§16.2.5 ZEDD caveat).
- *Training.* Replace the Round 15 perturbation, N(0, 0.15²) on 30% of K samples (l.4433), which never produces gross errors. Use gross corruptions instead: a crop factor ln U(1.2, 3), 35 mm-vs-real confusion, and dropped tags.
  - **Shortcut guard:** some corruptions come with clean flags, and some flags come with clean values, so the MLP cannot just learn the flag.
- *Resolution check.* A resolution ratio alone cannot tell a resize (view kept) from a crop (view changed). Use the aspect change and the EXIF-vs-actual dimensions.
- *External table:* about 640 KB (DERIVED: 1e4 rows × 64 B). Source and licence not verified.
- *Reporting.* Under U the gain is 0. Report it only as a labelled K-EXIF protocol.

**C5. EXIF focus distance (parked, unchanged status; gain re-sized).**
- Observation: log s_FD = log u − ℓ̄(AF region). It is added as one more precision-weighted term in the closed-form solve.
- Gates:
  - Android LENS_INFO_FOCUS_DISTANCE_CALIBRATION must be APPROXIMATE or CALIBRATED (developer.android.com CameraMetadata). On iOS: not verified.
  - The value is neither 0 nor infinity.
  - u < 2 m.
- If any gate fails, π_FD = 0, which is exactly the base model.
- No public depth training set is known to carry the tag (not verified), so this is a zero-shot analytic add-on.
- No published single-photo method was found (two searches, not exhaustive).

**C3. Gravity + height plane anchor (rig branch).**
- Gravity in the camera frame adds 2 extra ray-code channels (36→38; 128 parameters). The shape head gets a ground logit (33 parameters), and the height prior has 2 parameters.
- A gravity-constrained plane fit on the ground mask gives log s_h = log h_prior − log h_ℓ. It is added to the closed form with π_h = 1/(σ_h² + σ_fit²).
- Relative to Round 2 #5 and §4.5 (l.486–491, l.1209–1211), only the gravity channels and the plane term inside the Round 15 solve are new.
- Under U the anchor carries the focal error ("shares ε_f", l.1211). The fusion gains below apply in K mode only.
- Handheld height is optimistic at σ_h = 0.10. A uniform 1.0–1.6 m range gives σ = 0.136 (DERIVED: ln 1.6/√12). At σ_c = 0.15 and ρ = 0.3 the gain is only −15% (DERIVED). Gravity is not in standard EXIF, so the handheld branch is parked until a capture app saves it.
- Rig height is a per-deployment constant, so it needs a separate K+H protocol label. It comes from independent rig calibration or from the dev-split median of GT plane fits (l.488), recorded as rig metadata before testing. It is **never taken from a GT plane fit on the test sequence**, and the dev and test groups must not overlap.
- Prior-work correction: arXiv 1807.11130 (Fei, Wong, Soatto, "Geo-Supervised Visual Depth Prediction"; verified) uses gravity as a *training supervisory signal* (abstract), not as an inference input.

### 16.4 Route 2 designs: retrieval and external memory (KEEP/WEAKEN only)

| Rank | ID | Idea in plain words | Verdict | In weights | Outside weights | Odds (SPEC) |
|---|---|---|---|---|---|---|
| 1 | D1 | After training, store "how far VO-Depth's scale was from the teacher's" for many unlabelled images; at test time nudge the scale by the nearest neighbours' average | WEAKEN; reopens C7.5 under a new hypothesis | 65,745 | 65.0 MB bank (≈ 23% of the 279.8 MB fp16 weight saving) | ≈ 0.10 to close half the deficit; ≈ 0.01 parity |
| 2 | D2 | Let the scale module read the retrieved neighbours as extra tokens through a gated side branch | WEAKEN, conditional on D1 | ≈ 1,118,721 | as D1 + 1.5 MB | Only if D1 passes; must beat D1 by ≥ 2% |
| 3 | D3 | Product-key sparse memory in place of the FFNs of scale blocks 3–4 | WEAKEN, parked | +4.5M to +6.8M net | none | 0.05–0.08 |
| — | D4(c) | Per-family monitor of the focal–scale cross moment | Monitor only (killed as a fix; see 16.7) | 0 | none | n/a |

**D1. Teacher-residual kNN scale correction.** This reopens C7.5 (l.3330) and N7.4 Hopfield (l.3547). The new hypothesis is that values stored as teacher residuals, unlike values labelled with GT, do not memorise places.
- *Bank source.* Unlabelled images that are in neither the teacher's training data nor any evaluation or exposed scene group (AGENTS §10). If the teacher's own training pool were used, the bank residuals would not look like fresh-image residuals, because the teacher is over-fitted there (the K23 pattern).
- *Key:* PCA₁₂₈ of the 512-d SCALE-token output. W_k has 512·128 + 128 = 65,664 parameters.
- *Values* are stored at the final-depth level, so focal and scale errors are not mixed: δ_U, δ_K = log median(D_T) − log median(D_S) on shared predicted-valid pixels, one column per camera mode.
- *Test time:*
  - take the top-16 cosine neighbours; μ_R = softmax-weighted mean of δ;
  - s* = s*_base + λ·μ_R, with λ = σ(g(mean cosine, spread, log Σπ)); g is 3→16→1 (81 parameters, DERIVED: 3·16 + 16 + 16 + 1; corrected from 2→16→1 / 65, since it takes three inputs including the base precision);
  - λ = 0 when the mean cosine is below the 5th percentile of the bank's leave-one-out nearest-neighbour similarity, or when there is no bank. λ = 0 gives the exact base model.
- *Size:* 250k × 128 × 2 B = 64.0 MB keys + 250k × 2 columns × 2 B = 1.0 MB values, total 65.0 MB (DERIVED). Report it separately from the weights.
- *Lookup cost:* 32M multiply-adds, negligible next to 913 GF (DERIVED; 913 GF is the Round 15 estimate, l.4001).
- *Expected effect:* it closes about R²(δ | key, fresh groups) of the variance gap to the teacher (§16.2.7). It cannot do better than the teacher.

**D2. Retrieved teacher tokens (only if D1 stage 2 passes).**
- Each entry holds (key, s_T, δ, log f_T). M = 8 tokens, each projected 132 → 512 (68,096 parameters).
- They feed a **separate gated cross-attention** with the SCALE token as the query (4·512² + 4·512 = 1,050,624 parameters, DERIVED). The gate is zero-initialised, so the model equals the base exactly at initialisation. Appending the tokens to self-attention instead would change every softmax.
- Train only the projector, cross-attention and gate, with retrieval dropout 0.5. Freeze the scale blocks so the no-bank path stays the base model.

**D3. Product-key memory in the scale module (parked).**
- Shape: 16,384 × 512 values, 4 heads, top-32, SiLU gate.
- Count (DERIVED):
  - values 8,388,608;
  - per-head sub-keys 262,144;
  - query net 1,050,624;
  - minus 2 FFNs (2 × 2,099,712, 4× width; consistent with the Round 15 count of 12,613,632 for 4 blocks @512, l.3967);
  - net **+5,501,952**, or +6.81M if each block has its own query and keys.
- Model 196.5–197.8M, i.e. −40.6% to −40.2% vs 330.9M (DERIVED). Still under the size cap of 248,176,158.
- No vision or dense-prediction product-key result was found (search not exhaustive). In language models the gains are concentrated in factual recall (Berges et al., "Memory Layers at Scale", arXiv 2412.09764, existence verified; Table 1 NQ 7.76 → 13.68 at 1.3B → 3.38B not re-verified). Factual recall uses the same mechanism as place memorisation.
- There is no off switch at deployment.

### 16.R3 Route 3: layer types and combinations that pack more per parameter

*Context: the owner asked whether a different kind of layer, or a combination of layers, could help VO-Depth match the big models while being smaller. Four literature and file sweeps covered structured weights, conditional computation, token mixers and generated or shared weights. A design panel proposed six options and an adversarial review corrected them. Nothing was run. Every number is tagged MEASURED (with its source), DERIVED (arithmetic shown) or SPEC.*

**Plain-language bottom line**
- **No single layer swap gets VO-Depth to the owner's target of a 25% smaller peak.** The target is ≤ 0.75 × 3.8 = 2.85 GB (DERIVED). VO-Depth's estimated peak is 3.2–3.24 GB (SPEC; the second figure is 0.764 + 2.48, DERIVED), so about 0.35–0.39 GB is still missing. The file's own pass mark of 0.85× is looser than the owner's goal.
- **Most of the memory is not in the weights.** VO-Depth's weights are 190,983,055 × 4 B = 0.764 GB in fp32 (DERIVED), about 24% of the peak. The other ~2.48 GB of Mac peak is the same for ViT-B and ViT-L (MEASURED, E001, line 3398). Most of it is probably allocator or driver overhead rather than real tensors (SPEC; MoGe-2's own A100 total is 1.7 GB fp32, MEASURED, line 3413).
- **Changing how tokens talk to each other saves no weights.** Softmax, linear, windowed and SSM mixing all keep the same projection matrices. The mixing step itself has 0 params, and two-thirds of each block's params are in the MLP (DERIVED: 8d² of 12d²).
- **Skipping or merging tokens saves no weights either.** Mixture-of-depths, token merging, pruning and early exit cut compute only, and every dense-prediction result found lost a little accuracy.
- **Two levers could close the gap together, on paper.** One is a leaner full-resolution decoder stage, or the same stage run in strips. The other is low-rank shared MLPs inside the tied pairs. Together: 3.2 − 0.178 − 0.236 ≈ 2.79 GB = 0.73× (SPEC, DERIVED). Both need measurement, and the decoder saving only counts if the decoder phase is the one that sets the peak.
- **Every new layer has to beat the scaling line.** With error ∝ N^-0.12, 1% of error is worth about 16.5M params at N = 191M (DERIVED: 191M × (1.01^(1/0.12) − 1) = 191M × 0.0865). A change that removes params must lose less than the line predicts: +9.5% at 155.6M and +10.3% at 146.4M, against +6.8% today (DERIVED: exp(0.12 · ln(330.9/N))).
- **Odds are modest.** The best item, decoder tiling, is likely to save memory at no accuracy cost if the profile confirms where the peak is. The rest are 15–35% bets (SPEC).
- **The first step costs 10–15 minutes on the Mac and needs no download:** a per-module memory profile (P2a).

#### 16.R3.1 Ranked KEEP/WEAKEN designs

Reference values: VO-Depth default is 190,983,055 params, ~913 GF, Mac peak ~3.2 GB (SPEC), against the teacher at 330,901,544 params (MEASURED), 1,080 GF (MEASURED) and 3.8 GB (MEASURED, E001).

| Rank | ID | Verdict | What it is, in plain words | Params / memory vs VO-Depth default | Compute | Init path | Odds (SPEC) | Cheapest decisive test |
|---|---|---|---|---|---|---|---|---|
| 1 | R3-6 | KEEP | Run the two full-resolution decoder stages (64-ch and 32-ch) in horizontal strips, or narrow the 32-ch stage's hidden layer from 4× to 1× | (a) strips: 0 params. (b) expansion 1: −12,480 params (DERIVED). Transient −236 to −275 MB fp32 (DERIVED), if that phase sets the peak | (a) 0. (b) −7.5 GF (DERIVED) | Decoder is trained from scratch anyway (line 4035) | ~60% that the decoder holds ≥150 MB of peak; if so, ~90% that strips save it at 0 accuracy cost | P2a: full random-weight forward on MPS with per-module allocated and driver memory, dense vs 8 strips vs expansion 1; ~15 min |
| 2 | R3-2 | WEAKEN | Compress each tied pair's shared MLP into two thin matrices (rank 384, activation-aware), keeping the per-use LoRA on top | 2a: 146,418,575 params (−44.6M, DERIVED); weights −178 MB fp32; peak ~3.02–3.07 GB = 0.795–0.807× (SPEC). 2b: 155,624,335 if the saving is spent on keeping all 24 layers | 2a ≈ 699 GF (0.65×); 2b ≈ 752 GF (DERIVED) | Whitened SVD of W_s using both applications' inputs, then re-fit the LoRA against the factorised base | ~35% to beat equal-byte block dropping zero-shot; ~20% that 2b beats T22 after healing | P1c arm: r ∈ {256, 384, 512}, plain vs whitened, plus a Basis-Sharing column; ~30 min |
| 3 | R3-1 | WEAKEN | Replace each tied application's rank-32 LoRA with a Kronecker-sum or Monarch correction of the same size, which can be full rank | 0 params change (524,288 per application either way, DERIVED); +50.3 MB transient if merged (DERIVED) | +0.13 GF per application vs LoRA merged on the fly (DERIVED) | Van Loan–Pitsianis: SVD of the rearranged (W_u − W_s); Monarch has an analytic projection (2204.00595) | ~25% of a ≥1% healed gain at equal bytes | CPU, cached P1c activations: energy and whitened error of SVD-32 vs Kronecker vs Monarch per pair and matrix; ~15 min |
| 4 | R3-4 | WEAKEN | Start from the DINOv2-L release that has 4 "register" tokens, which soak up global bookkeeping that otherwise smears the dense features | +4,096 params (+16 KB, DERIVED); peak ~unchanged | +0.33% (DERIVED: 4/1200) | Same block shapes, so the §1.4 tie-and-SVD init applies unchanged | ~40% of a probe gain whose CI excludes 0; ~25% of ≥1% surviving full fine-tuning | P1c/P1d with both inits. **Blocked:** the ~1.2 GB download (DERIVED) does not fit the 0.71 GB headroom under the 5.4 GB cap (DERIVED, line 4251) |
| 5 | R3-5 | WEAKEN | Let 17 of the 22 trunk applications see only nearby ~100-token windows; B0 and the 4 tap applications keep full-image attention | 0 params. Up to −84 MB peak, but only if MPS materialises the attention map (not verified) and only if the trunk phase sets the peak | −92 GF → ~821 GF (0.76×, DERIVED) | Same weights; drop-in with a true window reshape | ~50% to pass the zero-shot gate; ~10% to improve accuracy | Only if P2a shows a trunk-phase peak: windows of {100, 300} tokens on untied L; ~30 min |
| — | R3-3 | PARK | Run 4 tied pairs a third time on the hardest half of the tokens (mixture-of-depths routing), adding depth without new block weights | +2,162,692 params → 193,145,747 (DERIVED); peak ~+0 | +74.7 GF → ~988 GF (0.915×, DERIVED) | Zero LayerScale, so the model starts exactly equal to T22 | ≤15% to beat the line | Mac can only check exactness. A decisive test needs two healed arms (~12 h) and GPU, which is not approved |

#### 16.R3.2 Details per design

**R3-6 Decoder strips or a narrower full-resolution stage (KEEP)**
- Shapes (DERIVED): 1200 tokens form a 40×30 grid. Decoder stages are 512@40×30, 256@80×60, 128@160×120, 64@320×240 and 32@640×480 (307,200 px).
- Hidden tensor at the 32-ch stage: 307,200 × 128 × 4 B = 157.3 MB (DERIVED). During pw1→GELU the live set is about 39.3 + 157.3 + 157.3 ≈ 354 MB (DERIVED). The 64-ch stage hidden tensor is 76,800 × 256 × 4 B = 78.6 MB (DERIVED).
- Expansion 1 cuts the 32-ch hidden tensor to 39.3 MB, saving up to ~236 MB (DERIVED). Eight-strip tiling saves a similar amount with no change to the layer.
- Compute for expansion 1 (DERIVED): the pointwise convs at the 32-ch stage cost 2 × 8C² × 307,200 = 5.03 GF per block, falling to 2 × 2C² × 307,200 = 1.26 GF. That is −3.77 GF per block, −7.5 GF for 2 blocks. Cross-check: 12 × 5.03 + 3.85 (depthwise) = 64.2 GF, which matches the file.
- Strip exactness: LayerNorm is per pixel and FiLM is driven by the per-pixel ray code. Each 7×7 depthwise conv needs a 3-px halo (×2 blocks), plus the upsampler kernel's radius. The final bilinear resize and the scale module's A_k upsampling must run after stitching. Expect exactness up to fp rounding (SPEC until the float64 test).
- Also profile the scale module: 64 A_k maps at 640×480 take 64 × 307,200 × 4 B = 78.6 MB (DERIVED), more if they are upsampled before averaging over heads.
- Kill: whole-model driver peak drops by <150 MB. Tiled vs dense must agree to ≤1e-6 × RMS in float64 on CPU, or it is a bug.
- Housekeeping: a standard ConvNeXt block (8C² + 58C) gives a decoder of 9,955,712 params (DERIVED), but the file says 10,500,704. The 544,992 difference must be reconciled in P2a.

**R3-2 Low-rank shared MLPs inside tied pairs (WEAKEN)**
- This is C3.1 AAFM (line 3301, KEEP, untested) applied to W_s. It is not a new idea. It stays mutually exclusive with Monarch and width pruning (line 3285).
- Per matrix (DERIVED): 4,194,304 → 1,966,080 params at r = 384, a saving of 2,228,224. That is 4,456,448 per shared block, × 10 = 44.6M.
- Compute (DERIVED): fc1 + fc2 at 1200 tokens goes from 20.13 to 9.44 GF per application.
- Peak 0.795–0.807× does **not** meet ≤0.75× alone. It needs R3-6 to stack (see bottom line).
- Evidence: PELA (2310.10700, Table 2) took DeiT-III-L on ADE20K from 428.4M to 277.2M params, and mIoU from 47.0 to 45.6 (MEASURED; −3.0% relative, DERIVED). That was with re-pretraining, and mIoU cannot be converted to AbsRel. Expect large zero-shot error at r = 384.
- Risks: the factorisation error hits both applications of a pair. The LoRA re-fit faces a full-rank residual (W_s − UV) that rank 32 cannot absorb, so healing has to do the work.
- Kill: tap-4 relative MSE is worse than the P1b greedy block-drop curve at equal parameter savings (44.6M ≈ 3.54 blocks, DERIVED). That would mean dropping layers is the better use of the bytes.

**R3-1 Kronecker or Monarch per-use corrections (WEAKEN; diagnostic only)**
- Equal-budget layout (DERIVED):
  - fc1 and fc2: A 64×32 ⊗ B 64×32, R = 40 terms → 163,840 each.
  - qkv: A 96×32 ⊗ B 32×32, R = 32 → 131,072.
  - proj: A 32×32 ⊗ B 32×32, R = 32 → 65,536.
  - Total 524,288, the same as LoRA r = 32. rank(A⊗B) ≤ 1024.
- "Can be full rank" is not the same as "fits better". The best R-term Kronecker fit is the rank-R SVD of the rearranged matrix, which for fc1 is 2048×2048. On a flat spectrum, R = 40 captures ~40/2048 ≈ 2.0% of the energy, while SVD-32 captures ~32/1024 ≈ 3.1% (DERIVED). Kronecker wins only if the rearranged spectrum decays faster, which is unknown for DINOv2 block differences.
- Compute: it must be merged on the fly (unmerged, fc1 alone is ~18.9 GF per application, DERIVED). Merging costs 0.94 GF per application, against 0.81 GF for LoRA merged the same way (DERIVED: 2 × 32 × 12,582,912). So it is +0.13 GF per application.
- Prior art: Kronecker adapters on ViTs already exist (KAdaptation 2203.16329, verified; KronA 2212.10650, language models). Only the use as a tying correction may be new (search not exhaustive).
- Kill: unless it has ≥10% lower whitened error than SVD-32 on ≥7 of 10 pairs and lower tap-4 relative MSE. Also kill if SVD-32 already captures ≥70% of the energy. Only a survivor may replace LoRA in P1f.

**R3-4 Register-token DINOv2-L init (WEAKEN)**
- Evidence: Darcet et al. 2309.16588, Table 2(a), frozen linear probe on DINOv2 ViT-L: NYUd RMSE 0.378 → 0.366 (MEASURED; −3.2%, DERIVED), ADE20k 46.6 → 47.9, ImageNet 84.3 → 84.8. The gain under full fine-tuning is not verified (the same point is made at line 3592).
- Vendored hub code (MEASURED, backbones.py:128-136): `dinov2_vitl14_reg` has 4 registers, antialias True and offset 0.0. The plain model uses antialias False and offset 0.1 (:27-28). The A/B must use each checkpoint's own settings, which confounds a pure "registers" effect. The weight file is inferred as `dinov2_vitl14_reg4_pretrain.pth` (not verified against the URL).
- The tap readout must slice off the 4 registers (vision_transformer.py:303).
- Blocked unless the owner amends the 5.4 GB cap or drops another planned download.
- Diagnostic only: it decides the arm's rank, never the route (rule 3, line ~4294). An unanswered question worth recording: do registers make adjacent blocks easier to tie (smaller W_a − W_b)?

**R3-5 Windowed attention in the non-tap tied applications (WEAKEN)**
- Score FLOPs per application go from 4N²d = 5.90 GF to 0.49 GF (DERIVED). A 100-token window tiles 40×30 exactly as 12 windows of 10×10. A 300-token window is 20×15 (4 windows).
- Must use a true reshape into (12, 100) batches. An attention mask on full SDPA saves nothing. CLS and register tokens need a global path.
- The vendored code uses `F.scaled_dot_product_attention` (attention.py:45, MEASURED). Whether MPS materialises the 16 × 1200² × 4 B = 92.2 MB map (DERIVED) is not verified.
- ViTDet (2203.16527) fine-tuned after windowing (tables not verified). Converting global-trained weights zero-shot is untested.
- Risk: global context drives scale.
- Kill: tap-4 damage exceeds the P1b median single-block skip (a dropped block saves 36 GF and 12.6M params), or the measured peak saving is under 30 MB.

**R3-3 Third tied use with token routing (PARK)**
- Each extra use has its own LoRA r = 32 (524,288), bias, norm and LayerScale (15,360), and a router (1,025). 4 × 540,673 = 2,162,692 params (DERIVED).
- The 0.14% error bar for +2.16M params looks tiny, but it ignores the +8% compute.
- Evidence against it:
  - MoR's tied 167M model reaches 2.8079 NLL against 2.7824 for vanilla 315M (MEASURED, line 3053).
  - Learned routers in this repo were 31.6–32.5% worse than labelled routing (MEASURED, line 2013).
- N5.2 was killed at line 3537. Tying is no longer "unproven", and the FLOP arithmetic is now done, but there is still no accuracy evidence.

#### 16.R3.3 Where each design plugs into the VO-Depth phases

| Design | Pre-registration | Code (P2a, CPU tiny-ViT tests) | Mac measurement | Healing | GPU |
|---|---|---|---|---|---|
| R3-6 | P0.1 amendment | Strip-tiled decoder + float64 exactness test; per-module memory logger | P2a profile; the same logger added to the approved P0.5 teacher run at matched precision | Expansion-1 variant only, if chosen | No |
| R3-2 | P0.1 amendment, before any data are seen | Factorised W_s path | P1c/P1d arm; also stands in for the M5 low-rank/Monarch cells | At most one survivor of R3-1/R3-2 enters the single P1f run | P5 only after O-1 |
| R3-1 | P0.1 amendment | Kronecker/Monarch delta module | CPU diagnostic on cached P1c activations | Survivor only, in P1f | — |
| R3-4 | P0.1 amendment + owner cap amendment | Register slicing at taps | P1c/P1d: untied L vs L_reg, T22 vs T22_reg | Not on its own | — |
| R3-5 | P0.1 amendment | Window reshape with a global CLS path | Only if P2a shows the trunk sets the peak | Not on its own | — |
| R3-3 | — | Float64 identity check only | — | — | Parked |

Measurement rules for every row:
- Report teacher and student at the same precision. An fp16 student against an fp32 teacher is unfair, and fp16 storage sits close to the owner's no-quantization line.
- A saving that lands in a phase that does not set the peak counts as 0.
- If decoder strips are used, also report the teacher with strip-tiled inference, since that would shrink the teacher's 3.8 GB too.

#### 16.R3.4 Killed ideas

- **Mixture-of-experts (upcycled MLP experts):** every expert must stay in memory, and at batch 1 tokens hit different experts, so offloading does not work. Upcycling each shared MLP (8,388,608 params) into E experts adds (E − 1) × 8.39M per shared block (DERIVED):
  - E = 2: +83.9M → ~274.9M, only −16.9% vs 330.9M.
  - E = 4: +251.7M → ~442.6M, bigger than the teacher.

  MoE buys quality per FLOP, not per stored byte. Learned routers failed here (31.6–32.5% worse, MEASURED, line 2013), and C7.5 is killed (line 3330).
- **Linear attention (ViT-AdaLA 2603.16063 on DINOv2-L):** saves 0 weight bytes. It cost 56.73 → 55.55 mIoU on ADE20K and 74.86 → 72.40 / 80.98 → 78.73 on Cityscapes (MEASURED; −1.18 / −2.46 / −2.25, DERIVED). Compute ceiling ≤14% (DERIVED: 22 × 5.90 GF / 913 GF).
- **Mamba/SSM trunk (Vim, VMamba, MambaDepth):** no DINOv2 init and no zero-shot metric-depth evidence. Vim's segmentation gains come at slightly *more* params (Vim-S 46M 44.9 vs DeiT-S 43M 44.0, MEASURED, 2401.09417 Table 2). The kills at lines 421, 563 and 3336 stand.
- **Conv or conv-attention trunk / hybrid early stages:** UniDepth with a ConvNeXt-L backbone vs ViT-L is +8.3% AbsRel on NYU and +11.4% on KITTI (DERIVED from MEASURED, 2403.18913 Tables 2–3). That does not beat the line. There is no DINOv2 init, and high-resolution conv maps raise the activation peak. Convolution already sits where it fits, in the decoder.
- **SwiGLU:** parameter-matched means h = 8d/3, so it saves 0 params by construction (DERIVED). The gate weights would start from scratch.
- **Basis Sharing across all blocks (C3.2):** already weakened (lines 3314, 3409): −10% fc1 / −25% QKV vs per-layer SVD. LLaMA-7B at 20% compression goes from 5.68 to 7.74 PPL before healing (MEASURED, 2410.03765 Table 1; +36%, DERIVED). W_O and W_down cannot be shared. It survives only as a column in R3-2.
- **Dynamic or mixture tied-LoRA (CondConv-style input-gated deltas):** this is N5.3, killed at line 3538. Prior art exists (2608.00415, AdaRoute), and learned routers failed in this repo.
- **Hypernetworks, implicit weights (NeRN), factorised embeddings:** C3.6 is killed (line 3328), with at most ~2.0M saved. Generated weights must be materialised anyway (~50 MB per ViT-L block in fp32, DERIVED).
- **SeedLM seed-based weights:** equivalent to 3–4-bit storage, which is quantization and banned by the owner.
- **Token merging, pruning, early exit and ACT:** 0 weight saving. C6.3 is killed (line 3329) and ACT is killed (lines 426, 565). Expedite on DPT: NYU AbsRel 0.110 → 0.113 (MEASURED, 2210.01035 Table 7; +2.7%, DERIVED). The geometry-aware token reduction lead (2612.09212, 1.19× compute on MoGe-2, abstract only) is compute-only and parked.
- **Product-key / memory layers (1907.05242, 2412.09764):** less capacity per stored byte than dense. Per the paper, a 1.3B model with 2.08B memory params matches about 2× dense params, i.e. ~1.3B extra dense-equivalent (DERIVED from MEASURED values). Retrieval also repeats the place-memorisation failures (line 3332).
- **Fully tying all 10 pairs into one block:** saves 453 MB (DERIVED: 9 × 12,582,912 × 4 B) but leaves ~78M stored params. The line predicts +19% error (DERIVED: (77.8/331)^-0.12 ≈ 1.19).
- **Register tokens, Perceiver latents:** not killed, listed for completeness. Registers are R3-4. A Perceiver bottleneck is already used where it fits, as the scale module's 64 queries (line 3927). As a trunk it would destroy dense shape detail.

#### 16.R3.5 Review corrections

- **R3-6 compute:** the design's "−1.5 GF" for expansion 1 was wrong. The correct figure is −7.5 GF for 2 blocks (DERIVED above).
- **R3-6 kill rule:** the rule must use the whole-model driver peak, not a decoder-only forward, because allocator overhead may hide tensor savings.
- **R3-1 claim:** the claim that full rank recovers more was withdrawn. On a flat spectrum Kronecker captures less energy (2.0% vs 3.1%, DERIVED).
- **R3-1 compute:** the "−6 GF" saving was wrong because it compared against unmerged LoRA. Against LoRA merged on the fly it costs +0.13 GF per application.
- **R3-1 novelty:** novelty was narrowed. Kronecker adapters on ViTs exist (KAdaptation 2203.16329).
- **R3-2 peak:** 0.795× does not meet the owner's ≤0.75×.
- **R3-2 novelty:** relabelled as C3.1 applied to W_s, not a new idea.
- **R3-4 download:** the ~1.2 GB download does not fit the 0.71 GB headroom under the 5.4 GB cap. Preprocessing differs between the two checkpoints (antialias and offset).
- **R3-5 memory:** the memory saving is unproven (SDPA materialisation not verified) and counts only in a peak-setting phase.
- **Routing digest arithmetic:** the digest's "decoder + heads = 913 − 794.2 = 118.8 GF" was wrong, because it ignored unmerged LoRA (20 × 1.26 = 25.2 GF). The file gives encoder 819.4 GF and decoder + heads ~93 GF (§1.3). Its 714 GF mixture-of-depths example inherits the error and is not used.
- **Memory premise:** VO-Depth's 3.2 GB peak is SPEC. Under the constant-overhead reading it is ~3.24 GB (DERIVED). Every peak claim needs the P2a per-module log of MPS current-allocated and driver-allocated memory, for both teacher and student at matched precision.
- **Verified citations:**
  - 2309.16588 Table 2(a)
  - 2612.09212 (Gregorek et al., 5 Dec 2026; abstract numbers)
  - KronA 2212.10650
  - KAdaptation 2203.16329
  - Vendored register-model settings (backbones.py:128-136)

  MoD 2404.02258, MoR 2507.10524, ViTDet 2203.16527 and Monarch 2204.00595 are real papers, but their table values were not re-verified in this pass. FLAR-SVD numbers come from search snippets only (not verified).

**Order:** (1) R3-6 profile and strips (P2a, ~15 min, no downloads). (2) R3-2 and R3-1 as zero-shot P1c/P1d arms after a P0.1 amendment; R3-4 only after a cap amendment; R3-5 only if the profile shows a trunk-phase peak. (3) At most one survivor of R3-1/R3-2 enters P1f healing. (4) R3-3 is parked for GPU. None of steps 1–3 needs GPU.

### 16.5 How they plug into VO-Depth

**Owner-gate status.**
- Mac phases P0, P1 (including P1e and P1f) and P4 were approved on 2026-12-24 ("Approve Mac phases"), with a **5.4 GB** download cap (l.4109). The X6 precondition was waived ("Waive it", l.4110).
- **GPU is not approved.**
- The P0 table already plans to use most of the 5.4 GB cap (≈ 4.69 GB, §3 P0.3, l.4251). Anything that needs new downloads beyond that table must be flagged as needing owner approval.

| Design | Phase | Params / memory impact (DERIVED) | Needs new data/downloads? | Owner-gate status |
|---|---|---|---|---|
| C1-lite | P2b code; P4 code coverage (zero-init identity test); decisive arm in P5 | +2,560 (optional +8,706 total) | No | Mac parts approved; P5 arm needs GPU approval |
| C2 robust EXIF | P2b code; training corruptions in P4/P5; evaluated as a separate K-EXIF protocol in P6 | +164; ≈ 640 KB external table | Camera table (source/licence not verified); owner EXIF census (E01) | Census is an owner action; table download needs approval if outside the P0 list |
| C5 focus distance | After E01; P6 add-on only | +1–2 | Owner photos with tags | Parked |
| C3 rig height | P6 labelled K+H protocol; code in P2b only if the stand-in test passes | +163 | Non-exposed rig data (AV2, DSEC, DrivingStereo, Boreas) beyond the P0 table | **Needs owner approval** |
| D1 bank | Post-training add-on after P5; stage 1 is read-only now | +65,745 weights; +65.0 MB bank | Stage 2: ≈ 5k unlabelled images + MoGe-2 ViT-B teacher run, about 1.9 h MPS (SPEC) | Stage 1 needs no gate; **stage 2 needs owner approval** (not in P0/P1/P4 scope) |
| D2 | After D1 stage 2 | +≈ 1.12M | As D1 | Conditional |
| D3 | Parked | +4.5M to +6.8M | Needs D1 stage-2 cached features | Parked |
| D4(c) monitor | P6 evaluation logging | 0 | No | Approved scope |

- Default in-weight additions (C1-lite + C2 + C3): 2,560 + 164 + 163 = 2,887 parameters. The total is 190,983,055 + 2,887 = 190,985,942, still −42.3% vs 330,901,544 (DERIVED). The size goal is unaffected.
- Every metadata gain must be reported under its own protocol label (U, K, K-EXIF, K+H). It must never be mixed into the U parity claim.
- No design uses GT depth at test time. GT appears only as a training label, an augmentation source, a pre-registered dev-split rig constant (C3, labelled K+H), or for scoring.

### 16.6 Cheapest decisive tests, in order, with kill rules

Tests 1–4 only read existing files, take minutes on the Mac and need no download. Every set involved is exposed (AGENTS §10), so **every result is a diagnostic, not a generalisation claim**.

1. **K-validity audit and DIODE fx (prerequisite).**
   - Run the registered K-validity audit (l.2934–2938): RELLIS rectification, resize/crop history, z vs range.
   - Resolve DIODE fx (1321.38 vs 886.81).
   - Until this is resolved, DIODE is excluded from every K test below.
2. **Robust-fusion replay (C2 / D4 a, b).**
   - Data: D001_main/per_image.csv (200 images × 5 models × {U, K}; A.vitl and A.vitb rows), plus research_autonomy/experiments/R2/gate1_records/*.jsonl.gz, with F = e_med,U − e_med,K (predicted focal is not stored there; MEASURED keys).
   - Compare the mixture, a learned linear τ_K, U and naive K, holding out one scene group at a time.
   - **Kill** if any of these hold:
     - the fused-K error is above min(U, naive K) on any of the 3 non-DIODE geo5 domains (ETH3D, KITTI, NYU) or on RELLIS-3D (corrected from "4 of 4": geo5 has only three non-DIODE domains);
     - it is worse than U on RELLIS-3D;
     - it loses more than half of ZEDD's K gain.
   - **Kill** the mixture (keep the 3-parameter Gaussian) if it is < 1% better than a learned τ_K in simulated depth log RMS at the measured p_bad.
3. **C1 β check.**
   - Data: research_reset/experiments/E020_camera_consistency/records_moge2_{vitl,vitb}.jsonl (191 images). Confirm the sign convention of log_scale first (not verified).
   - Fit β of s_K on d = log f_U,pred − log f_K, leaving one family out (LOFO).
   - Prediction: |β| ≈ 0.
   - **Kill the Σ correction** if LOFO |β| < 0.2, or if the pooled gain is < 2% over the better of U and K. The q-conditioning is decided only by the GPU arm.
4. **D1 stage 1, scalar keys.**
   - In per_image.csv, ViT-B is the "student" and ViT-L the "teacher". δ_i = log z_median(A.vitl) − log z_median(A.vitb), computed from predictions only, no GT.
   - Keys: B's own metric_scale, focal, shift, z_median. kNN with one scene group held out at a time (LOSO). GT is used only to score raw U AbsRel.
   - **Kill (scalar-key variant only)** if any of these hold:
     - LOSO R² < 0.15;
     - < 15% of the B→L geo5 gap is closed (.1391 → .1186, MEASURED report_tables/raw_unknown.md);
     - any domain worsens by > 5%.
   - Report that NYU "scene" ids look like index blocks (not verified as rooms) and that DIODE has only 3 groups each.
   - A fail here does not kill feature keys.
5. **E01 EXIF census (owner action, no compute).**
   - Count valid focal, 35 mm, crop/zoom/edit flags, and calibrated focus-distance tags on owner target photos.
   - **Kill C2** if P(K) < 0.5.
   - **Kill C5** if < 20% of photos have a CALIBRATED/APPROXIMATE (or verified iOS) tag with u < 2 m.
6. **P4 code coverage (approved).** C1-lite zero-init identity: with 1{K} = 0 the output matches the base to 1e-6. Correctness only; no kill on metrics.
7. **Needs owner approval:**
   - **D1 stage 2.** Bank from ≈ 5k unlabelled images outside the evaluation and exposed groups; score on the geo5 dev split, excluding dev groups.
     - **Kill** if fresh-group R² < 0.25 or B→L gap closure < 25%.
     - **Promote** only at ≥ 40% closure (≈ R² 0.4, DERIVED) with the scene-bootstrap interval above 0.
     - Then D2: **kill** unless it beats D1 by ≥ 2% relative raw U on fresh groups AND R(train/fresh) is no worse than D1's + 0.1.
     - Then D3: equal-parameter dense vs product-key head on a frozen ViT-B trunk. **Kill** if gain < 2% or R is worse than dense's by > 0.1.
   - **C3 stand-in.** Use the MoGe-2 ViT-B teacher's ℓ on non-exposed rigs.
     - **Kill** the branch if held-out w* < 0.1.
     - **Kill** the rig branch if σ_c > 0.06, and the handheld branch if σ_c > 0.15.
     - Also kill if RMS(residual) ≥ 0.6·RMS(log s), or if availability < 50% of driving frames.
8. **GPU (not approved).** Ablation "scale module sees q" vs default, with U and K reported separately on a held-out family. **Keep C1-lite** only if K mode on that family is not worse and U is within 0.5%.

### 16.7 Killed ideas

- **C4, distortion rays from lens metadata.** Its only motivating case is RELLIS, which is narrow (38°, MEASURED, GATE1_RESULT.md). The K harm is a near-global +0.21 log shift, which radial distortion would not produce at typical narrow-lens k1 (SPEC). Its test is already the K-validity audit (l.2934). Unrectified frames would be a data-prep fix, not a model input. Revive the 64-parameter flag only if fisheye or action cameras enter scope.
- **D4(c) / Σ_sf correction applied at inference.**
  - In-distribution β ≈ −0.05 (ρ ≈ −0.04, DERIVED) corrects RELLIS only from 0.341 to about 0.330. Under U it is about +0.125 (MEASURED, §16.2.4); the 0.136 figure in an earlier draft could not be traced (not verified).
  - ZEDD and RELLIS need incompatible γ (0.43 vs 1.58).
  - It repeats the killed R6-1 (l.2190). Kept only as a monitor (16.4).
- **D5, retrieval used only during training.** The neighbour loss is a quadratic form in per-image distillation residuals, so it only reweights distillation (DERIVED). Fold it into the distillation weights if wanted.
- **Gating K on the residual r alone.** ZEDD (K helped, |r| 0.35–0.54) and RELLIS (K hurt, r −0.15 to +0.46) overlap (DERIVED).
- **Hard-overriding K, Metric3D style.** Focal error passes 1:1 into depth (DERIVED), and true K was measured 152% worse on RELLIS-3D (MEASURED, post hoc).
- **Image-estimated focal fed back as "metadata"** (GeoCalib, ridge estimators). GeoCalib was +32–45% worse (as cited at REASONED_IDEAS l.423/l.566; implied focal noise σ_x ≈ 0.13–0.15 DERIVED at l.322). By the DPI it adds no information.
- **Aperture, ISO and exposure as scale cues.** No published depth use was found. At best they act as a scene-type prior, and scene-type priors are capped at −13% and already killed (MEASURED as cited at l.1221, estimators_domain_known.md; not re-read).
- **Captions or VLM size answers at inference.** They come from the same pixels (DPI). Already KILL (l.146). RSA (Zeng et al., arXiv 2410.02924; existence verified) predicts scale from text descriptions. The figure "0.147 vs an oracle of 0.058 on NYU, Table 1" was not found in the repo and is not verified. The abstract describes RSA as comparable to a GT linear-fit upper bound, so the claimed gap needs re-checking. The claim that RSA is fragile to wording is not verified.
- **Per-image object rulers and LLM size tables.** Availability 3.7% (MEASURED, PB pilot, l.87/l.1143). Optimal weight w* = −0.018 (DERIVED, l.1110, l.1143).
- **Inference-time retrieval of GT metric depth or scale.** Off-domain collapse ×2.30 (Depth Transfer, arXiv 2001.00987 Table 2; table not re-verified) and K23 R = .405 (MEASURED). C7.5 stays killed for GT-labelled banks.
- **RAD-style duplicated encoder.** A second ViT-L trunk is 24 × 12,598,272 = 302M parameters (DERIVED), which breaks the size cap on its own.
- **Hummingbird-scale dense bank.** About 15.7 GB at an assumed 768-d fp16 (DERIVED; dimension not verified), and it gives relative depth only.
- **Lample-size product-key memory in trunk FFNs.** 65,536 × 1024 = 67M per memory; 268M at the default (DERIVED). No vision evidence.
- **Banks built from evaluation or exposed datasets.** Leakage; not a generalisation claim.
- **Gravity alone as a scale cue.** It carries zero scale information (DERIVED).
- **Single-shot defocus.** Every published metric-scale method found needs an aperture pair, RAW or known depth bounds. Marigold-defocus (Talegaonkar et al., arXiv 2505.17358; verified) uses two photos, a small-aperture and a large-aperture shot. The "1.49–3.5 m bounds" is not in its abstract and is not verified. Parked.
- **Out of scope, listed only as excluded:** camera-level focal pooling across photos (K53 +7.0% [2.3, 11.5], explanation only; needs several photos), FUMET/StableCamH multi-frame height, and video, SLAM, pose or flow priors.

### 16.8 Review corrections

- **Fusion baseline.** The draft compared the mixture against a τ_K fixed at the clean σ_K (depth log RMS 0.183), which is a straw man. τ_K is learned (l.3923, l.4044). The corrected comparison is Round 15 τ_K 0.163 → mixture 0.142 (−13%), and ideal τ_K 0.155 → 0.142 (−8%). In AbsRel that is ≈ −0.009 / −0.006 × P(K), not −0.0102.
- **"Fails at p ≈ 10%"** holds only for a pinned τ_K. A learned τ_K is suboptimal, not catastrophic.
- **Joint covariance.** The claim "K never hurts in expectation" holds only in-distribution and with non-centred moments. Measured in-distribution value: 0.1–1.3%. It cannot fix RELLIS.
- **RELLIS "check".** (0.34 − 0.21)² = 0.13² is an identity, and the inputs are family-averaged signed means. For ensemble members other than our MoGe-2 teachers, g means "U minus K"; it is not a solver elasticity.
- **Cross term.** −0.0014 is 2E[e_s·g]. The single moment is −0.00069.
- **Floor bounds.** 0.1344 bounds the (image + K) floor. The image-only bound is 0.1757.
- **Shape under K** is +6.7–7.0% worse, not unchanged. As a result, 71% of the scale part survives K (not 74%), and the B→L scale share under K is 76%.
- **Bridge slope.** It was fitted at one point across two cohorts. Use 0.41–0.45 within one cohort.
- **C1:**
  - head parameters are 1,026, not 513, so the total is 8,706;
  - the sign is fixed to s*_K = s*_U − β̂·e_f with e_f = μ_f − log f*;
  - "tap cross-attention stays cached" is false with query FiLM;
  - P(halves RELLIS loss) 0.4 → 0.15.
- **C2:** shortcut guard added; resize vs crop distinguished; 35 mm route preferred; odds 0.35 → 0.25.
- **C3:** −32%/−7% are K-mode only; handheld σ_h ≥ 0.136; 1807.11130 re-labelled as training supervision; mostly a restatement of Round 2 #5.
- **C5:** re-sized up to −30% under U, because the anchor does not depend on focal error. The "seldom records focus distance" quote attributed to arXiv 2512.12425 is not in its abstract: not verified.
- **D1:**
  - parity needs R² → 1, not 44%;
  - stage-1 δ moved from GT-ratio columns to z_median (predictions only);
  - ρ_B/L = 0.72 measured, not 0.85;
  - the bank must come from outside the teacher's training pool;
  - values are stored at the final-depth level;
  - the self-match cutoff becomes leave-one-out;
  - π_R is replaced by a λ that sees the base precision;
  - odds 15%/5% → 10%/1%;
  - logged as "C7.5 reopened".
- **D2:** "exactly base at init" was false with appended self-attention tokens. Changed to a separate gated cross-attention with frozen blocks; parameters ≈ 1.12M.
- **D3:** undercounted. Net is +4.5M to +6.8M, not +4.52M.
- **D4:**
  - the kill criterion "max(U, K)" was inverted; it is now ≤ min;
  - the residual gate would discard ZEDD's helpful K;
  - p_bad trained at 0.1 is circular until E01 measures it;
  - the RELLIS-fix odds of 50% fell to about 5%, so (c) is killed as a fix.
- **Monte-Carlo inputs understate the real focal term** (modelled c·σ_f = 0.096 vs measured 0.1191). Absolute RMS values in 16.2.5 are approximate; only the differences matter.
- **Final integrity check (this pass):**
  - §16.2.2 split the raw drop from the scale-part drop: ViT-L K removes 0.0232 (29%) of the scale part, not 0.0204 (25.6%), which is the raw drop. ViT-B removes 18.5%, not 15.0%.
  - The α band lower end is +5.6%, not +5.5% (DERIVED).
  - The two-estimator fusion thresholds were recomputed: ρ ≤ 0.74 (equal σ) and ρ ≤ 0.50 (σ_r = 1.2σ_n), not 0.62 / 0.39. The verdict moves from "unlikely" to "marginal at best".
  - D1 gate MLP: 3 inputs, 81 parameters, so the D1 total is 65,745. Bank values are 2 columns, 1.0 MB, so the bank is 65.0 MB (≈ 23% of the weight saving).
  - Test 2 kill rule: geo5 has 3 non-DIODE domains, not 4.
  - The K53 "−2.6%" wording was clarified (true K is 2.6% worse on average; the RELLIS −166% and HAMMER −31% sources were added).
  - The RELLIS calibration note now cites the GATE1 lidar-edge check.
  - The C3 table reference was corrected to l.489. The C3 rig-height source was tied to l.488 (dev-split GT plane fits as pre-registered rig metadata, never the test sequence).
  - Object-ruler w* was re-tagged DERIVED (l.1110). The GeoCalib citation now points to l.423/l.566.
  - RSA numbers were re-tagged not verified. Marigold-defocus depth bounds were re-tagged not verified.
  - Citation spot-check (arXiv abstract pages): 2404.05405, 2412.09764, 2410.02924, 1807.11130, 2505.17358 and 2001.00987 all exist with matching titles. Numeric table values inside them were not checked.
  - Our architecture is named only VO-Depth throughout. MoGe-2 appears only as teacher or baseline. No quantization idea is proposed (fp16 is used only as a storage unit for byte counts).
- **Not verified this round:** RAD Tables 2–3, Depth Transfer table values, the RSA table values, the Lample and Berges tables, the Hummingbird key dimension, the Allen-Zhu 2 bits/parameter figure for vision, Lensfun licence and coverage, the camera-table source, Android calibration status on owner devices, the E020 log_scale sign convention, whether NYU "scene" ids are rooms, the Monte-Carlo w(r) and strategy table (not re-run), and the RELLIS U value 0.136 in an earlier draft.

## Round 17 (2026-12-24): finding a way — a smaller model at parity

*Context: the owner asked us to "find ways, dont stup until you find a way, be creative". We ran a five-round search on paper. In each round, proposers wrote ideas under several lenses. Reviewers marked each idea KEEP, WEAKEN or KILL and gave it odds. A builder combined the survivors into four recipes. A judge then re-derived the best recipe against a fixed bar. The judge's "missing directions" became the next round's lenses. This section records the outcome. It is read-only: no model was run, no model or dataset was downloaded, and no repository file was edited. Every probability here is a reviewed prior (SPEC), not a measurement.*

**Terms used below**
- **U / K.** Unknown camera / known camera.
- **Parity bar** (section at l.3832; text at l.3848-3850). The one-sided 95% upper bound of the mean per-family log(AbsRel student / AbsRel teacher) must be ≤ log 1.02 under both U and K. No family may be worse than 1.10x.
  - Teacher: MoGe-2 ViT-L, 330,901,544 params (MEASURED, l.3778).
  - Size cap: 248,176,158 unique params (DERIVED: 0.75 × 330,901,544; l.3870).
  - Ranking families by default are ARKitScenes, AV2 and Taskonomy. Hypersim and TartanAir count only by an owner D-entry (O-5, l.4091).
- **Beat mark** (l.3854). The bar is stricter than parity. The student must also beat "teacher + constant": a per-family, per-U/K log-scale constant fitted on train-bucket labels.
- **Search bar.** A recipe counts as "a way" only if both of these hold:
  - its judge-corrected chance of passing the parity bar is ≥ 0.40;
  - its key mechanisms have measured support.
- **T_off / T\*.**
  - T_off is the teacher's default token count. It is 3,600 unless the 74fbce05 read says otherwise (l.4250).
  - T\* is the student's working count, 1,200 by default.
  - Under the primary comparison, both models run at T_off (l.3846).
  - The registered T\* rule (l.4278) switches T\* to 1,800 if L@1200 is more than 2% worse than L@1800 under U or K. E001/D004 already shows K 2.1% worse at 1,200: 0.1071 vs 0.1049 (MEASURED, l.3207). T\* = 1,800 is therefore likely unless P0.5 differs (SPEC). Compute and memory figures below are at 1,200 tokens.
- **H_off.** The home-field offset. It is the part of the teacher's error on its own training families (ARKitScenes, AV2, Taskonomy) that a student trained on their ground truth (GT) can remove.
  - It counts for the registered in-family parity bar only. It does not count on public benchmarks.
  - Its constant part does not count toward the beat mark, because that mark compares against teacher + constant.
- **Drift credit.** MoGe-2 slips in scale on its own families at 3,600 tokens compared with 1,200 tokens. S7 signed log is −0.077 vs −0.037 (MEASURED, research_reset/architecture_v1/s7/SESSION7_REPORT.md:78,80). A student that does not slip gains that difference.
- **No GT at test time.** Every GT-derived constant in this section is fitted on train-bucket or cross-fitted labels. This covers ctl, KHF-1, cal_family and the plane audit. Each is used as a diagnostic or a training target, never as a test-time input.
- **λ, a, κ, δ** (all SPEC priors).
  - λ: how much a tied (reused) layer application is worth.
  - a: the share of tying damage removed by I3 alignment.
  - κ: distillation closure.
  - δ: the extra gain from a DINOv3-L trunk over DINOv2-L.
- **Route risk** (SPEC). A fixed multiplier for the chance that the tied route dies at a registered route kill: rule 6, the healing kill (l.4300), or the G1 kill (l.4508). It is 0.6 for DINOv2 recipes and 0.5 for DINOv3 recipes. It is applied together with a 0.9 protocol/label factor.
- **Memory models.**
  - M1: the Mac non-weight block is a constant 2.48 GB. The 2.48 GB is DERIVED (l.3203: 3.8 − 1.324 and 2.9 − 0.419). Treating it as constant is SPEC.
  - M3: the non-weight block scales with activations (k = 2.0, SPEC).

### 17.1 Bottom line

- **No. The search did not find a way that clears the bar.**
  - It ran 5 rounds and scored 119 ideas: 6 KEEP, 89 WEAKEN, 24 KILL. It built 20 recipes, 4 per round.
  - No recipe reached p ≥ 0.40, even on its proposer's own numbers. The best proposer figure was 0.28.
  - The judge-corrected odds for the best recipe of each round were 0.20, 0.15, 0.10, 0.08 and 0.15 (SPEC).
  - In every round the evidence test also failed: the decisive mechanisms have no measurement.
- **The best recipe is VO-Depth-F9K-v3** (Round 5, R2). If the DINOv3 race or the licence says no, it becomes VO-Depth-F9K.
  - Size: 235,940,279 unique params = 0.7130x of the teacher (DERIVED, corrected in 17.2).
  - fp32 weights: 0.944 GB vs 1.324 GB = 0.713x (DERIVED).
  - Judge odds of passing the registered bar: **about 0.15, range 0.10–0.20 (SPEC)**. The proposer claimed 0.28.
  - In the judge's central case U passes (median about 0.99) and K just misses (about 1.00). The U pass leans on drift credit as well as H_off,U (17.2 Step 7).
- **Why it beats the plain scaling line (on paper).**
  - Shrinking the teacher's own recipe to 235.94M params costs about +4.3% under U and +6.8% under K (DERIVED: ln(330.90/235.94) = 0.3382; exp(0.125 × 0.3382) = 1.043; exp(0.194 × 0.3382) = 1.068; exponents from l.4755-4757).
  - The recipe's central case is about +1.3% under U and +1.6% under K before any home-field credit (DERIVED, worked in 17.2). Five mechanisms account for the difference:
    1. **Depth without parameters.** All 24 layers are kept, but 9 middle pairs share weights. Each shared layer has its own rank-64 correction. Central prior: the trunk is worth an untied model of about 277M params, not 236M (SPEC).
    2. **Teach shape, learn scale.** Shape error barely depends on size: oracle-scalar shape AbsRel is 0.0474 for ViT-B vs 0.0418 for ViT-L (MEASURED, E001, l.3465). The student takes shape from the teacher and pays the size penalty mostly on scale.
    3. **A better starting trunk.** It uses DINOv3-L/16 instead of DINOv2-L. This is the only lever whose gain should carry over to public benchmarks (SPEC).
    4. **Cheap known-camera fixes.** Do not copy the teacher's K-mode shape bend (fwl-1). Add a road-plane camera-height vote (GPA-K).
    5. **Home-field.** The teacher carries a measurable offset on its own training families, and a GT-trained student can remove it. Under U it is **up to** about 1.5%: the S7-derived two-family mean is −0.15% to +1.45% (DERIVED, 17.2 Step 7). Under K it has not been measured.
- **Why that is still not enough.**
  - Mechanism 1 has no depth evidence. Its only support is LLM looping (RRT, l.3045-3051). Saunshi et al. (l.3058-3061) and Raptor (l.3067-3077) point the other way.
    - Saunshi Table 3: perplexity 7.90 looped vs 7.40 untied; closed-book QA 9.3 vs 11.2 (web-verified).
    - Raptor Table 1: every k is no better than the cheaper untied ViT-S on the NYUv2 probe (web-verified).
  - Mechanism 3's only same-size fine-tuned evidence is null. Depth Pro 2-L vs MoGe-2 on DIMED excluding KITTI gives scale error 0.136 vs 0.137 (as cited by the Round 5 judge; not located in this file; not verified).
  - Mechanism 5 is unmeasured under K, and the drift part has direct counter-evidence (17.2).
  - On public benchmarks the expected ratio is about 1.011 in both modes (judge field proxy, SPEC). That would roughly tie MoGe-2 L, not beat it.
    - The proxy uses the 7 DIMED sets. AGENTS §10 lists all of them as exposed and diagnostic-only.
    - A field claim is allowed only through P6 (l.3867).
- **New structural finding: paper design alone cannot clear the bar** (DERIVED).
  - Headline odds = route risk × 0.9 × joint odds. Even a joint odds of 1.0 caps the headline at 0.54 for DINOv2 recipes and 0.45 for DINOv3 recipes.
  - Reaching 0.40 would need joint odds ≥ 0.74 (DINOv2) or ≥ 0.89 (DINOv3).
  - Only measurements can lift the route-risk factor: the P1f heal-closure read (rule 6) and, later, GPU G1.
  - **"The way" is therefore to measure, not to design more.** Most of the decisive reads fit inside the Mac phases the owner has already approved.
- **The single number that decides it** (DERIVED, 17.2 Step 7). Under K, the student needs an in-family credit of:
  - about **1.2–1.6%** with DINOv3, or 1.5–1.9% if the file's own shape exponent (0.110, l.4755) replaces the search's 0.07;
  - **0.9–1.9%** with DINOv2, depending on the scale levers.
  - The low end of each range assumes SE 0.010 and the high end SE 0.0125.
  - The teacher's K offset on ARKitScenes, AV2 and Taskonomy can be read in the approved P0.5 run (ctl row, l.4496). The read costs minutes of CPU and no download beyond the planned P0 items. Its upper and lower bounds decide whether the tied route has a real chance (bands in 17.5, row 3).
- **Memory.**
  - The plan's pass mark (≤ 0.85x Mac peak at T\*, l.3873) is met only with decoder strips. The figure is 0.839 against a teacher run without strips (M1; strip saving DERIVED-conditional, see 17.2).
  - It is not met against a strip-tiled teacher: 0.894 (M1).
  - Under M1, parameters alone cannot reach the owner's 0.75x aim.
    - Any model above about 151.5M params misses it (DERIVED: (0.75 × 3.8 − 2.48 + 0.236) GB / 4 B).
    - The size line at 151.5M costs about +10% under U (DERIVED: (330.9/151.5)^0.125 = 1.103).
  - Under M3 the recipe sits at 0.709 (SPEC).
  - A ~25-minute Mac profile (P2a) decides between M1 and M3 (SPEC cost; R16 estimated 10–15 min, l.4950).

### 17.2 The best recipe in full: VO-Depth-F9K-v3

#### Components

| Part | What it does | Params | Status / file record |
|---|---|---|---|
| F9 trunk | 24 blocks, none dropped. B0 and B19–B23 untied; 9 tied pairs on B1–B18. LoRA r=64 on the 18 tied applications (r=32 if P1 rule 4, l.4298, says so) | 227,713,935 (F9 at r=32, l.3981) + 18 × 524,288 (r=32 → r=64 increment; 16,384 params per rank per application, DERIVED) = 237,151,119 (DERIVED) | F9 was R15's fallback (l.3981). r64 is new in this search |
| Trunk race | DINOv3-L/16 vs DINOv2-L, tie-compressed into the same F9 layout (block size 12,598,272, DERIVED) | v3 arm is −1,214,464 vs v2 (DERIVED: pos-emb 1,402,880 − extra p16 patch-embed 184,320 − 4 storage tokens 4,096) | R13 already proposed a DINOv3-B race (C5.1 KEEP, l.3302; M7, l.3376). The L-size tied version is new |
| I3 alignment | Before averaging each pair, permute MLP units and align heads (Hungarian + per-head Procrustes). Function-preserving. For RoPE (v3), q/k are aligned only within the RoPE commutant | 0 | New: 0 hits for "Hungarian"/"Procrustes". Differs from N1.2's mirror-symmetry involution (l.3501, l.3578) |
| 2r split | The two private LoRAs of a pair take components 1..r and r+1..2r of the whitened pair difference | 0 | New (pst-4) |
| Scale learning | GT scale and focal losses at token counts drawn from [T\*, T_off], from the start of S1 (HF4/fwl-3), not only in G2's last 20% (l.4477) | 0 | Counter-evidence: see weakest link |
| Teacher-scale targets (SC1 flood + RD-2) | Counted as one lever. **Default weight is 0 on the v3 arm**, because these targets cap the student at the teacher's scale | 0 | Needs P3 amendment (l.4370) and ruling 4 |
| fwl-1 readout rules | K mode reuses the U-pass shape. L_shapeT targets always come from the teacher's U readout | 0 | New |
| GPA-K | Road/floor-plane camera-height vote inside the closed-form scale solve, K mode only, AV2 first. The height is learned, not a test-time GT or protocol K+H input | 551–1,062 | Variant of R16 C3 (l.4891) and rig height (l.127, l.533). E08 (l.2641) kill gate at l.1290 |
| HF1/W4 GT-first | L_shapeT is off on GT-valid pixels; teacher infill is re-anchored to GT (training only) | 0 | New |
| C1-lite | Flag telling the scale module whether focal is measured or guessed | 2,560 | R16 (l.4705) |
| Decoder strips (R3-6) | Run the two full-resolution decoder stages in horizontal strips | 0 | R16 KEEP (l.4958). D2-CX half-resolution decoder only if P2a passes |
| R15 unchanged | ConvNeXt decoder, focal head with σ, 64-anchor scale module, L_shapeT, mandatory teacher-free G-noT control (l.3838, l.3862) | — | R15 |
| Evaluation | PP-2 frame-dense dev-estimate (owner-gated), ctl rows, FIELD-LEDGER claim family (owner-gated; only through P6, l.3867), AXF aspect-crop focal augmentation | 0 | New |

**Owner rulings the winner needs (17.6):**
- 1: memory metric;
- 2: DINOv3 licence, or fall back to F9K;
- 3: question (d), because L_shapeT distils from MoGe-2;
- 4: only if the teacher-scale targets are switched on;
- 9: GPU.

**Size, corrected here.**
- Round 5 listed 235,942,839. That double-counts C1-lite, because the W1 total 235,939,215 already includes it (DERIVED: 237,151,119 + 2,560 − 1,214,464 = 235,939,215).
- Correct total: 235,939,215 + ≤ 1,064 = **235,940,279 = 0.71302x**. That is 12,235,879 under the cap (DERIVED).
- DINOv2 fallback (VO-Depth-F9K): 237,154,743 = 0.71669x (DERIVED).
- Open 2-parameter discrepancy: GPA-K is listed as 551–1,062 params, but the Round 5 totals for F9K-v3 and F9K add 1,064. R2-D, R3-C, R2-C and R4-B add 1,062. This has not been reconciled, and it is immaterial to the cap.

#### How it changes VO-Depth (R15 plan of record)

| | R15 VO-Depth (T22-r32) | VO-Depth-F9K-v3 |
|---|---|---|
| Unique params | 190,983,055 (DERIVED, l.3970) | 235,940,279 (DERIVED) |
| Blocks kept / tied pairs | 22 kept, 2 dropped, 10 tied pairs | 24 kept, 9 tied pairs |
| LoRA rank | 32 | 64 |
| Init | DINOv2-L/14 (l.3835) | DINOv2-L or DINOv3-L/16, chosen by a race (needs a plan amendment to l.3835) |
| Tying init | Plain average | I3 alignment + 2r split |
| Scale training | GT-only, at T\*; random tokens only in G2's last 20% | GT at T\*–T_off tokens from S1; teacher-scale targets off by default on v3 |
| K mode | Reuses the U pass (l.4003) | Same, plus fwl-1 rules and GPA-K |
| Compute at 1,200 tokens | ≈ 913 GF (DERIVED in R15, l.4001) | ≈ 1,005 GF = 0.93x of 1,080 GF (DERIVED here from R15's per-part figures, l.3988-4001: 24 × 36.10 + 18 × 2.52 unmerged r64 LoRA + 90 decoder/heads + 3 scale; teacher MEASURED, l.4001). Round 5 gave ≈ 1,036 GF (0.96x); this pass could not reproduce that figure |

#### The maths, with worked numbers (all DERIVED from MEASURED E001 parts and SPEC priors)

**Error model.** The student's error ratio is split into a shape part and a scale part:

ratio_m = (S_m · s + C_m · c_m) / T_m

- **E001 parts.**
  - U: total T = 0.1216 (MEASURED, l.2983). Shape S = 0.0418 (MEASURED, oracle-scalar, l.1845). Scale C = 0.0798 (DERIVED: 0.1216 − 0.0418, l.4740).
  - K: T = 0.1012 (MEASURED, l.2984). S = 0.0446 (SPEC, transferred from geo5 ratios, l.4737). C = 0.0566 (DERIVED from that SPEC value, l.4740).
- **Effective trunk size:** N_eff = U_eq · exp[−(1 − a) · ln(U_eq / (N_u + λ·t))], with U_eq = N_u + t.
  - N_u = 235.94M unique params.
  - t = 113.38M params in the tied sets (DERIVED: 9 × 12,598,272).

**Step 1. Trunk.** Central priors are λ = 0.25 and a = 0.165, with I3 reduced for RoPE (SPEC).
- U_eq = 235.94 + 113.38 = 349.32M.
- N_u + λ·t = 235.94 + 0.25 × 113.38 = 264.29M.
- N_eff = 349.32 × exp(−0.835 × ln(349.32/264.29)) = 349.32 × exp(−0.2330) = **276.7M**.
- L = ln(330.90/276.7) = **0.1788**, about half of the plain-line gap of 0.3382.

**Step 2. Parts.**
- Shape: s = exp(0.9 × 0.07 × 0.1788) = 1.0113, with κ_sh 0.9 and α_sh 0.07.
  - Note: α_sh 0.07 is a search prior with no recorded source. The file's DERIVED shape exponent is 0.110 (l.4755). With 0.110, s = 1.0179 (sensitivity row in Step 7).
- Scale under U: c_U = exp(1.075 × 0.132 × 0.1788) = 1.0257. α_scale,U 0.132 is DERIVED (l.4756).
- Scale under K: c_K = exp(1.075 × 0.2265 × 0.1788) = 1.0445.
  - α_K centre 0.2265 is a SPEC prior. The file's transferred value is 0.253 (SPEC, l.4757).
- κ_sc = 1.075 > 1, because GT-only scale on ≤ 100k frames does worse than the size line (SPEC, from the K23/Block D memorisation evidence).

**Step 3. Ratios before levers.**
- U = (0.0418 × 1.0113 + 0.0798 × 1.0257) / 0.1216 = **1.0208**.
- K = (0.0446 × 1.0113 + 0.0566 × 1.0445) / 0.1012 = **1.0299**.

**Step 4. K levers at their expectation** (SPEC). fwl-1 contributes 0.65 × 0.0075 and GPA-K contributes 0.3 × 0.005, a total of 0.0064. K = 1.0299 × e^−0.0064 = **1.0233**.

**Step 5. DINOv3, shaded prior.**
- Judge prior: E[δ] = 0.45 × 2.25% × 0.75 ≈ 0.76% (SPEC).
- Applied to the whole ratio: U = **1.0130**, K = **1.0156**.
- That matches an untied model of about 298M params (U) or 306M params (K) on the size line (DERIVED: 330.9 × exp(−ln r / α)).

**Step 6. Pass point.** ln r ≤ 0.0198 − 1.645 · SE.
- SE 0.010 → r ≤ **1.0034**.
- SE 0.0125 → r ≤ **0.9992**.
- The judge uses SE 0.0125.
  - S7's 40-group paired SE is about 2.24% (DERIVED: CI half-width (15.7 − 6.9)/2/1.96, SESSION7_REPORT.md:112; dev = 20 + 20 groups, :32).
  - Assuming SE ∝ 1/√groups, SE 0.010 would need about 200 groups (DERIVED: 40 × 2.24²) and SE 0.0125 about 128 groups (DERIVED: 40 × (2.24/1.25)²).

**Step 7. The credit each mode still needs** (DERIVED).

| Case | U needs | K needs |
|---|---|---|
| F9K-v3, α_K centre 0.2265, SE .010 / .0125 | 0.96% / 1.37% | 1.21% / 1.62% |
| F9K-v3, Round 5 wider α_K prior (centre 0.2015) | same | 0.94% / 1.35% |
| F9K-v3, file α_shape 0.110 (l.4755) instead of 0.07 (U 1.0153, K 1.0184 after levers and δ) | 1.18% / 1.59% | 1.49% / 1.90% |
| F9K (DINOv2) with teacher-scale lever q 0.3 (Round 1 priors, SPEC: central U 1.0134, K 1.0190 × e^−0.0064 = 1.0125) | 1.00% / 1.41% | 0.91% / 1.32% |
| F9K (DINOv2), GT-only scale (q = 0: U 1.0176, K 1.0187 after levers; SPEC) | 1.41% / 1.82% | 1.52% / 1.93% |

- **U is covered only at the top of the measured offset range, or with drift credit.**
  - The KHF-1 ranges from S7 are ARKit about −2.9% to 0 and AV2 +2.6% to +2.9% (DERIVED in the search, not re-derived here).
  - Their two-family mean is −0.15% to +1.45% (DERIVED: (−2.9 + 2.6)/2 and (0 + 2.9)/2).
  - Taskonomy, the third ranking family, has no number. At 0, the three-family mean is −0.10% to +0.97% (DERIVED).
  - At about 1.5%, F9K-v3 U = 1.0130 × e^−0.015 = 0.998, just under 0.9992.
  - At the two-family midpoint (0.65%), U = 1.0130 × e^−0.0065 = 1.0064, which misses both pass points. U then also needs drift credit.
  - S7 measured a large U drift on these families between 1,200 and 3,600 tokens: ln(L3600/L1200) is 0.185 for ARKit (0.083/0.069) and 0.084 for AV2 (0.198/0.182) (DERIVED from SESSION7_REPORT.md:78,80). The counter-evidence below is why the judge kept only about 0.3 of the claimed drift credit.
- **K has nothing measured,** and the evidence leans against a K drift credit:
  - D004 KITTI K drift is −0.003 (as cited in the search; not re-verified).
  - On V5 geo5, K is 3.2% better at 3,600 tokens (as cited; not re-verified).
  - In this file, ViT-L under K is 2.1% worse at 1,200 than at 1,800 tokens: 0.1071 vs 0.1049 (MEASURED, D004, l.3207).

**Step 8. Odds.**
- Proposer: joint 0.625 → 0.5 × 0.9 × 0.625 = 0.28.
- The judge chain starts from the recipe's own sensitivity rows. It cuts drift credit to about 0.3 of the claim, uses SE 0.0125 and the α_K midpoint, and halves the DINOv3 increment in log. The result is **about 0.15 (0.10–0.20)** (SPEC).
- Median ratios on the registered bar: U about 0.99, K about 1.00. P(K point ≤ 0.9992) is about 0.45–0.5 (SPEC, judge).
- This integrity pass did not re-price the odds. It found two favourable inputs: α_sh 0.07 below the file's 0.110, and H_off,U taken at the top of its range. Both push toward the low end of the judge's range (SPEC).

#### Memory (SPEC until the P2a profile)

| Metric | Value | Arithmetic |
|---|---|---|
| fp32 weights | 0.944 GB vs 1.324 GB = 0.713x | DERIVED: 235,940,279 × 4 B / 1,323,815,904 B (teacher bytes MEASURED, l.4257) |
| Mac peak, M1, decoder dense | 0.901 | DERIVED: (0.944 + 2.48) / 3.8 (peaks MEASURED, E001, l.3202) |
| Mac peak, M1, strips | **0.839** | DERIVED: (0.944 + 2.48 − 0.236) / 3.8. The 0.236 GB strip saving is DERIVED in R16 (l.4958) only if the decoder phase sets the peak, which is unmeasured |
| Mac peak, M1, vs strip-tiled teacher (l.5034) | 0.894, fails 0.85 | DERIVED: 3.188 / (3.8 − 0.236) |
| Mac peak, M3, strips / vs tiled teacher | 0.709 / 0.918 | SPEC (Round 5) |
| A100 fp32 | ≈ 0.78 | SPEC: (0.944 + 0.376) / 1.7 (1.7 GB from MoGe-2 Table B.3 as recorded at l.3205) |
| Released MoGe-2 ViT-B on the same Mac metric | 0.763 | DERIVED: 2.9 / 3.8 (MEASURED peaks, l.3202) |

Plain reading: the teacher's own small sibling is not at 0.75x on this metric either. If M1 is right, the owner must name the binding memory metric (17.6, ruling 1).

#### Weakest link

**The K-mode in-family credit.**
- Central K is 1.0156 against a pass point of 0.9992. It needs about 1.6% of credit from H_off,K plus K drift, or 1.9% with the file's α_shape. Neither has been measured.
- The drift lever has counter-evidence.
  - MoGe-2's public training loop already samples token counts uniformly from num_tokens_range, after an optional low-resolution phase at the minimum. The sampling is at research_reset/third_party/moge_pinned/moge/train/train_moge12.py:273-276. The default range is [1200, 3600] (moge/model/v2.py:43).
    - So "learn scale across token counts" is what the public recipe already does. Whether the released checkpoint used this config is not verified.
    - The teacher still slips in-family: signed log −0.077 at 3,600 vs −0.037 at 1,200 (MEASURED, SESSION7_REPORT.md:78,80).
  - S7 fed 896-px images (SESSION7_REPORT.md:45). At 3,600 tokens the encoder upsamples 4:3 frames to about 966 px (DERIVED: 69 × 14). The 3,600 arm is therefore the only upsampled one.
  - On unseen SUN, 3,600 tokens is 2.1% better than **1,728** tokens, with CI [−0.7, 4.8] (MEASURED, SESSION7_REPORT.md:112).
- Two more unmeasured links sit behind that:
  - λ: there is no metric-depth precedent (R15).
  - DINOv3 δ: the same-size evidence is null and not verified.

### 17.3 Runner-up recipes

All odds are SPEC. Only the best recipe of each round received a judge-corrected figure. Judge figures from different rounds are not comparable. Later judges applied corrections that earlier judges did not, including SE 0.0125 and the drift counter-evidence. For example, R1-A's 0.20 was set before those corrections. Peaks are Mac M1 with strips (SPEC).

| Rank | Recipe | Unique params (DERIVED) | Proposer p | Judge p | Peak | Owner rulings | Why it is not first |
|---|---|---|---|---|---|---|---|
| 2 | R5-R1 VO-Depth-F9K (DINOv2 fallback of the winner) | 237,154,743 = 0.7167x | 0.24 | Not separately judged (≈ 0.13 if the Round 5 judge's corrections are applied, SPEC) | 0.840 | (d), P3 amendment, SC1 pool, memory metric, GPU | No benchmark-level lever. Field proxy 1.015 in both modes (SPEC) |
| 3 | R5-R3 VO-Depth-F9G (function inheritance) | 240,300,471 = 0.7262x | 0.27 | — | 0.843 | Three default-NO rulings: copy MoGe-2 weight deltas (l.3885), heal against MoGe-2 features (l.3886), modified teacher. **Needs owner ruling; MoGe-2 weights CC BY-NC-SA 4.0** (web-verified). 11.87M params (4.9%) are MoGe-derived | Field proxy 1.013. May import the teacher's drift |
| 4 | R1-A VO-Depth-F9A | 237,153,679 = 0.7167x | 0.09 | 0.20 (Round 1 judge, before later corrections) | 0.840 | (d), P3 amendment, memory metric, GPU | Needs λ ≳ 0.4 and H_K ≥ 1.5%, both unmeasured |
| 5 | R2-D VO-Depth-v3F9HK | 235,940,277 = 0.7130x | 0.19 | 0.15 (public-benchmark odds ≈ 0.05) | 0.839 | DINOv3 licence + R1-A's | H_K unmeasured |
| 6 | R2-C VO-Depth-F9HT (GT-corrected teacher) | 237,154,741 (C+ 240,300,469) | 0.19 | — | 0.840 | Modified teacher. **Needs owner ruling; CC BY-NC-SA 4.0** | The noisy-OR double-counted GT information. The corrected teacher's K behaviour is unmeasured |
| 7 | R4-B VO-Depth-K | 237,154,741 = 0.7167x | 0.18 | 0.08 | 0.840 | Fewest rulings (no licence acceptance) | Needs 63% recovery of the K line, i.e. behaving like an untied ~293M model (DERIVED: 330.9 × exp(−0.0238/0.194)) |
| 8 | R4-E VO-Depth-Lean / R5-R4 VO-Depth-T22-D2 | 216,127,067 = 0.6531x / 201,416,283 = 0.6087x | 0.13 / 0.10 | — | M3: 0.54–0.65. M1: 0.79–0.86 (SPEC; plain M1 strip arithmetic gives 0.818 / 0.803, DERIVED) | As R5-R1 | Trunk-only K is 1.030, and this is the recipe most likely to fail rule 6. It is the only recipe aimed at the 0.75x memory aim, and only under M3 |
| 9 | R3-C VO-Depth-F9v3K | 235,940,277 = 0.7130x | 0.20 | 0.10 | 0.84 | DINOv3 licence | K exponent 0.193 vs U 0.124 (DERIVED from E001) |

### 17.4 Surviving ideas by lens

These are the 40 reviewed survivors.
- Odds are each reviewer's parity contribution (SPEC). Do not add them together, and do not compare them with recipe odds.
- "Prior record" is the grep result in this file. Line numbers refer to REASONED_IDEAS.md.

| Lens | ID | Plain words | Reviewed odds | Cheapest test (scope) | Prior record |
|---|---|---|---|---|---|
| Tying damage | I3 | Line up the neurons and heads of each pair before averaging | 0.11 | CPU ~1 h, DINOv2-L, 9 pairs. Kill if the median whitened residual cut is < 15% or tap-4 is better on < 7/9 pairs (P1) | New |
| Tying damage | pst-4 | Split the pair difference between the two private LoRAs (2r split) | 0.088 | P1c extension, CPU 15–30 min. float64 rank-2r check ≤ 1e-10 (P1) | New |
| Tying damage | pst-1 AnnealTie-2r | Start untied. Shrink only the part of each pair's difference the tied model cannot hold | 0.095 | P1g DINOv2-B proxy ~4.5 h (needs +4.5 h of P1 time) | New (no soft-sharing hits) |
| Tying damage | pst-2 | Each middle application is its own mix of 9 shared templates | 0.09 | CPU 30–45 min generalised-Procrustes check (P1) | New |
| Tying damage | SP-1 UGT | Start tied pairs from a structured-pruned union instead of an average. DINOv2 only; not weight sparsity, and no MoGe-2 weights | 0.06 | CPU ~2 min on weights (P1) | New |
| Tying damage | W4-F8 control | Untie one more pair (F8-r64). This is the byte-matched control every attention trick must beat | 0.08 | +5 min in P1c/P1d (P1) | New |
| Tying damage | W2-eigen | Exact grouped key/value initialisation in DINOv2's head space | 0.07 | CPU ~15 min, float64 exactness (P1) | New (GQA: 0 hits). It only enables a grouped-K/V layout, and VO-Depth-GQA was killed in Round 5 (17.7). Not recommended unless a grouped layout is reopened against the W4-F8 control. Related: C3.4 attention-only sharing failed its own arm rule (l.3327) |
| Tying damage | HL-1 | Measure how fast healing closes the probe gap, then size S0 | 0.07 | Read at P1f checkpoints, ≤ 6 h (P1f, approved) | Extends rule 6 (l.4300) |
| Tying damage | HL-2 | Heal cheaply at 224 px, finish at T\* | 0.07 | ≤ 2 h Mac arm (P1 cap amendment) | New |
| Stronger basis | dinov3-W1 | Tie-compress DINOv3-L/16 instead of DINOv2-L | 0.12 | Frozen race ~30 min, then 5.3 h of paired heals (owner licence; cap ≥ 6.1 GB) | R13 C5.1 (l.3302), M7 (l.3376) |
| Stronger basis | AGG-1 | Race agglomerative trunks (C-RADIOv3, PE-Spatial) | 0.08 | Inside the P1d slot, ~1–1.5 h. +2.57 GB for L arms (cap ruling). C-RADIOv3 is under the NVIDIA Open Model License, which allows commercial use; non-C RADIO models are NSCL non-commercial (NVlabs/RADIO README, web-verified). PE-Spatial licence not verified | New |
| Stronger basis | I2 | Start from DA3METRIC-LARGE, a metric-adapted trunk (Apache-2.0, web-verified) | 0.07 | CPU ~5 min key/shape provenance check (cap ruling). The model card does not name the backbone (it says only a "vanilla DINO encoder", 0.35B params), so "DINOv2-L" is not verified | New. The DA3 Table 11 caveat is not re-verified |
| Inherit from teacher | I1 Δ-graft | Transplant MoGe-2's fine-tune delta as low-rank deltas. **Needs owner ruling (l.3885); CC BY-NC-SA 4.0** | 0.12 | Mac inference 20–30 min, rank-64 readout | New |
| Inherit from teacher | I4 critic | Train the trunk through MoGe-2's frozen decoder. **Needs owner ruling (l.3886); CC BY-NC-SA 4.0** | 0.10 | ≤ 7 h Mac after P1f | New |
| Inherit from teacher | HF2 | Distil from a cross-fitted, GT-fine-tuned MoGe-2 decoder. **Needs owner ruling (modified teacher); CC BY-NC-SA 4.0** | 0.15 | HF-E arm A4 ≈ 3.2 h (cap ruling) | New. Uses GT signal, not the killed self-distillation (17.7) |
| K scale | fwl-1 | K mode reuses the U shape; never copy the teacher's K shape bend | 0.11 | Free inside P0.5: three K readouts (P0) | New |
| K scale | GPA-K | Road/floor-plane camera-height vote, K only | 0.11 | GT plane audit (offline), CPU 15–30 min. Kill if AV2 SD(log h\*) > 0.05 or availability < 50% (P0) | R16 C3 (l.4891), rig height (l.127, l.533) |
| K scale | GPA-T | The same plane vote as a learned token | 0.10 | A/B in P1e, +30 min (P1) | New |
| K scale | fwl-2 | Differentiable ground-plane fit with a learned height | 0.09 | GT RANSAC, CPU minutes (P0) | l.127, l.533. Differs from killed PRF (17.7): no self-labelling, no documented rig height |
| K scale | L-NR1 DFA | Defocus-affine anchor from a tiny native-resolution blur stem | 0.10 | T0, minutes on P0 ARKit GT (needs the native-protocol ruling, 17.6 ruling 12) | Re-proposes parked defocus with a new mechanism |
| K scale | r5-fwl-1 PST-18 | Private scale tokens inside the tied trunk | 0.07 | CPU ~1 h float64 identity check (P1) | New |
| K scale | SC2 | Distil a calibrated multi-model scale into the scale module | 0.10 | Free CPU on stored gate1 records. Needs owner question (g) (l.4102) **and** ruling 4, because it breaks "scale and focal from GT only" (l.4370) | Committee PARK (l.2927) |
| Home-field / drift | KHF-1 | Replay the frozen S7 cohort under K with cross-fitted constants (diagnostic) | 0.15 | T0 zero bytes. Tier 1 ~3 h, +1.0 GB (cap ruling) | New |
| Home-field / drift | fwl-3 | Token-locked scale: do not inherit the teacher's 3,600-token slip | 0.14 | Free inside P0.5 (P_m,d read) (P0) | l.4477 only |
| Home-field / drift | HF1 GT-first | Use teacher shape only where GT is silent | 0.10 | ctl row in P0.5 (P0) | New |
| Home-field / drift | W4-GT-member | Treat GT as the best shape-committee member; reprice per family | 0.10 | P0.5 per-family aligned/raw (P0) | New |
| Home-field / drift | HF3 | Teacher path plus a small GT-only residual path (+213,890 params) | 0.08 | HF-E arm (cap ruling) | New |
| Home-field / drift | HF4 | Scale losses at T_off-range tokens from the start | 0.07 | HF-E arm A6. Counter-evidence at train_moge12.py:273-276 | l.4477 |
| Home-field / drift | DRIFT-1 | Collect the teacher's drift with a zero-param readout | 0.06 | Inside KHF-1 Tier 1 (ruling 8: does drift-driven parity count?) | New |
| Home-field / drift | r4-HK-1 KFI | Exact two-gap identity and per-family camera audit | 0.07 | Minutes of CPU on P0.5 outputs (P0) | New |
| Home-field / drift | r4-HK-2 HKV | K home-field volume curve, Taskonomy first | 0.07 | +2.3–2.8 GB over cap (owner) | New |
| Home-field / drift | r5-W1 CAP-LEDGER | Read the in-family size slope α and H per family from P0.5 (L vs B) | 0.07 | ~15 min CPU on P0.5 outputs (P0) | New |
| Shape committee | W1-SC-HF1 | Measure a scale-removed cross-lineage committee; use it only if it beats the teacher | 0.08 | Stored maps, zero inference (NC-SA-pending; (d), (g); other members' licences not verified) | Ensemble −5.0% (l.1876) |
| Shape committee | W2-SC-MED | One member per step, so the student learns the per-pixel median | 0.07 | Ridge probe on median labels (same rulings) | New |
| Memory | L1-D2CX | Stop the decoder at half resolution | 0.07 | P2a T0 + T1 arms, ~1 h CPU. No cached maps on disk yet | R16 Route 3 (l.4713) |
| Memory | L3-GRID | Render at the scoring grid with joint bilateral upsampling | 0.08 | ~20 min CPU on the P0.5 dump (P0) | New |
| Power | PP-2 | Frame-dense dev-estimate (m ≈ 16 frames per group) | 0.08 | Sub-panel inside P0.5. Needs ~1.1 GB, which does not fit the 5.4 GB cap (DERIVED: 4.69 + 1.13 = 5.82) | New. Differs from killed PPI++ (17.7) |
| Comparator | comparator-1 FIELD-LEDGER | Register a "beat at ≤ 0.75x their size" claim family | 0.08 | CPU minutes on DIMED per-image results (owner). The DIMED sets are exposed and diagnostic-only (AGENTS §10). A field claim is allowed only through P6 (l.3867) | New. Differs from killed COUNT-MAX |
| Comparator | comparator-2 AXF | Aspect-crop focal augmentation | 0.08 | Mac ~20 min, teacher on 40 crops (P0.1 amendment) | New |
| Comparator | r5-fwl-2 DLA | Re-price the K exponent from public size ladders | 0.08 | ≤ 0.168 GB public download + 30 min CPU. Fits under the 5.4 GB cap (DERIVED: 4.69 + 0.168 = 4.86 GB) but needs a P0.1 amendment | New |

**Open lenses the Round 5 judge named but the search never explored** (no odds; not reviewed):
1. **Ruler labels inside VO-Depth's scale module.**
   - This is E53, a 3–0 survivor (l.2601-2611). MAGE AbsRel goes 14.36 → 10.88 vs MoGe-2 (−24.2%), but NYU is 21% worse (as recorded at l.2605 from MAGE Table 1; not re-verified).
   - Grep finds no "MAGE" after l.3725.
   - It is the only K-favouring lever with paper evidence at field level.
   - Its owner gate is GPU spend (l.2611), costed at about 209–242 GPU-h (DERIVED, l.2606).
   - Labels are training-time only.
2. **Root-cause the token drift.** Separate input upsampling from per-family training resolution, using cached S7 records and ≤ 1–2 h of Mac inference (needs a P0.1 amendment).
3. **Taskonomy, the unpriced third ranking family.** Its drift and H are assumed 0. Every K lever is AV2-centric. Dev sampling skips the training-mix tar filter (l.4268).
4. **Anatomy of the Mac 2.48 GB non-weight block.** A zero-download, random-weight profile.
5. **The compute gap.** VO-Depth plans 690 A100-h (planning value, l.4502) vs MoGe-2's 3,840 A100-h (l.3791). There is no prior on whether the untied control G-L reaches the teacher at 690 h.

### 17.5 Test sequence with kill rules

The tests are ordered cheapest first.
- "Approved" means inside the owner's Mac approval of P0, P1 (including P1e and P1f) and P4, with a 5.4 GB cap (l.4109).
- Each approved step still needs a dated P0.1 amendment written before any data are seen.
- Costs are SPEC.

| # | Test | Scope | Cost | Kill / decision rule | What it decides |
|---|---|---|---|---|---|
| 0a | Read T_off from upstream 74fbce05 | Approved (P0.3, l.4250) | Minutes, ~0 bytes | T_off ≤ 1,800 → drop the drift credit, and F9K becomes its "no drift" row | Whether drift exists at the primary comparison |
| 0b | Power pre-check: count dev-estimate groups per family; simulate joint U ∧ K ∧ per-family power with a prior σ_g (0.16, SPEC) | Approved (P0, metadata) | Zero compute | Use the registered rule (l.4270): if simulated joint power is < 80% at Δ = 0, HOLD for owner ruling 7. The binding estimate uses σ from P0.5, P1 and P4 | Whether SE ≈ 0.0125 is even reachable |
| 0c | Dated P0.1 amendment registering all arms, reads and the bands in row 3 | Approved | Text | — | Integrity |
| 1 | P2a memory profile: per-module MPS current vs driver memory, dense vs 8-strip decoder, random weights. The same logger runs on the P0.5 teacher | Tiny-ViT code tests are in the plan order (l.4211, l.4213). The full-size profile is not in the (b) approval text and enters only through a P0.1 amendment that adds the logger to the approved P0.5 run (l.5024) | ~25 min, 0 bytes | KILL strips if the driver peak drops < 150 MB, or if tiled and dense differ by > 1e-6 × RMS in float64 (a bug). KILL D2 if the decoder is not the peak phase | M1 vs M3; whether 0.75x Mac is reachable at all |
| 2 | GT plane audit (RANSAC on GT, dataset K; offline diagnostic) | Approved P0 frames | CPU 15–30 min | KILL GPA-K if AV2 SD(log h\*) > 0.05 or availability < 50% (l.533, l.1290) | GPA-K, fwl-2 |
| 3 | **P0.5 teacher run + ctl row.** MoGe-2 L at 1,200 / 1,800 / T_off and B at 1,200 / T_off, on dev-select, with U and K from one forward each. Group bootstrap, 10k draws | Approved (≤ 4 h, l.4272; ctl, l.4496) | ≤ 4 h + minutes of CPU | See the decision bands below the table | The single unknown behind every recipe. Also gives first numbers for CAP-LEDGER, KFI, W4 and Taskonomy, and fixes T\* by the l.4278 rule |
| 4 | JBU and D2 arms on the P0.5 pre-resize dump | Approved | ~1 h CPU | Keep JBU only with ≥ 0.3% mean raw gain, no family worse than 0.3%, and F1 drop ≤ 0.01. KILL D2 if raw worsens by > 0.3% | L3-GRID, L1-D2CX |
| 5 | I3 + 2r split + spectrum on the 9 F9 pairs, DINOv2-L | Approved (P1c extension) | CPU ~1–1.5 h | KILL I3 if the median whitened residual cut is < 15% or tap-4 improves on < 7/9 pairs. Split is the default unless it is worse on ≥ 5/9. Float64 exactness must hold | Tying-damage priors a and λ |
| 6 | P1c/P1d: F9-svd32/64 × vanilla/aligned/split + F8 control; ridge depth probe | Approved | ~40 min | Rule 4 picks r (l.4298). Zero-shot rows are diagnostic only (rule 3, l.4297) | LoRA rank; F8 vs F9 |
| 7 | P1e anchors + GPA-T A/B on cached taps | Approved (P1e) | ~1.5 h | KILL the token if its UB ≥ 0 vs the closed form, or if its train/dev ratio is > 1.2x the closed form's | Scale-module design |
| 8 | **P1f heal of F9-r64 aligned+split** (as the P1 survivor), with HL-1 checkpoints at 750 / 1,500 / 3,000 updates | Approved (≤ 6 h, l.4282) | ≤ 6 h | **Rule 6: closure ≥ 0.7, or the tied route stops** (l.4300) | The only measurement that can lift the route-risk factor (17.1) |
| 9 | P4 smoke: C1-lite zero-init identity (l.5136); K-mode identity ℓ_K = ℓ_U to 1e-6; student 1,200 vs T_off token sensitivity on the 64-image list | Approved (P4) | Short | Correctness only. Any failure → fix, add a regression test, rerun once (l.4408) | Code readiness |
| 10 | DINOv3 race: R0 exactness, then a frozen D- and S-probe race (~30 min), then paired heals (5.3 h) | **Owner ruling 2** (licence, cap ≥ 6.1 GB) | ~6 h | KR1: kill v3 if the K S-probe gain is < 2% AND the D-probe gain is < 2%, or if either probe is significantly worse | Whether the winner is F9K-v3 or F9K |
| 11 | P1g AnnealTie proxy (DINOv2-B) | **Owner ruling 6** (+4.5 h P1 time) | ~4.5 h | KILL if the UB of pooled ρ ≥ 1, point ρ > 0.9 on any probe, or the merge jump is > 25% of P2's damage | AnnealTie |
| 12 | KHF-1 Tier 1, HF-E arms (HF1/HF3/HF4), SC1(b), RD-2 probe, PP-2 panel, HKV | **Owner rulings 3, 4, 6** (cap raises of +1.0 to +2.8 GB each; RD-2 ~5.5 GB scratch) | 2–4 h each | As registered per survivor | Corrected-teacher and K-volume evidence |
| 13 | GPU G1 at 0.3M: VO vs G-L, paired arms (GT-only vs blend, GPA-K on/off, v3 vs v2 +47 A100-h) | **GPU, owner ruling 9** | Hours of A100 | KILL the tied design if UB > log 1.03 under U or K, or any family > 1.10 (l.4508). Student drift > 0.5% at T_off → twin-pass fallback (see note) | λ, κ on real training |
| 14 | G2 interim at 25 / 50 / 75% (l.4510); full plan ≈ 690 A100-h (l.4502) | GPU | ≈ 690 A100-h + ~49 A100-h of labels (SPEC) | Registered interim rules | Parity itself |

**Row 3 decision bands.** The decisive read is H_K = H_off,K + K drift, per family, at T_off. These bands are DERIVED from the 17.2 Step 7 table and must be registered before data are seen:
- UB < 0.9%: no Step 7 row closes K centrally at either SE. Stop pricing the tied route as K parity.
- UB < 1.3%: no row closes K at the judge's SE of 0.0125.
- LB ≥ 1.62%: the central F9K-v3 K gap closes at SE 0.0125.
- LB ≥ 1.93%: every row closes, including the α_shape 0.110 row. If the result falls between these bands, re-price the recipes.

Row 3 also carries these kill rules:
- KILL the U drift credit if the LB of mean_d P_U,d ≤ 0.
- KILL the fwl-1 credit if the UB of mean log(K_c/K_a) ≥ 0 and the AV2 oracle-scalar drops by < 0.001.
- KILL GT-first if the AV2 aligned/raw share is < 0.5.

**Twin-pass note (row 13).**
- The twin-pass takes scale from a T\* pass and everything else from the T_off pass.
- It re-touches token-count fusion, which was killed (l.124, l.464-466, l.570). That kill fired on shape: aligned error at 3,600 was worse than at 1,728.
- The twin-pass claims no shape gain. Its new mechanism, scale drift, has new evidence (S7: −0.077 vs −0.037), so the re-proposal is allowed.
- It costs a second forward, in memory and compute, and it falls under ruling 8.

After P0, P1 and P4 finish or stop, every campaign download and cache is deleted. Only text is kept: results, logs, configs, manifests, per-image CSVs, hashes and code (owner rule, l.4120-4126).

### 17.6 Owner rulings needed

| # | Question | Default on silence | Unlocks | Cost / licence |
|---|---|---|---|---|
| 1 | Which memory metric binds: Mac driver, Mac tensor or CUDA? Is the comparator the strip-tiled teacher (l.5034)? | Plan mark ≤ 0.85x Mac driver at T\* vs the raw teacher (l.3873) | A decision on whether the 0.75x aim is pursued by parameters (impossible under M1) or by memory-specific design | None. Data come from test 1 |
| 2 | DINOv3 licence, personally requested and accepted. Executors never accept it (l.4087) | NO → recipe becomes F9K | The trunk race (test 10); plan amendment to l.3835 | VO-Depth weights would carry the DINOv3 License, not Apache-2.0. Web-verified terms (facebookresearch/dinov3 LICENSE.md, checked 2026-12-24): royalty-free, with no non-commercial clause in the text; ITAR and military/warfare uses barred; published research must acknowledge DINOv3; derivatives may be distributed only under the same agreement. Cap ≥ 6.1 GB (DERIVED: 4.69 + 1.15 × 1.213). DINOv3-L's real file size is not verified (gated). Disclose that part of any win comes from Meta's pretraining |
| 3 | Question (d) (l.4099): accept MoGe-2-distilled checkpoints (L_shapeT) as research-only, NC-SA-pending | NO | Any teacher-distilled student, including the winner | MoGe-2 weights are CC BY-NC-SA 4.0 (web-verified, Hugging Face model card). No MoGe-2 weights are copied |
| 4 | Amend "scale and focal from GT only" (l.4370) to allow teacher-scale targets (RD-2/SC1, SC2) | NO (GT-only) | The q lever, worth ~0.5% of K centrally (SPEC, 17.2 table) | SC1 pool licence not verified. ~0.3–0.6 TB streamed (SPEC). GPU only: on the Mac this would far exceed the 30 GB campaign download limit (AGENTS §4) |
| 5 | Lift the l.3885 / l.3886 exclusions or allow a modified teacher (I1, I4, HF2; recipe F9G) | NO | Function inheritance | **Needs owner ruling; MoGe-2 weights CC BY-NC-SA 4.0.** The student would be permanently NC-SA. Field proxy gain ≈ 0 (1.013, SPEC) |
| 6 | Mac resource raises: +4.5 h P1 (P1g); +5.3 h (race heals); cap raises (+1.0 GB KHF-1 T1, +2.15 GB HF-E, +2.4 GB SC1(b), ~1.1 GB PP-2, +2.3–2.8 GB HKV) | Not granted | Tests 10–12 | Inside the 30 GB campaign cap |
| 7 | If power is short: a wider margin or a larger dev-estimate (power rule, l.4270), or PP-2 | Stop before P5 | A testable bar at SE ≈ 0.0125 | +6.6 GB dev-estimate for PP-2 on GPU (SPEC) |
| 8 | Does parity driven by the teacher's T_off drift count, or must it also hold at T\*? | The primary comparison at T_off stands (l.3846). fwl-3 variant (a), which scores the student at 1,200 tokens, is not used | Honest framing of any pass; the twin-pass fallback | None |
| 9 | GPU (O-1): machine, type, hour cap | Not authorized | G1/G2 | ≈ 690 A100-h + ~49 A100-h of labels; HF4 +15–25% of S1; AnnealTie +14–28; G1-v3 +47; G-L3 control +28 A100-h (all SPEC). Data cap above 100k frames (l.4425) |
| 10 | Register the FIELD-LEDGER claim family ("beat X at ≤ 0.75x of X's size", Holm-separated) | NO | A claim that matches "beat the established models" when exact parity with MoGe-2 L is out of reach | None. It runs only through P6 (l.3867). The DIMED sets are exposed and diagnostic-only (AGENTS §10), so a fresh registered cohort is needed for any generalization claim |
| 11 | Ruler-label route (E53), if the owner wants it explored next | Not explored | The only K-favouring lever with paper evidence at field level | GPU spend (l.2611), about 209–242 GPU-h (DERIVED, l.2606). No MAGE dataset release was found (l.2606) |
| 12 | Native-resolution input for L-NR1 (DFA blur stem): a protocol change | NO | L-NR1 T0 | None for T0. A new protocol must be registered before any claim |

### 17.7 Killed ideas with reasons

The search output records verdicts and odds but often not the reason. The Reason column uses three source labels:
- "Recorded": the search output states the reason.
- "File": the evidence is in this file.
- "SPEC": the most likely reason, inferred here.

| Round | Idea | Odds at kill | Reason |
|---|---|---|---|
| 1 | Self-improved teacher (flip/zoom/crop TTA, seed or born-again self-distillation) | 0.01 | File: the optimal zoom-TTA weight is ≤ 0 (l.558). Multi-crop scale averaging flips sign by site (E26, l.2672). Seed ensembles remove ≤ 0.1% (l.2344) |
| 1 | Self-consensus scale over n views of the same weights | 0.005 | Same evidence (l.2344, l.2672). One set of weights gives highly correlated errors (SPEC) |
| 1 | One trunk, several minds (3 weight-shared members) | 0.005 | As above. Even cross-lineage models correlate at ρ 0.68–0.85 (l.941) |
| 1 | Corpus-scale metric labels from EXIF focus distance | 0.01 | File: EXIF focus distance is parked, with σ_c 0.1–0.3 indoors and a fusion weight of 7–40% (l.520) |
| 1 | Metric re-projection augmentation (synthetic dolly/height moves from GT RGB-D) | 0.005 | Reason not recorded. SPEC: it adds no scale information beyond the GT it is built from |
| 2 | HPL horizontal-plane ladder | 0.10 | Reason not recorded. SPEC: it overlaps GPA-K, and per-image rulers have negative evidence (availability 3.7%, w\* −0.018, l.5162) |
| 2 | PRF physics-rig flood (student's own plane fit + documented rig height) | 0.08 | Reason not recorded. SPEC: self-labelling is circular, and the rig heights are not verified |
| 3 | PPI++ / regression control variate on student-teacher disagreement | 0.07 | Recorded: "sized at zero compute: KILLED". PP-2 (frame-dense) survives instead |
| 3 | Teacher-side control variates (TCV) | 0.07 | Reason not recorded (same lens; PP-2 preferred) |
| 3 | Disagreement-PPS active testing | 0.07 | Reason not recorded (same lens) |
| 3 | D4-CX quarter-resolution decoder | 0.02 | SPEC: the accuracy cost exceeds the memory gain. The half-resolution D2-CX survives |
| 3 | D8-DGF eighth-resolution decoder | 0.01 | Same as D4-CX |
| 3 | SC-STACK per-pixel committee fuser | 0.05 | Reason not recorded. SPEC: a learned fuser over cross-fitted members overfits; NC-SA |
| 3 | KSA K-surprise anchor (9,042 params) | 0.035 | Recorded: it revives D4(c), which was killed as a fix (l.5152; monitor only, l.4907) |
| 4 | Theseus-tie (random swap of untied for tied blocks) | 0.085 | File: Theseus block replacement was already done as compression (N6.5, l.3542). AnnealTie-2r is kept instead |
| 4 | Teacher-quality slope (distil from MoGe-2 S, B, L) | 0.03 | Reason not recorded. SPEC: it does not measure λ or κ for VO-Depth's own trunk |
| 4 | "Where is the size gap made?" split | 0.02 | Reason not recorded (same lens; CAP-LEDGER survives) |
| 4 | GOP: buy in-family scenes, not frames | 0.07 | SPEC: it is a GPU data ask, and ≥ 100k frames needs a cap ruling (l.4425) |
| 4 | COUNT-MAX (maximise the number of field models beaten) | 0.07 | SPEC: it optimises a count, not parity. FIELD-LEDGER survives as the registration part |
| 4 | CA-split (chromatic aberration as an aperture pair) | 0.085 | Recorded: "likely KILL on ISP grounds" |
| 4 | Focus-breathing from ARKit per-frame fx drift | 0.085 | Recorded KILL; reason not carried |
| 4 | Native-resolution side channel on AV2/Taskonomy + optics fingerprint | 0.085 | Recorded KILL; reason not carried. L-NR1 (ARKit) survives |
| 5 | VO-Depth-GQA (4 shared K/V heads; the savings untie 3–4 pairs) | 0.03 | SPEC: dominated by the byte-matched F8-r64 control (W4-F8 survives). Its enabler W2-eigen is therefore not recommended (17.4) |
| 5 | B/L hybrid twin trunk (tied DINOv2-L shape + untied RADIO/PE-B scale) | 0.005 | Recorded: "KILL on arithmetic unless scale-residual correlation ≤ 0.5". The measured cross-model ρ is 0.68–0.85 (l.941) |

**Ideas this round re-touched that were already killed in the file.**
- The twin-pass readout re-touches token-count fusion. That idea was killed at l.124, l.464-466 and l.570; l.182 is the original proposal row.
  - The twin-pass is a fallback only.
  - The old kill fired on shape: aligned error at 3,600 was worse than at 1,728. The twin-pass takes only scale from the second pass and claims no shape gain (17.5 note).
- GPA-K and fwl-2 re-use rig height (KEEP, l.127, l.533) with a learned height, not a protocol K+H input.

### 17.8 How the search ran

- **Bar.**
  - Judge-corrected parity odds ≥ 0.40 on the l.3848-3850 bar, with measured support for the key mechanisms.
  - Size ≤ 248,176,158 unique params.
  - No quantization. No ground truth at test time.
  - VO-Depth must be original. Anything that copies or prunes MoGe-2 weights is flagged as needing an owner ruling.
- **Round structure.** Lenses → ideas → review (KEEP / WEAKEN / KILL with odds) → 4 recipes → judge. The judge re-derived the arithmetic, reproduced the Monte Carlo, and named missing directions, which became the next round's lenses.

| Round | Lenses | Ideas (KEEP / WEAKEN / KILL) | Best recipe (judge) | Proposer p | Judge p | Judge's main correction |
|---|---|---|---|---|---|---|
| 1 | better-teacher, compute-for-memory, inherit-not-learn, scale-specialist, recipe-and-data, smarter-pruning, wild-cards, scoreboard | 29 (1 / 23 / 5) | A. VO-Depth-F9A | 0.09 | 0.20 | λ and H are unmeasured. The committee adds nothing under K. The max stack makes the model permanently NC-SA |
| 2 | home-field distillation, K home-field measurement, size-line yardstick, DINOv3 trunk, physics anchor, fix-weakest-link | 22 (2 / 18 / 2) | D. VO-Depth-v3F9HK | 0.19 | 0.15 | H_K is unmeasured. Public-benchmark odds ≈ 0.05 |
| 3 | parity power, memory-first decoder, shape committee, layout knapsack, data breadth, H_K decomposition, fix-weakest-link | 25 (2 / 16 / 7) | C. VO-Depth-F9v3K | 0.20 | 0.10 | K exponent 0.193 vs U 0.124 (DERIVED from E001). Three mechanisms are unmeasured |
| 4 | progressive tying, exchange-rate calibration, K data volume, comparator, native-resolution side channel, fix-weakest-link | 22 (1 / 13 / 8) | B. VO-Depth-K | 0.18 | 0.08 | The line at 237.15M is U +4.2%, K +6.7% (DERIVED). The recipe needs 63% K-line recovery (≈ untied 293M) |
| 5 | attention-side compression, agglomerative encoders, test power, capacity-recovery pricing, heal length, fix-weakest-link | 21 (0 / 19 / 2) | R2. VO-Depth-F9K-v3 | 0.28 | 0.15 (0.10–0.20) | Drift has counter-evidence (train_moge12.py:273-276). The 3,600-token arm upsamples (966 px). SUN's sign flips (vs 1,728 tokens). SE ≈ 0.0125. DINOv3 E[δ] ≈ 0.76%. Field proxy ≈ 1.011 |

- **Totals.**
  - 119 ideas: 6 KEEP, 89 WEAKEN, 24 KILL.
  - 40 reviewed survivors (17.4).
  - 20 recipes.
  - meets_bar = false in all 5 rounds.
- **What the search did not do.** It ran no model, measured nothing new and used no GPU. Every probability above is a prior. Round 5's five missing directions (17.4, open lenses) were not explored.
- **Corrections made in this write-up.**
  - F9K-v3 size is 235,940,279, not 235,942,839: C1-lite was double-counted. A 2-param GPA-K discrepancy (1,062 vs 1,064) remains open.
  - The structural route-risk ceiling (0.54 / 0.45) and the per-mode credit table (17.2 Step 7) are new DERIVED results.
- **Corrections made in the integrity pass.**
  - R15 VO-Depth's 190,983,055 is DERIVED (l.3970), not a SPEC plan figure.
  - The E001 parts now carry per-part tags: U shape MEASURED, scale DERIVED, K shape SPEC (transferred, l.4737).
  - α_sh 0.07 is flagged as a search prior below the file's DERIVED 0.110 (l.4755), and a sensitivity row was added. The K credit needed rises to 1.49% / 1.90%.
  - H_off,U "about 1.5%" was corrected to the top of the S7-derived range (two-family mean −0.15% to +1.45%). "U covered centrally" was withdrawn.
  - SUN +2.1% is vs 1,728 tokens, not 1,200 (SESSION7_REPORT.md:112). The S7 drift and SE figures now cite SESSION7_REPORT.md lines.
  - Compute: Round 5's 1,036 GF was not reproduced. R15's per-part arithmetic gives ≈ 1,005 GF (0.93x).
  - The DINOv2 K-credit range is 0.9–1.9%, not 0.9–2.0%.
  - Test 3 bands were re-derived from the Step 7 table.
  - The test 0b power threshold was aligned to the registered 80% (l.4270).
  - The T\* rule risk was added: D004 shows K 2.1% worse at 1,200 vs 1,800 (l.3207, l.4278).
  - Line references fixed:
    - RRT is at l.3045-3051.
    - N1.2 is at l.3501 and l.3578, not l.3086-3090.
    - The E08 gate is at l.1290 (E08 at l.2641).
    - "MAGE release not found" is at l.2606.
    - C3.4 "failed its own arm rule" (l.3327).
    - The token-fusion kill is at l.464-466.
    - The parity text is at l.3848-3850.
    - The peak pass mark is at l.3873.
  - W2-eigen was marked as the enabler of the killed GQA recipe. SC2 also needs ruling 4. The native-resolution ruling was added as ruling 12.
  - Field-claim scope added: only through P6 (l.3867), and the DIMED sets are exposed (AGENTS §10). The beat mark excludes the constant part of H_off (l.3854).
  - SC1's streaming volume was marked GPU-only under the AGENTS §4 download limit.
  - The winner's required rulings are now listed in 17.2.
  - Cross-round judge odds were marked not comparable. The rank-2 judge cell was clarified.
  - No odds were raised.
- **Web spot-checks** (2026-12-24, read-only fetches):
  - Saunshi et al., arXiv 2502.17416, Table 3: 7.40 / 7.90 / 8.79 perplexity; closed-book QA 11.2 / 9.3 / 6.7. Matches l.3058-3061.
  - Bae et al., arXiv 2410.20672, Relaxed Recursive Transformers, Gemma conversion with layer-wise LoRA. The paper exists and its topic matches; the l.3048-3051 numbers were not re-checked.
  - Raptor, arXiv 2512.19941, Table 1: NYUv2 probe RMSE 0.648 / 0.618 / 0.607 vs ViT-S 0.600 and ViT-B 0.578; frozen backbone; parameter counts not reported. Matches l.3067-3077.
  - MoGe-2 ViT-L weights: CC BY-NC-SA 4.0 (Hugging Face card).
  - DINOv3 License terms as stated in ruling 2.
  - DA3METRIC-LARGE: Apache-2.0; backbone not named on the card.
  - C-RADIOv3: NVIDIA Open Model License.
- **Process note.**
  - While preparing this section, one temporary copy of the task text was written to the session scratchpad by mistake: /private/tmp/claude-502/s/825626827942/scratchpad/task_prompt.txt (434 bytes; present). No repository file was created, edited or deleted.
  - The same scratchpad also holds other small files dated 2026-12-24. Examples are the arithmetic scripts /private/tmp/claude-502/s/825626827942/scratchpad/dimed_h.py and /private/tmp/claude-502/s/825626827942/scratchpad/mc_recipeA.py, and a 22.5 KB copy of the NVlabs/RADIO README (/private/tmp/claude-502/s/825626827942/scratchpad/radio_readme.md).
  - They appear to come from the search rounds. They are outside the repository and contain no model or dataset.
  - The integrity pass wrote no file.

**Not verified this round:**
- DINOv3-L file size (gated) and DINOv3 commercial terms beyond the licence text.
- DINOv3 Table 14 probe figures (0.394 → 0.352).
- The PE-Spatial licence.
- The SC1 pool licence.
- Whether MoGe-2's actual training run used the public train_moge12 config.
- The checkpoint's own T_off.
- D004 KITTI K drift (−0.003) and geo5 K (+3.2%), used as cited.
- The Depth Pro 2-L vs MoGe-2 DIMED scale errors (0.136 vs 0.137).
- DA3 Table 11, and DA3METRIC-LARGE's backbone identity.
- The MAGE figures, which are as recorded at l.2605.
- The KHF-1 per-family H ranges.
- Round 5's 1,036 GF figure.
- The source of α_sh 0.07.
- The 0.236 GB strip saving and the M3 overhead model, both conditional until P2a.

## Round 18 (2026-12-24/25): Mac measurements and a reversal: the linear probe misled us, real depth metrics decide

All numbers below are MEASURED on the owner's Mac (Apple M5, MPS fp32, batch 1).
- **Registered plan:** `DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md`, amendments 1–27, each dated and hashed in events.jsonl. Raw rows are in results.csv.
- **Families:** ARKitScenes, Argoverse2 and Taskonomy. They are home-field and exposed, so every number is diagnostic, not a generalisation claim.
- **Cohort:** 104 dev_select images (26 groups) for reads and 132 train images for statistics and healing.
- **Statistics:** group bootstrap, 10k draws. Real-metric differences are in log-points (100 × natural-log ratio); the AbsRel ratio is e^(x/100).

### 18.1 The question this round answered

Can a trunk at least 25% smaller than MoGe-2 ViT-L be built from the big model's weights, by tying, width pruning or depth pruning, and keep its accuracy?

- Total cap: 248,176,158 parameters. Trunk cap: ≤ 221,021,839.
- We first measured with a cheap proxy, then with real depth metrics.
- **The proxy said yes. The real metrics said "not without training".**

### 18.2 Teacher facts (VOD-E003)

- **Working resolution.** T\* = 1,200 tokens. At its own default of 3,600 tokens the teacher is 7.6% *worse* (U).
- **ViT-B vs ViT-L.** MoGe-2 ViT-B is 11–14% worse than ViT-L in raw AbsRel (U).
- **Size slope.** α_U = 0.119, so size alone costs about +6.8% at 191M parameters.

### 18.3 The cheap proxy: a ridge probe on 4 trunk taps (P1d, "G")

G is the SI-log RMSE of a ridge regression from the trunk's taps (layers 6/12/18/24) to per-patch log depth, refit for every model. Lower is better.

| Row | Trunk params | G | Note |
|---|---|---|---|
| DINOv2-L, untied (L) | 304.4M | 0.2309 | reference |
| DINOv2-B (B) | — | 0.2385 | the L→B gap is 0.0076 |
| F9 tied r64, plain SVD init | 210.0M | 0.3780 | tap-4 cosine 0.07: collapse |
| F9 tied r64, **whitened** init (train statistics) | 210.0M | 0.2500 | about 138 plain heal updates' worth, for free |
| F9 tied **r101** whitened (T2) | 220.9M | 0.2416 | the rank lever beats r64 by 0.0084 [0.0059, 0.0109] |
| F8 r64 whitened (untie 15–16) | 220.5M | 0.2434 | |
| Depth-pruned D17 (greedy 7 drops) | 216.2M | 0.2598 | tap-4 cosine 0.335, yet G only +0.029 |
| **Width-pruned W1**: MLP 2401/4096 per block, FLAP + bias compensation | 221.0M | **0.2298** | **equal to L** (−0.0011 [−0.0046, +0.0026]) |
| Width k = 2048 | 203.7M (total 230.8M, −30%) | 0.2337 | inside the L→B gap |
| Width k = 1536 / 1024 | 178.5M / 153.3M | 0.2427 / 0.2716 | |
| Null predictor / random-init ViT-L | — | 0.4908 / 0.4876 | calibration |

**What it seemed to say.** Width pruning plus bias compensation, with no training, at parity with the full model at 25–30% fewer parameters.

**What the calibration rows show.**
- On the scale from "full model" (0) to "random network" (1), every compressed row falls between −0.4% and 16%. B sits at 3%.
- The probe refits a linear readout for every model, so it forgives any change a linear map can undo. It also sees only relative depth at patch resolution.

### 18.4 The real test: put the compressed trunk back into the teacher and measure depth (VOD-E014/E016)

**Method.**
- The same width plan was applied to MoGe-2 ViT-L's *own* backbone: statistics on train frames through its own encode path, selection on held-out train frames.
- Its frozen neck and heads were kept, and real metrics were measured on the 104 dev images.
- The unpruned ViT-L and ViT-B controls, re-run in the same invocation, reproduce E003 to 0.0 difference.

| Variant (U readout) | Raw AbsRel vs ViT-L, log-points (ratio) | vs ViT-B | δ1 |
|---|---|---|---|
| W2401 zero-shot | **+70** [+53, +88] (×2.02) | +56 (×1.76) | −13.4 pts |
| W2401 + closed-form tap re-alignment (TRA), folded into the projections, 0 extra parameters | **+56** [+33, +75] (×1.74) | +42 (×1.52) | −13.0 pts |

**TRA, and why it did not rescue W2401.**
- TRA fits a ridge map from student taps to teacher taps and folds it into the teacher's 1×1 projections and scale head, at zero extra parameters. The control (unpruned + TRA) is exactly unchanged.
- TRA halved the tap errors. Held-out relative MSE at tap 24 went 0.191 → 0.099, and CLS 0.64 → 0.18.
- The real metric moved only from +70 to +56 log-points (AbsRel ×2.02 → ×1.74).
- A frozen head is extremely sensitive: a residual tap error of 3–10% still costs about half again in AbsRel.
- One more lesson: ridge toward zero on the CLS map (48 tokens, 1,024 dimensions) wrecked the *unpruned* control (+21 log-points, ×1.23). The identity prior was the fix.

**Conclusions (MEASURED).**
1. The probe is too lenient to rank compression routes (registered use, Amendment 11).
2. No zero-shot route is close. Every route has to be healed or distilled, and routes must be compared by how *fast they recover* on real metrics.

### 18.5 Closed-form improvements to the tied route (VOD-E020, local objectives, DINOv2-L)

**PS-tie** (pair-specific whitening; new derivation in this round).

For a tied pair (a, b) with private low-rank deltas, the exact optimum over the shared matrix and the deltas uses a pair metric:

  P = C_a (C_a + C_b)⁻¹ C_b,  G* = trunc₂ᵣ(D P^½) P^−½,  W_s = [(W_a − Δ_a)C_a + (W_b − Δ_b)C_b](C_a + C_b)⁻¹

The current method instead uses the mean second moment C̄/2.
- The two agree when C_a = C_b.
- **Worked example:** C_a = diag(1, 0.01), C_b = diag(0.01, 1), F = I gives J_PS = 0.0198 vs J_meanC = 0.505.
- **Measured:** adjacent DINOv2 blocks have very different input statistics (‖C_a − C_b‖/‖C̄‖ = 0.58–1.86).
- **Gate:** the median held-out local error reduction is **45%** (36 items, r101). The bar was 5% and the prediction 5–30%.

**Water-filled ranks** (multiple-choice knapsack over 36 matrices at T2's exact bytes).
- A further **28%** local reduction under PS (15.9% under meanC).
- The allocation moves rank from early pairs to late pairs and unties two projections.

**Caveat.** These are local errors. A probe G or real-metric gain is not yet measured; that is E018.

### 18.6 Memory (VOD-E019)

The hypothesis "driver − allocated = attention-score heap" failed: the residual is 2.3–3.2× the prediction on 4/4 rows. Under the registered rule, claims use **allocated** memory only.

| Model | Forward allocated memory vs MoGe-2 ViT-L at 1,200 tokens |
|---|---|
| F9 r64 student | 0.70× |
| T22 r32 student | 0.59× |

### 18.7 Healing (VOD-E005, F9 r64, plain init, DINOv2-L, probe reads)

- **Progress:** G 0.378 (u0) → 0.251 (u100) → 0.248 (u250), with tap-4 cosine 0.877.
- **Truncated by plan;** rule 6 not decided.
- **Train−probe cosine gap** grew 0.008 → 0.021: over-fitting on 132 frames.
- **Fitted exchange rate:** excess ∝ u^−0.18. At that rate plain Mac healing can never reach closure, so the GPU plan needs whitened or PS initialisation and much more data.

### 18.8 The algorithms work on real metrics (VOD-E018, zero-shot, no training)

The same frozen-head harness, the same 104 dev frames and controls (they reproduce E003 to 0.0). Every trunk is 220.9–221.0M parameters, 27.4% below ViT-L's 304.4M.

| Row | U vs ViT-L, log-points [90% CI] | AbsRel ratio | vs ViT-B | K vs L | Kc vs L |
|---|---|---|---|---|---|
| W-bc (FLAP-uniform + bias) | +70.2 [53.2, 87.7] | ×2.02 | +56.5 | +65.9 | +61.1 |
| T-meanC (F9 r101, whitened) | +37.8 [28.6, 47.1] | ×1.46 | +24.1 | +42.6 | +44.5 |
| T-ps (PS-tie) | +18.0 [12.8, 23.1] | ×1.20 | +4.3 | +22.3 | +21.0 |
| T-psc (centred PS) | +16.6 [11.2, 22.3] | ×1.18 | +2.9 | +21.5 | +20.7 |
| W-ridge (OBS-global + Schur ridge) | +13.8 [4.8, 23.7] | ×1.15 | +0.1 [−8.7, +7.7] | +20.8 | +22.4 |
| **T-ps+wf (PS-tie + water-filled ranks)** | **+6.2 [0.5, 11.4]** | **×1.06** | **−7.5 [−18.1, +1.9]** | +12.4 | +14.8 |

**Paired effects of each algorithm (all supported):**
- Ridge compensation vs bias-only: −56.4 log-points.
- PS-tie vs the mean metric: −19.8 (PSc −21.2).
- Water-filled ranks on top of PS: −11.8 [−17.5, −7.0].

**Readings.**
1. The probe predictions held in direction but understated the size. On the probe, PS and water-filling were worth a few thousandths of G. On real depth they are worth 12–20 log-points each.
2. The local-objective gate (E020: 45% median error reduction) was the better predictor.
3. A 221M trunk built in closed form from ViT-L, with no training, is within ×1.06 of ViT-L's AbsRel and better than ViT-B by point estimate (CI includes 0).
4. The two routes fail differently:
   - W-ridge keeps shape better (oracle-scale AbsRel +9.2) but loses scale (raw +13.8).
   - T-ps+wf keeps scale (raw +6.2) but loses more shape (oracle +14.1).
   - A hybrid is the obvious next step (ALG-2).
5. The water-filled map was fitted on DINOv2-L statistics and transferred unchanged, so a map refit on the teacher's own statistics is untested headroom.

### 18.9 Healing the closed-form trunks made them worse (VOD-E017, E022a/a2)

**Method.** Distil the trunk toward the teacher's taps (L_heal: LayerNorm'd taps, mostly direction, CLS cosine at tap 4). LoRA (about 28M trainable) plus norms, biases and LayerScale; 250 updates of 4 frames over 132 train frames. Real AbsRel is read through the frozen teacher heads at u0, u100 and u250.

| Arm (U vs ViT-L, log-points) | u0 | u100 | u250 |
|---|---|---|---|
| Tied T-ps+wf, lr 2e-4 (E017) | **+6.2** | +38.5 | +23.0 |
| Tied T-ps+wf, lr 2e-5 (E022a) | **+6.2** | +8.3 | +9.0 |
| Width W-ridge, lr 2e-4 (E017) | **+13.8** | +21.4 | +19.3 |
| Width W-ridge, lr 2e-5 (E022a2) | **+13.8** | +20.1 | +21.7 |

**What this shows.**
- **Step size.** At lr 2e-4 the tied arm's training loss *rose* as the warm-up finished. A 10× smaller step removes most of that damage: −14.0 lp [−20.5, −7.9] at u250.
- **Objective.** Even at the small step, tap healing never beats the closed-form start. The width arm gets significantly worse (+7.9 [+0.6, +15.5]) while its tap error improves.
- **Where it breaks.** K and Kc, the readouts that use the true focal length, often improve while U, which uses the predicted focal, gets worse. The tap objective lets the focal/scale path drift, and the frozen head punishes that.
- **Consequence.** The closed-form trunk is a strong point that naive feature distillation walks away from. Any training must be (a) small-step and (b) scored on the outputs the heads produce, not on tap similarity.

### 18.10 Output-level healing (VOD-E022b): helps shape, not the unknown-focal metric

**Method.** As in 18.9, at lr 2e-5 for 250 updates, but with the *heads* objective. The student's outputs, read through the frozen teacher neck and heads, are matched to the unpruned teacher's outputs:
- points as L1 on (x/z, y/z, log z);
- the mask as KL;
- the metric scale as L1 in log;
- normals as 1 − cos.

The loss-weight rule sets the weights from the zero-shot terms. No GT is used.

| Arm, log-points vs ViT-L | u0 | u100 | u250 |
|---|---|---|---|
| b1 tied T-ps+wf, U | **+6.2** | +10.2 | +9.8 |
| b2 width W-ridge, U | +13.8 | +9.9 | +13.0 |

**What this shows (MEASURED).**
- **Tied arm.** The heads objective did not rescue it: u250 − u0 = +3.6 [−1.6, +7.8] in U, and parity was not reached.
- **Width arm, focal known.** Here healing works. In K, u250 − u0 = −11.8 [−19.3, −4.2]; in Kc, −13.2 [−20.1, −6.2]. In K the width arm ends 14.5 log-points better than ViT-B (point estimate).
- **Diagnosis (verified).** The U gap of the closed-form tied trunk is essentially *one scalar per image*. Swapping the teacher's own log-metric-scale output ℓ into the zero-shot tied rows brings U to +0.9 to +1.2. This uses teacher output, not GT, so it is a diagnostic only.
- **A defect in the loss-weight rule.** It took w_mask = 100 from a degenerate 4-frame Taskonomy batch, so the mask term was 68.5% of b1's loss.
- **Next steps (registered, Amendment 26):**
  - E027 caps the mask weight at 1 (b1 + `--mask-weight-max 1`), a falsifier for the mask-weight explanation;
  - E028 refits only the last layer of the scale head (a ridge to the teacher's ℓ, 132 train frames × 8 views, leave-one-group-out CV);
  - E021 re-fits only the heads on frozen trunks.

### 18.11 Block 0 is nearly free (VOD-E023, zero-shot)

- **TB0.** T-ps+wf with block 0's MLP width-pruned to keep 512 (W-ridge construction).
  - TB0 − T0 = **+0.08 [−0.45, +0.57]** log-points in U. That is non-inferior within the registered +2.0 margin (H23a supported).
  - Trunk 213,564,928, total 240,719,247: **−27.25%** vs MoGe-2 ViT-L, at the same accuracy as T0 (−25.03%).
- **TB0r.** The same, with the freed 7.3M parameters reinvested in ranks: +1.13 [−1.31, +3.83], inconclusive.
- **WL2.** The width arm with blocks 22–23 protected failed its train-side splice gate (rms 4.57 > 4.0 lp), so it was not read.
- **Use.** Block 0 at keep 512 is now a standing component of later tied candidates.

### 18.12 The composed hybrid MLP: the first zero-shot row inside noise of ViT-L in U and K (VOD-E024)

**Construction (HYB, no training).**
- Attention is tied with PS-tie and water-filled ranks, as in T0.
- Each tied pair's MLPs are *composed*: a shared up-projection, pair-specific low-rank corrections, and a ridge-refit fc2 on the teacher's fc2-input moments. The per-item ranks come from a multiple-choice knapsack over κ, r1 and fc2.
- Block 0 is width-pruned (the E023 credit).
- HYB221 is built at the parameter cap, HYBiso at the iso-quality target.

| Row | Total params (vs ViT-L 330.9M) | U vs L | K vs L | Kc vs L | U oracle vs L |
|---|---|---|---|---|---|
| T0 (T-ps+wf) | 248.06M (−25.03%) | +6.2 [+0.5, +11.4] | +12.4 | +14.8 | +14.1 |
| **HYB221** | **248.06M (−25.03%)** | **+1.8 [−4.2, +7.3]** | **+1.6 [−3.3, +5.5]** | +0.7 | +4.8 |
| HYBiso | 210.15M (−36.5%) | +15.5 | +24.3 | — | — |

**Paired, HYB221 − T0:**
- U −4.4 [−9.9, +1.2], inconclusive (H24a registered primary; no registered Use fires);
- oracle −9.3 [−14.0, −4.2];
- K −10.8 [−15.4, −6.5];
- Kc −14.0 [−18.3, −10.0].

HYB221 vs ViT-B: U −11.9 [−20.2, −4.6].

**Readings.**
1. The composed MLP removes most of T0's *shape* loss (oracle +14.1 → +4.8). With the true focal length, HYB221 is within noise of ViT-L.
2. The remaining U gap is mostly one family: ARKitScenes +13.5, Argoverse2 −7.5, Taskonomy −0.7. It is again a per-image scale problem, the target of E028.
3. HYBiso is about ViT-B quality at 36.5% fewer parameters than ViT-L.
4. **Exposure.** dev_select has been read many times, and the three families are MoGe-2 training data. This is *not* a parity claim. A parity claim needs the single adopted candidate to be read once on the confirmation cohort, which is GPU-side (P6) and needs owner approval.
5. **Follow-up (Amendment 27).** HYB221 is designated the lead, and the record discloses that it was chosen on non-primary dev readouts. E028 adds H28e (HYB221 + scale refit), co-primary with H28a. A heads-objective heal of HYB221 is planned as E030.

### 18.13 Mac engineering facts

- **MPS LayerNorm gradients** are wrong on torch 2.8.0 (relative L2 error 27). The CPU workaround costs about 35% of heal time.
- **MPS has no float64.** `.to('cpu', float64)` casts on the device first and fails. Move to CPU, then widen. Fixed in harness.mlp_errors, with a regression test.
- **Heal speed:** 14.6 s per update (4 samples, 1,200 tokens) with checkpointing. Without it the peak is over 12 GB.
- **Concurrency:**
  - Three concurrent MPS jobs tripped the swap guard.
  - Two concurrent heads-objective heals did too: swap +1,400 MiB at u107, then free memory 18% at u116.
  - The rule is now **one MPS job at a time**. Resumed runs reproduce exactly.

### 18.14 What this round changes in the plan

- **Best construction so far: HYB221**, closed form from the teacher's weights at −25.03% total parameters. TB0 (−27.25%) is the smaller option at T0 accuracy.
- **Shape is nearly solved in closed form. Metric scale under unknown focal is the remaining gap.**
  - A per-image scalar explains most of T0's U gap.
  - The cheapest fix to try is the scale path: a refit of the last scale-head layer (E028), then output-level healing with a sane mask weight (E027, then E030 on HYB221).
- **Healing lessons.** Small steps only (2e-5 not 2e-4). Score on the heads' outputs, not on taps. Never let a loss-weight rule be set by a degenerate batch.
- **GPU recipe implication.** Start from HYB221's closed form, not from a plain SVD init. Heal against the teacher's outputs with a capped mask weight and a protected scale path. Read once on a fresh confirmation cohort.

## Round 19 (2026-12-25/26): why healing hurt (step size), the scale path, and the GPU recipe

All numbers below are MEASURED on the owner's Mac (MPS), identity a1671169 unless noted.
- **Registered plan:** amendments 27–30 in VOD-PREREG.md.
- **Protocol:** dev_select, 104 frames, raw AbsRel. **U** = unknown focal (predicted camera). **K** = known focal. **Kc** is the other known-focal readout.
- **Units:** lp = log-points (100 × natural-log ratio of AbsRel), vs MoGe-2 ViT-L unless stated. Negative is better for a paired change.
- **Brackets:** [LB, UB] = one-sided 95% bounds, 26-group family-stratified bootstrap, 10k draws.
- **Status of numbers:** dev_select is exposed. Nothing here is a parity or generalisation claim.

### 19.1 The short answer

- **Healing hurt the tied model mainly because the steps were too big** for its starting point. It was not the mask-loss weight.
- **With a matched step size the damage stops.** Healing is then harmless, but not yet clearly helpful.
- **The per-image scale gap cannot be fixed in the last scale layer.** It has to be fixed further upstream.
- **HYB221 is still the lead** at −25.03% parameters.

### 19.2 First suspect cleared: the mask weight (E027)

E027 (registered, Amendment 26 §6) repeats b1 (tied T0 heal, heads objective, lr 2e-5) with the mask-loss weight capped at 1 instead of 100. Guards G27a–c passed.

| Run, U vs ViT-L, lp | u0 | u100 | u250 |
|---|---|---|---|
| b1 (mask weight 100) | +6.18 | +10.23 | +9.80 |
| E027 (mask weight ≤ 1) | +6.18 | +11.70 | +16.96 |

- **H27a REFUTED:** E027 − b1 at u250, U +7.16 [+0.23, +15.62].
- **H27b REFUTED:** E027, u250 − u0, U +10.78 [+4.18, +17.31]. K is inconclusive (+2.55 [−2.95, +6.65]).
- **Lesson:** the mask weight was not why healing hurt.

### 19.3 The real cause: how far each step moves the network (descriptive, train-side)

**How we measured movement.** Over 250 updates, D = sqrt(Σ Tr(dW C dWᵀ)).
- dW is the change in a weight matrix.
- C is the teacher's input second moment for that block (blocks 1–18, qkv/proj/fc1).
- So D measures how much the *outputs* of the layers move, not how much the raw numbers move.

| Heal at lr 2e-5 | Kind | D |
|---|---|---|
| b1 | tied | 3.80 |
| E027 | tied | 4.42 |
| E022a | tied | 4.90 |
| b2 | width, fresh zero-init LoRA | 0.68 |
| a2 | width, fresh zero-init LoRA | 1.36 |

The tied heals' training loss rose after warm-up. The width heal's loss fell.

**Why the tied model moves so much.**
- A LoRA update is a product of two small factors, B and A.
- In the tied students, these factors do not start at zero. They start at the closed-form tie correction (‖B₀A₀‖ = 115.8).
- Adam takes a fixed step on each element. That step is then multiplied by the size of the *other* factor.
- So large starting factors make large output changes from the same learning rate.

**A model of the overstep** (r = rank, in = input width, out = output width):

  R = [out·Tr(A₀CA₀ᵀ) + ‖B₀‖²Tr(C)] / [out·r·Tr(C)/(3·in)]

sqrt(R) is how many times further a matrix moves than a fresh LoRA would.

| Matrix class (tied factors) | Median sqrt(R) |
|---|---|
| fresh LoRA (sanity check) | 1.0 exactly |
| fc1 | 3.85 |
| qkv | 4.0 |
| proj | 7.34 |
| fc2 | 16.9 |

The maximum is 170 (block 3 fc2, rank 3).

**Outside check.** An OpenAI model, run in a read-only sandbox, reviewed this independently. It found the model a valid *local* model, but not a calibrated prediction of the training path.

### 19.4 The test: a step-matched learning rate (E031)

E031 (registered, Amendment 30) is b1 exactly, but with lr 4e-6 (= 2e-5 × 0.676 / 3.804, rounded up). This aims the tied model's movement at the width model's. Guards G31a–c passed.

| Hypothesis | Result, lp | Verdict |
|---|---|---|
| H31a: u250 − u0 | U −0.64 [−3.24, +1.71]; K −1.62; Kc −2.07 | inconclusive |
| H31b: vs b1 at u250 | U −4.26 [−7.19, −0.73]; Kc −3.11 [−5.73, −0.77] | **SUPPORTED** |
| H31c: D inside the predicted [0.4, 1.6] | D = 0.91 | **SUPPORTED** |

- **Training loss fell:** 0.0487 over updates 1–25, 0.0453 over updates 201–250. The unweighted scale, points and normal terms fell steadily.
- **Focal got better:** the distance to the teacher's focal, |Δφ|, moved −1.05 [−1.36, −0.73].
- **Lesson:** a step-matched learning rate stops the damage. Healing becomes harmless but not yet clearly helpful.
- **Still too big for fc2.** It is predicted to overstep about 3.6× even at 4e-6.
- **Next fix (design only):** a separate rate per matrix, lr_m = lr / sqrt(R_m).

This agrees with an independent warning from the other team: AdamW fine-tuning of full pretrained matrices at lr 3e-5 damages MoGe-2 within 50 steps. Only zero-initialised residuals and small parameters train safely.

### 19.5 How much of HYB221's gap is scale? (diagnostic)

We gave HYB221 the teacher's per-image scale-head output ℓ. This uses the teacher at test time, so it is **not deployable**. It only shows where the error lives.

| HYB221, lp vs ViT-L | Own scale | Teacher's ℓ |
|---|---|---|
| U | +1.80 | −2.74 (Δ −4.54 [−7.50, −1.10]) |
| K | +1.59 | −0.35 |
| U, ARKitScenes | +13.5 | +4.5 |
| U, Argoverse2 | −7.5 | −9.2 |
| U, Taskonomy | −0.7 | −3.5 |

**Reading.** HYB221's *shape* is near teacher level. One number per image is the remaining U gap.

### 19.6 Can we predict that number from the last layer? Mostly no (E028)

E028 (registered) refits the last layer of the scale head to the teacher's ℓ, by ridge regression on 132 train frames. No GT is used.

**The gate, set before reading results.** On train frames, the cross-validated error had to be at most 0.9 × the error of a single constant shift (G28).

| Model | CV rms ratio (≤ 0.9 passes) | Gate |
|---|---|---|
| T0 | 0.973 | fail |
| TB0 | 0.971 | fail |
| HYB221 | 0.975 | fail |
| b2 | 1.008 | fail |
| W-ridge | 0.741 | pass |

So H28a and H28e were **not read**.

**What was read.**
- **H28d, W-ridge + refit:** U −5.98 [−13.47, +2.43], inconclusive; K −8.49 [−15.95, −0.09].
- **HYB221 frozen:** identical to E024 (U +1.80 [−4.21, +7.27]).

**Descriptive: one constant.** A single bias shift, fitted GT-free on train frames, gives HYB221:
- U −1.31 [−2.49, −0.19] vs HYB221 itself;
- U **+0.48 [−5.06, +5.45] vs ViT-L**, K +2.22.

**Nested cross-validation** (descriptive, train-only). RMS error against the teacher's log-scale, in lp:

| Model | Bias only | Ridge | Whitened truncated ridge |
|---|---|---|---|
| HYB221 | 2.553 | 2.533 | 2.517 |
| W-ridge | 5.481 | 4.085 | 3.838 |

**Lesson.** In the tied students, the last scale layer holds no linearly usable per-image scale information beyond a constant. The fix must come from upstream: heal the trunk, or add a small scale decoder fed by intermediate taps or the CLS token.

### 19.7 Which head re-fit helps, and which hurts (E029, descriptive)

We split R1's head re-fit into a scale-only part and a dense-only part. Each number is the change vs that model's own frozen heads, U, lp.

| Model | All heads | Scale only | Dense only |
|---|---|---|---|
| Tied T0 | +4.56 [1.59, 6.93] | −0.23 [−1.95, 1.19] | +4.19 [1.95, 6.18] |
| Width b2 | −3.78 [−5.60, −1.61] | −2.86 [−4.97, −0.72] | −0.73 [−2.21, 0.80] |
| W-ridge | −3.15 [−11.65, 6.26] | −7.59 [−15.59, 0.57] | −2.97 [−6.27, 0.48] |

**Reading.** For the tied model, the dense-head re-fit is what hurts U. For the width models, the gain comes from the scale head.

### 19.8 Does HYB221 survive saving to disk? (diagnostic, overnight OpenCode run)

- A factorized HYB221 package was saved and reloaded in a fresh process.
- Shared weights stayed shared, and probe outputs were bit-identical.
- **247,439,912 parameters** including the teacher neck and heads, under the 248,176,158 cap. Trunk: 220,907,008.
- On disk: 0.99 GB in fp32.
- No accuracy, speed or CUDA claim.

**Warning.** The existing tied-heal export path writes shared weights out as dense copies. That would break the cap. Any healed export must fold the adapters into existing matrices and keep tied weights shared.

### 19.9 What would count as parity (Amendment 29)

- **"Within noise" is not parity.** HYB221's U upper bound is +7.3 lp.
- **Sample size.** A parity claim at a +3 lp margin needs about 220+ independent scene groups (planning estimate).
- **Per-family guardrail.** Each family must be under +8 lp. **HYB221 currently fails this on ARKitScenes: +13.5 lp in U.**

**From the other team's notes** (their snapshot, PROJECT_CONTEXT/FOR_VO_DEPTH.md):
- The benchmark feeding protocol (cropped or whole photo, token count) moves leads by many points. Freeze it before any comparison.
- Their own 25%-smaller MoGe-2 ViT-L attempts (layer cuts, low-rank, looping, width pruning with light retraining) did not beat the official ViT-B on public benchmarks.

Our closed-form HYB221 does beat ViT-B on our dev cohort (U −11.9 [−20.2, −4.6], E024). That is a different cohort and protocol, so it must be confirmed on public benchmarks under a frozen feeding protocol.

### 19.10 The GPU recipe (plan, not yet tested as a whole)

1. **Start from HYB221's closed form** (−25.03% parameters).
2. **Add a one-constant scale shift**, fitted GT-free on train frames. It is cheap, adds no parameters and is worth about 1.3 lp.
3. **Heal against the teacher's head outputs, with SEPARATE learning rates:**

| What is trained | Learning rate |
|---|---|
| Closed-form tie factors | step-matched: 4e-6, or per matrix lr / sqrt(R_m) |
| Fresh zero-init adapters, biases, norms | 2e-5 |
| Full pretrained matrices | never fine-tune them directly |

4. **Fix per-image scale upstream, not in the last layer:** trunk healing, or a small scale decoder on intermediate taps. Target the ARKitScenes gap.
5. **Freeze the evaluation protocol** (feeding, tokens, masks). Read the single frozen candidate **once** on a fresh confirmation cohort of about 220+ groups, with the per-family guardrail.
6. **Next on the Mac: E030**, the heads-objective heal of HYB221 with the separate learning rates. It is being built and reviewed now.

### Status

- **HYB221 is the lead candidate** at −25.03% parameters.
- **It is not a parity claim.**
- **Open problems:** the ARKitScenes per-image scale gap, and a confirmation read.

### 19.11 E030 and E032: healing HYB221 (2026-12-26, measured)

Mac (MPS), dev_select, 104 frames, 26 groups, raw AbsRel. **U** = unknown focal. **lp** = 100 × natural-log ratio of family frame-mean AbsRel. Brackets are one-sided 95% bounds from a 10k-draw group bootstrap.

**Setup.**
- **E030 (registered, Amendment 31):** HYB221 healed against the teacher's head outputs for 250 updates on 132 train frames, with augmentation.
- **Trainable:** 27,926,016 parameters. These are the closed-form tie factors plus fresh rank-116 zero-init adapters on the frozen private and pruned matrices. One learning rate, 4e-6.
- **E032 (registered, Amendment 31 arm "E030b"):** identical, but with per-group learning rates. Fresh adapters, biases and norms at 2e-5; closed-form tie factors at 4e-6.
  - Amendment 32 renamed it because of a folder-name rule.
  - The new `--tie-lr` option has 17 tests. Review caught 27/27 injected bugs.
- **Guards:** both runs passed every admission guard. The u0 read is bit-identical to the E024 HYB221 row, and the controls are identical.
- **One stop:** E032 stopped at update 100 on the 25 GB disk cap and resumed from its checkpoint.

**Registered results.**

| Hypothesis | Comparison, U | Result, lp | Verdict |
|---|---|---|---|
| H30a | E030, u250 − u0 | +2.66 [−0.10, +5.32] | inconclusive |
| H30b | E032, u250 − u0 | +1.34 [−1.78, +4.53] | inconclusive |
| H30c | E032 u250 − E030 u250 | −1.32 [−2.76, −0.08] | **SUPPORTED** |

- **Lesson:** per-group learning rates beat a single small one.

**Levels vs ViT-L, lp** (descriptive):

| Read | U | Oracle |
|---|---|---|
| HYB221 u0 | +1.80 | +4.75 |
| E030 u250 | +4.45 [−0.91, +8.99] | +5.06 |
| E032 u250 | +3.13 [−1.73, +7.41] | +4.74 |

Both healed models still beat ViT-B. For E030 u250 vs ViT-B, U is −9.24 [−17.44, −2.05].

**Per family, U vs ViT-L, lp:**

| Read | ARKitScenes | Argoverse2 | Taskonomy |
|---|---|---|---|
| u0 | +13.5 | −7.5 | −0.7 |
| E030 u250 | +11.4 | −0.5 | +2.5 |
| E032 u250 | +10.7 | −0.2 | −1.2 |

**The paradox: closer to the teacher, but not better against ground truth.**
- Every ground-truth-free distance to the teacher on the dev frames moved **closer** with healing.

| E032, u250 − u0 | Change |
|---|---|
| Focal, \|Δφ\| | −3.40 [−3.91, −2.81] |
| Depth level, \|mSL\| | −2.38 |
| rms | −1.73 |
| Scale, \|Δℓ\| | −0.24 |

- E030 is similar. E032 ends slightly closer than E030.
- Yet the error against ground truth did not improve.
- **Why:** at u0, HYB221 beat the teacher on Argoverse2 (−7.5). It did so through a depth-level offset that happened to cancel the teacher's own error there.
- Healing pulled the student onto the teacher and removed that lucky offset. Argoverse2 went to about 0.
- **Lesson:** distillation converges toward the teacher, so its ceiling is parity, not better.
- A closed-form model that beats the teacher on one family can lose that edge when healed.
- Judge healing by both the ground-truth-free distance to the teacher and the ground-truth error, per family.

**ARKitScenes is mostly one photo** (descriptive; the frame was chosen after seeing the outcome, so diagnostic only).
- In frame 7c6a12bd the teacher itself fails: AbsRel 0.49, against an ARKitScenes mean of 0.078. ViT-B is 0.43 and HYB221 is 0.69.
- The score is a ratio of frame-mean errors. So that one frame gives about 6 lp of the ARKitScenes gap.

| ARKitScenes without that frame, U | lp vs ViT-L |
|---|---|
| u0 | +7.6 |
| E030 u250 | +5.0 |
| E032 u250 | +3.7 |
| ViT-B | +27.3 |

- **A separate records analysis:** HYB221's per-image scale error has the same spread on train and dev (RMS 2.48 lp both).
- So this is a heavy tail, not a train/dev shift.
- No ground-truth-free signal predicted the bad frames.
- **For the confirmation protocol:** the per-family guardrail needs many more groups per family.
- Report a robust companion statistic beside the frame-mean ratio: the group-median of per-image log ratios. Register it before reading.

**Size.** The healed exports of both runs count **247,439,912 parameters** with the teacher's neck and heads (backbone 220,907,008). This is under the 248,176,158 cap. The export bytes match the evaluated model.

**What this changes in the GPU recipe.**
- Keep HYB221's closed form as the starting point.
- Use per-group learning rates for any heal.
- Heal on far more, and more varied, unlabeled images than 132. The Mac heal moves the student toward the teacher, but 132 frames cannot fix rare per-image scale failures.
- Judge on a fresh cohort of many groups, with a robust per-family check.
- Healing on the Mac did not show a ground-truth gain, so it is not yet proven to help.

### Status (updated 2026-12-26, after E030 and E032)

- **HYB221 closed form is still the lead** (−25.03% parameters).
- **Healing makes it more teacher-like** but has not shown a ground-truth gain at Mac scale.
- **The next real test** is a fresh, larger cohort.

### 19.12 E033: HYB221 on fresh scene groups (2026-12-26)

**What ran.** One pre-registered read (Amendment 33), done once. Subjects: HYB221's frozen tensor package (247,439,912 parameters), MoGe-2 ViT-L and ViT-B.
- **Cohort:** 91 never-read scene groups, ARKitScenes 51 × 2 frames and Argoverse2 40 × 1 frame. They cost 402.6 MB of the download budget, leaving 71.5 MB.
- **Protocol:** Mac MPS fp32, 1,200 tokens, common mask, U = unknown focal, lp = 100·ln.
- **Excluded:** Taskonomy, because a building costs 45–260 MB to fetch.
- **Check:** before the read, the package reproduced the old dev result for HYB221 exactly.

| Test (S = HYB221, L = ViT-L) | lp | Verdict |
|---|---|---|
| Two-family U raw, S − L | **+0.18** [−3.90, +4.03] | inconclusive at the +3 margin |
| ARKitScenes | +13.30 [+6.82, +19.36] | fails the +8 guardrail |
| Argoverse2 | −12.94 [−17.88, −8.07] | the advantage is real |
| Robust companion (median of per-group log ratios) | −4.79 [−8.59, +0.06] | disagrees with the primary; the primary decides |
| K raw (focal given), S − L | +6.59 [+2.91, +10.38] | worse |
| U oracle (shape only), S − L | +3.87 [+2.57, +5.22] | worse |
| U raw, S − ViT-B | −19.21 [−25.35, −13.45] | clearly better |

All three registered predictions held.

**The near-parity is two errors cancelling, and both replicate.**
- **Argoverse2.** The MoGe-2 teacher under-estimates the focal length by about 11 %. ViT-L and ViT-B both have a mean log focal error of −0.111. HYB221's error is −0.015, so its depth level is closer to right.
  - With the focal given (K), Argoverse2 is level (−1.0). The whole outdoor gain comes from the focal estimate.
  - This is a teacher defect that HYB221 happens not to share. It is not luck on a few frames: 40 fresh groups show it.
- **ARKitScenes.** HYB221 is worse even with the focal given (K +14.2) and in shape (oracle +6.5).
  - Removing the teacher's 3 worst frames (post hoc) still leaves +11.45.
  - **Correction to 19.11:** the indoor gap is broad, not "mostly one photo". The dev median per-group ratio was already +18.1.

**What this changes in the GPU recipe.**
1. **Pure distillation inherits the teacher's outdoor focal bias.** E030 showed this: healing toward the teacher erased the Argoverse2 advantage. So the heal objective needs a ground-truth metric term for focal and scale on data with known intrinsics. The teacher should teach shape only.
2. **Indoor needs per-image scale and shape.** First item: the scale head and shift, which Amendment 28 already identified as HYB221's main lever (dev +1.80 → −2.74 with the teacher's scale). Second: a heal with per-group learning rates (E032) on many varied indoor images, for shape.
3. **A powered parity read needs about 310 groups across three families.** This is the optimal allocation from E033's variances (ARKitScenes 133, Argoverse2 92, Taskonomy 85). dev-estimate has 34, so the owner must rule on a cohort. Plan: `DepthModelMax_Research/campaigns/v5_macos_20261216/GPU_CONFIRMATION.md`.

**Status.**
- HYB221 closed form is a 25 %-smaller model that matches ViT-L on average over these two families.
- It is better outdoors because the teacher mis-estimates the focal there.
- It is worse indoors.
- It beats ViT-B everywhere.
- It is not yet a parity claim: the interval is too wide and Taskonomy is missing.

### 19.13 E034: HYB221 on 366 already-evaluated scene groups (2026-12-26)

**What ran.** One pre-registered, read-once parity test (Amendment 34, with addenda 34.1 and 34.2) on the Mac. The owner raised the download cap to 7.6 GB for it.
- **Subjects:** the frozen HYB221 package (247,439,912 parameters), MoGe-2 ViT-L and ViT-B.
- **Groups:** 366 vod1 train groups that earlier sessions had already looked at: ARKitScenes 216 × 2 frames (431 frames; one group yielded 1 frame) and Argoverse2 150 × 1.
- **Excluded:** every group that built or selected HYB221, the E033 groups, and the V6-locked groups.
- **Overlap:** 147 frames are the identical frames S6/S7 used. This was disclosed beforehand.
- **Protocol:** MPS fp32, 1,200 tokens, common mask, lp = 100·ln.
- **Run:** downloads 1.63 GB; read in 22 minutes; all gates passed.
- **Check:** I recomputed every point exactly from per-image results, and my own bootstrap reproduced the bounds to within 0.05 lp.

| Test (S = HYB221, L = ViT-L) | lp | Verdict (prediction) |
|---|---|---|
| Two-family U raw | **+1.85** [−1.20, +4.82] | inconclusive (≈ 50/50 supported) |
| ARKitScenes U | +9.48 [+5.27, +13.70] | fails the +8 guardrail (fail) |
| Argoverse2 U | −5.78 [−10.06, −1.48] | advantage supported (supported) |
| Robust median companion | −0.15 [−3.96, +2.77] | would pass; disagrees; the primary decides |
| K raw (focal given) | +4.81 [+2.41, +7.21] | inconclusive (predicted refuted: missed) |
| U oracle (shape only) | +4.60 [+3.47, +5.76] | descriptive |
| U raw, S − ViT-B | −15.88 [−19.55, −12.21] | descriptive |

**No parity claim.** That was the registered expected outcome. Pooling E033 and E034 (descriptive): +1.24 lp two-family, SE 1.46, upper bound ≈ +3.6.

**What replicated across both cohorts (457 groups).**
1. **The outdoor "advantage" is the teacher's focal error, not HYB221 being better.**
   - ViT-L's mean log focal error on Argoverse2 is −0.098 (E033: −0.111), so it under-estimates focal by about 9–10 %. HYB221's is −0.008 (E033: −0.015).
   - With the focal given (K), Argoverse2 is +1.8 (E033: −1.0), so the advantage disappears.
2. **Indoors, HYB221 loses shape.** The oracle (scale-free) gap on ARKitScenes is +7.1 lp (E033: ≈ +6.6). That part is stable.
   - The raw gap is +9.5 (E033: +13.3), so per-image scale adds a variable 2–7 lp on top.
   - **Correction to 19.12:** the first GPU item is indoor **shape**, then scale. "Per-image scale" alone was the wrong lead.
3. **HYB221 is worse in shape everywhere** (two-family oracle +4.6). Its raw U average looks near-par only because the teacher's outdoor focal bias offsets that.

**Planning lesson.** E033's per-group spreads were underestimates: ARKitScenes 27 vs 37 lp, Argoverse2 19 vs 32.
- So a read planned for SE 1.21 delivered SE 1.83.
- At E034's spreads, a two-family parity test at the +3 margin needs about **820 groups** (442 + 378).
- The evaluated pool left after E034 (179 + 218) cannot supply that. A powered parity test needs a GPU-scale cohort or a new source.

**For the GPU recipe.**
1. Heal for **indoor shape**: distil relative depth on many varied indoor images.
2. Add a ground-truth focal/scale term on data with known intrinsics, so the student does not copy the teacher's outdoor focal bias.
3. Then the scale head.
Judge with the K and oracle readouts as well as U, because U can hide a shape loss behind a focal bias.

**Status.** HYB221 closed form is 25 % smaller and beats ViT-B by about 16 lp. Against ViT-L it is near par on average in the deployment readout, with no demonstrated non-inferiority. It is measurably worse in shape, mostly indoors. The plan is in `DepthModelMax_Research/campaigns/v5_macos_20261216/GPU_CONFIRMATION.md`.

## Round 20 (2026-12-26/27): re-budgeting HYB221 and refitting it in order (VOD-E035)

**Idea.** HYB221 (247,439,912 parameters, 25 % smaller than ViT-L) is worse than ViT-L in depth shape, mostly indoors. Two construction causes were suspected: the parameter budget treats every compressed layer as equally important, and each layer was fitted as if the layers before it were exact.

**What was built, both closed-form, parameter count unchanged.**
- W: re-budget the low-rank sizes, weighting each component by how much it moves the depth shape when swapped into ViT-L.
- A: refit, in order from block 5 to block 18, the private output layer of each shared MLP against the errors coming from earlier blocks.
- P: W then A (registered primary).

**Gate (132 train frames, no ground truth).** P cut the shape disagreement with ViT-L (variance) by 24 % and A passed too; W alone failed.

**Result on the 104 development photos** (AbsRel, lower is better; equal weight per dataset):

| Model | focal unknown | focal known | shape only (oracle scale) |
|---|---|---|---|
| ViT-L | 0.1023 | 0.0863 | 0.0636 |
| ViT-B | 0.1148 | 0.1045 | 0.0699 |
| HYB221 (H0) | 0.1020 | 0.0870 | 0.0656 |
| P | 0.1067 | 0.0880 | 0.0675 |
| A | 0.1063 | 0.0891 | 0.0665 |
| W | 0.1021 | 0.0866 | 0.0660 |

- Primary test, shape, P vs H0: +2.49 lp [-0.01, +4.99] (positive = worse): inconclusive. Held-out train folds: -0.32 [-2.77, +1.96].
- P is closer to ViT-L than H0 on the same photos (shape variance -21 %, focal rms 6.69 to 2.04 lp) and no more accurate against ground truth.
- **HYB221 stays the lead.** Training these variants longer is not indicated: they are no better a start than HYB221 on anything measured against ground truth.

**Lesson (hypothesis from one exposed split).** Below this level of disagreement, "closer to ViT-L" stops meaning "closer to the truth". Part of HYB221's difference from ViT-L offsets ViT-L's own errors (outdoor focal bias). Further gains should be trained and selected with ground-truth terms.

### 20.2 Training four times longer (VOD-E036, width-pruned model)

The width-pruned model (ViT-L with every block's MLP narrowed; 247,548,224 as deployed) was trained to copy ViT-L for 1000 updates instead of 250.

| Updates | focal unknown | focal known | shape only |
|---|---|---|---|
| 0 | 0.1138 | 0.1025 | 0.0674 |
| 250 | 0.1149 | 0.0932 | 0.0672 |
| 500 | 0.1124 | 0.0917 | 0.0673 |
| 1000 | 0.1123 | 0.0920 | 0.0664 |
| ViT-L | 0.1023 | 0.0863 | 0.0636 |
| HYB221, untrained | 0.1020 | 0.0870 | 0.0656 |

- From 250 to 1000: focal unknown -2.6 % (supported, marginal), focal known -0.8 % (noise), shape -1.8 %.
- After 500 updates only shape still moves.
- It ends about 10 % behind ViT-L and about 9 % behind HYB221 with focal unknown.

**Conclusion.** Longer training is real but small here. It does not close the gap for the width-pruned model.

### 20.3 Teaching HYB221 the real focal length and distance (VOD-E037, 2026-12-27)

**Idea.** HYB221 should learn depth shape from ViT-L, but focal length and overall distance from real measurements, so it does not copy ViT-L's outdoor focal error.

**What was run.** HYB221 (247,439,912 parameters) trained for 500 updates on 132 photos. Each target was ViT-L's output with its focal length and overall distance replaced by the measured ones. The neck and output heads stayed frozen.

**Result on the 104 development photos** (AbsRel, lower is better; equal weight per dataset):

| Model | focal unknown | focal known | shape only (oracle scale) |
|---|---|---|---|
| ViT-L | 0.1023 | 0.0863 | 0.0636 |
| ViT-B | 0.1148 | 0.1045 | 0.0699 |
| HYB221, untrained | 0.1020 | 0.0870 | 0.0656 |
| trained, 250 updates | 0.1169 | 0.0920 | 0.0666 |
| trained, 500 updates | 0.1274 | 0.0972 | 0.0671 |

- Against HYB221, focal unknown: **23 % worse** (+20.4 lp [+14.1, +26.5]). Refuted, and the opposite of the prediction.
- Against ViT-L: 25 % worse (focal unknown), 11 % worse (known), 8 % worse (shape).
- Error grew from 250 to 500 updates, so longer training is not indicated.

**Why (partly supported, not isolated by experiment).**
- The correction was ViT-L's error, but HYB221's error differs. Before training, its focal length on Argoverse2 and Taskonomy was already close to right. On ARKitScenes it was already slightly too long, more than ViT-L's, so a positive correction pushed the wrong way.
- ViT-L's errors were measured on random crops, and evaluation uses whole photos. Cropping made the needed correction larger on Argoverse2 and reversed its sign on ARKitScenes; on Taskonomy it mattered little.
- The trained model ended further above ViT-L than the average correction (focal +0.075 / +0.154 / +0.053 against corrections of +0.034 / +0.139 / +0.034 on ARKitScenes / Argoverse2 / Taskonomy). From its own start, its focal moved less than the correction on Argoverse2 and Taskonomy. Unexplained.

**For the GPU recipe.** Supervise the student directly against measured depth and intrinsics, check focal bias on whole photos and on crops before choosing the augmentation, and keep ViT-L as the teacher of shape only. These are design points to test, not results.

**Mac training on these 132 photos is finished.** HYB221 was healed on them three times (E030, E032, E037) and never beat the untrained model. The width-pruned model (E036) did not reach it either.

## Round 21 (2026-12-27): training on real depth, built for the GPU machine (VOD-E038)

**What it is.** HYB221 (247,439,912 parameters) trained on photos with measured depth from ARKitScenes, Argoverse2 and Taskonomy, with a set of photos it never sees kept for the verdict. Two versions run side by side:

| Version | What it learns from |
|---|---|
| S | measured depth and camera only |
| SD | the same, plus ViT-L's depth shape |

**Status.** Code written and tested on the Mac; **nothing trained yet**, so there is no result to report. CUDA and Linux behaviour is untested until the first start.

**What it would show.** Whether more real data improves HYB221 at all, and whether ViT-L as a shape teacher helps over measured depth alone. It cannot show parity: MoGe-2 was trained on these datasets.

**Guesses before the run:** SD beats untrained HYB221 (65 %, about 3 % better); S beats it (45 %, about 1.5 %); SD beats S (60 %).

## Round 22 (2026-12-27): a JEPA test with a trained model (plan; nothing built or run)

**Why again.** JEPA (predict the features of a hidden or later view, not its pixels) was tried once, in the research_autonomy track (K3, K22): V-JEPA 2, frozen, small heads, the photo repeated 16 times. Both tests were unreadable. V-JEPA 2.1 has since appeared. It takes a single photo directly, and its paper reports a large gain for dense tasks. So the old test says little about JEPA.

| Frozen linear probe on NYUv2, RMSE (their paper, not ours; lower is better) | |
|---|---|
| V-JEPA 2, ViT-g | 0.642 |
| DINOv2 (size not named) | 0.372 |
| V-JEPA 2.1, ViT-g / ViT-G | 0.350 / 0.307 |
| DINOv3, 7B | 0.309 |

Two questions, kept apart.

### Q1. Is a JEPA encoder a better start than a DINO encoder, once both are fine-tuned?

| Arm | Encoder (all with the same new DPT-style decoder) | Role |
|---|---|---|
| T-D2 | DINOv2 ViT-L/14 | control |
| T-VJ | V-JEPA 2.1 ViT-L/16, image tokenizer | the JEPA arm |
| T-B | DINOv2 ViT-B/14 | positive control: must come out worse than T-D2 |
| T-D3 (optional) | DINOv3 ViT-L/16 | strongest rival; needs the owner to accept its licence |

- One photo in, no camera, log metric depth out. 1,024 tokens in every arm (so V-JEPA gets more pixels: 16 vs 14 px patches).
- Loss: mean |ln predicted - ln true| over valid pixels, plus a gradient term in ln depth. Not scale-invariant.
- Same data order, steps and effective batch 8. Each pretrained encoder gets the same 3-value encoder-rate sweep (around 5e-6) on dev; decoder 5e-5.
- Two seeds for T-D2 and T-VJ.
- It compares released checkpoints. It can say which to start from, not why.

### Q2. The concept: can JEPA learn metres from camera motion?

**Idea.** Give a predictor the features of photo 1, the camera rays of both photos and the motion between them **in metres**. It must predict the features of photo 2. To do that it has to know how far things are.

**Why it can carry metres.** u1 = pixel in photo 1 (homogeneous), Z = its depth along the axis (m), K1, K2 = camera matrices, R, t = rotation and translation (m) with X2 = R X1 + t, pi = divide by the third component:

    u2 = pi( K2 ( R K1^-1 u1 + t / Z ) )

- Depth enters only through t / Z. So rotation alone (t = 0) teaches nothing about depth, and zooms or crops of one photo teach nothing either.
- t known only up to scale gives Z only up to scale. t in metres gives Z in metres.
- The rays are needed: for sideways motion only f * t / Z shows in the picture (f = focal length in pixels).
- Example, f = 500, sideways t = 0.5 m: a point at 5 m moves 50 px, at 10 m 25 px (3.1 vs 1.6 patches of 16 px).
- Example, forward motion, point 200 px from the centre at 20 m: t = 1 m moves it 10.5 px (under one patch), t = 5 m moves it 66.7 px. Pairs need enough motion.

At test time the model sees one photo. No pose, no predictor.

**Loss.** L = L_depth (labelled photos) + w * (1/N) sum over i = 1..N of |p_i - stopgrad(y_i)|_1, where p_i = predicted features of patch i of photo 2, y_i = the features of patch i from a slow (EMA) copy of the encoder. The depth loss anchors the encoder; still stop if the target features' variance or effective rank halves.

| Arm | Extra signal from the pose pairs (no depth labels used) | What it isolates |
|---|---|---|
| P0 | none | control |
| P1 | JEPA, t in metres | the idea |
| P2 | JEPA, t reduced to its direction | P1 minus P2 = what the metres add |
| P3 | JEPA on hidden patches of one photo, no motion | what any JEPA term adds |
| P4 | photometric reprojection with t in metres | the classical rival |

- Depth labels for only about 10 % of the training places; pairs from all of them. One more P0 with all labels, as a reference. The weight w gets the same 3-value dev sweep in P1-P4.
- **Prior work, so the bar is P4, not P0:** metric scale from posed or speed-tagged video is known ([PackNet-SfM](https://arxiv.org/abs/1905.02693), velocity supervision); [CroCo](https://arxiv.org/abs/2210.10716) pretrains by completing one view from another; [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) conditions a predictor on actions; [JEPADepth](https://arxiv.org/abs/2607.26600) and [DepState-JEPA](https://arxiv.org/abs/2610.29246) combine JEPA and depth (seen in search summaries only). A quick search found no metre-conditioned JEPA for single-photo depth. **Novelty unknown.**

### Data and splits
- ARKitScenes, Argoverse2, Taskonomy, with the readers and firewall in research_reset/hyb_gpu and prep.
- Never touch the VOD-E038 holdout, in training or testing.
- Own dev split (all choices) and own test split, by place, read once. At least 200 test places.
- Pose pairs: Argoverse2 ego poses are already read. ARKit trajectories and Taskonomy camera poses need new reader code (to verify that the files hold what is expected).
- Pairs are picked by translation and rotation size, never by true depth.

### Gates, in order (stop at the first failure)
1. **Geometry:** warp photo 1 into photo 2 with true depth and pose. The error must rise clearly with a wrong pose. This checks units and pose direction.
2. **Models:** weights load; V-JEPA 2.1 runs a single image through its 2D patch path; bf16 gradients are finite.
3. **Overfit:** every arm fits 16 photos.
4. **Timing:** 200 steps fix the step count (start from 20,000). No duration is claimed before this.
5. **Action is used (before any long P run):** after 2,000 steps, the true motion must beat shuffled motion, doubled t, and copying photo 1's features.

### Reading the result
- Score: AbsRel per photo, mean per dataset; ln of (arm / control) averaged over the three datasets; 95 % one-sided bounds by resampling places. Also report the oracle-scale score (diagnostic: shape only).
- **Not read** if T-B is not clearly worse than T-D2, or the two seeds of one arm differ by more than the gap being claimed.
- Q1 supported: upper bound below 0 and at least 3 % better. Refuted: lower bound above 0. Otherwise inconclusive.
- Q2 supported: P1 beats **both** P0 and P2. Worth pursuing as a method only if it also beats P4. P1 = P2 means the metres did nothing.
- Three datasets only, so no claim about other kinds of scenes.

### Order and cost
1. Gates 1-4, then Q1 (5 long runs, 6 short ones).
2. Q2 on the Q1 winner, or DINOv2 if Q1 is not read (6 long runs, short weight sweeps).
- It needs the same 2x RTX 3090 as VOD-E038. One of them has to wait.
- V-JEPA 2.1's repository is MIT; no licence is stated for its weights.
- Code goes to research_reset/jepa_gpu/ with the same one-command, detached, resumable launcher as hyb_gpu.

**Guesses before any run:** T-VJ beats T-D2 (30 %); P1 beats P2 (40 %); P1 beats P4 (20 %).

Sources for the table: [V-JEPA 2.1](https://arxiv.org/abs/2603.14482), [code and checkpoints](https://github.com/facebookresearch/vjepa2).

## Round 23 (2026-12-28 to 2027-01-01): the level field against MoGe-2 and Depth Pro copies (written 23:48 on 2027-01-01)
Records: `DepthModelMax_Research/campaigns/overnight_20261229/` (`FINAL_REPORT.md` first; rules in `PREREG.md`, results in `ANALYSIS.md`). Protocol for every number below: development photos (30 real rooms, 5 rendered scenes, counted equally), camera guessed, last weights, 8,000 steps at batch 8, three paired seeds unless said; the "copy" is our reconstruction of MoGe-2 trained on the same photos. One paragraph per approach.

**Our ViT-S design (`detail12_moge5_blur`, 22.94 M parameters, 88.85 GFLOP).** DINOv2-S with four taps, a Depth Pro-style decoder 64 wide, convex upsampling, a photo skip, one log-depth channel and a regressed camera that multiplies into metric depth. Raw AbsRel 0.1936, shape 0.1021, scale error 0.1397. Against the MoGe-2 ViT-S copy (35.10 M, 351 GFLOP; raw 0.2097): raw −0.0161 [−0.0327, −0.0007], shape +0.0030 (the copy 3 % ahead), scale −0.0286 (ours 17 % better); registered word "matches", not "beats". Not a failure; worth training longer only after the shape gap is explained.

**Our ViT-B design (`detail12_moge5_blur_vitb`, 87.76 M, 269.5 GFLOP).** Same layout on DINOv2-B. Raw 0.1777, shape 0.0870, scale error 0.1351. Against the ViT-B copy (104.74 M, 541.3 GFLOP; raw 0.1893): raw −0.0116 [−0.0262, +0.0017], shape +0.0049 (copy 5.9 % ahead), scale −0.0223 [−0.0358, −0.0103]; "matches". 84 % of the parameters, 50 % of the compute, 71 % of the training time. The best candidate for a full-scale efficiency trial; the risk is that the copy's shape lead grew from 3 % to 6 % with encoder size.

**MoGe-2 copy (`moge_s_blur`, `moge_b_blur`).** Our reconstruction with upstream loss sets, point-map output, class-token scale head and focal recovered from its own points. The reference in every comparison above; also run with MoGe-2's finest patch loss restored (three seeds): raw mean +0.0016, shape and scale unchanged, so the loss that was missing did not matter at this size.

**Depth Pro scaled copies (`depthpro_s`, 24–68 M).** Three DINOv2 ViTs shrunk to 64 tokens per crop against 576 officially. Shape 45–50 % worse than the MoGe-2 copy even with the true camera; the focal estimate adds a secondary cost only. Failed to match; no copy near 75 % of the official 951,991,330 parameters was trained. Not worth training longer until the token grid is repaired (audit test 3 was not run).

**Blurred training passes.** Photos are blurred during training so that sharpness does not leak into the size. Seed 0: NYU guessed-camera error 0.234 to 0.149, our development raw 0.1967 to 0.1977, shape 0.1086 to 0.1060. Adopted; it is in every run after it. Without the focal multiplied into the depth (the same idea wired differently) shape was 3.2 % worse: rejected.

**More rendered rooms (113 to 267).** Rendered shape −8.1 %, nothing on real rooms, raw +1.3 %. Adopted. **More real rooms (the larger list, 783 rooms):** ours seed 0 ARKit shape 0.0903 (0.0877 needed), the copy the same tendency; not adopted. **Twice the steps:** shape −5 to −7 % for twice the hours, raw unchanged; under the registered −8 % bar. **Faster encoder learning rate (3e-5):** raw 0.2052 against 0.1911, clearly worse.

**Finer supervision and teaching on our ViT-S.** MoGe-2's finest patch loss, distillation from our ViT-B, and 1,600 image tokens each failed their screen (shape +2.7 % and +3 % where −3 to −4 % was needed). Failed; not worth training longer.

**Position encodings and attention variants (brief C).** Six camera-aware or 2D position-encoding arms and two attention arms; only 2D ALiBi and talking-heads attention passed a seed-0 screen and both failed three-seed verification (paired raw +0.0005 and −0.0002 with two of three pairs positive for talking-heads). Failed; nothing retained.

**A second high-resolution encoder (brief B: tiles, shared weights, whole-photo linear attention).** Shape moved by under 2 % in all three arms at +21 to +39 % training time; none reached the registered bar. Failed; the linear-attention copy of the softmax ViT-S drifted from it block by block (per-block error 0.02 to 0.27), so the conversion is also a risk.

**Where the scale advantage comes from (stages 20, 24, 25, 26).** A new scale head on the copy's frozen trunk, our head and loss on it, and the copy's own scale term at ten times weight each left the copy's scale error at 0.161–0.173 against ours 0.137; with the trunks frozen the shape is identical in all four decoder-trunk cells, and only our decoder on our trunk reaches our scale error. The advantage needs our trunk and our decoder together, and the copy's decoder loses 0.019 to recovering the focal from its own points under a guessed camera against 0.002 for ours. Open hypotheses, untested: our loss acting on the whole tokens; an L1-like term acting on every pixel's depth.
