# Previous research review (V1 → V7), reconstructed from the repository

Status labels: **[V]** verified in this session against a primary project file (path given); **[R]** reported in a project report and not re-derived here; **[H]** hypothesis or interpretation; **[I]** incomplete experiment.

All historical artefacts were read only. The V6/V7 evidence archive (`DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz`, 1,732 files) was extracted into campaign scratch for reading (extraction deleted at session close; the archive itself is unchanged).

## 1. Where the evidence lives

| Generation | Code | Evidence |
|---|---|---|
| Original "Max" model (V1) | `depthModel/`, `depthModelMax/model.py`, `train.py` | `depthModelMax/README.md`, `reports/nyu-*` |
| V2 | `depthModelMax/v2/` | `depthModelMax/v2/README*.md`, `DepthModelMax_Research/cloud/source/` |
| V3 | `depthModelMax/v3/` | `DepthModelMax_Research/benchmarks/raw/_v3`, `v3_*` |
| V4 (A1) | `depthModelMax/v4/` | `DepthModelMax_Research/models/v4_a1/`, `paper/analysis/FINDINGS.md` |
| V5 | `depthModelMax/v5/` | `reports/v5_recovery/`, `reports/v5_followup_closeout/`, `models/v5_continuation/`, `campaigns/v5_macos_20261216/` |
| V6 | `depthModelMax/v6/` (commits f78008a…3f57a57) | archive: `campaigns/v6_development_20261216/*` (development, generalisation, physical evidence, representation learning, multi-view supervision reports; strategic and theory reviews; pre-registrations) |
| V7 | never implemented | archive: `v7_proposal/V7_ARCHITECTURE_PROPOSAL.md` |

Git: HEAD `3f57a57`; one pre-existing uncommitted test addition in `depthModelMax/v6/mv/tests/test_av2_eth3d.py` (not touched). `DepthModelMax_Research/` is untracked by design.

## 2. Reconstructed history

### 2.1 Original distance-conditioned "probability" architecture (V1 → V2)
- V1 (206 M parameters, YOLO-teacher labels, 128×128) predicts per-pixel *responses* to a set of query distances q and recovers depth by a curve fit (`probabilitiesToDepth`). The README states that the "probability maps" are **not calibrated probabilities** — they are compatibility scores S(q, x) ≈ min(q/z, z/q). **[V]** `depthModelMax/README.md`.
- V2 moves the same distance-conditioned ratio responses onto a pretrained backbone (RayQuery / SpatialQuery / GeoSpatialQuery), trained on NYU + DIODE. Modest gains; DIODE-outdoor AbsRel near 0.5. **[R]** `V5_RECONNAISSANCE.md` §9.

### 2.2 Subsequent revisions
- V3 drops the ratio representation: direct log-depth transformer with scale and geometry branches; DirectDepth best on internal validation (0.2305 geometric mean). **[R]**
- V4 adopts a foundation model: frozen **MoGe-2 ViT-B** student + zero-initialised bounded correction heads distilled from a MoGe-3 teacher cache; the selected candidate **A1** is a 106 k-parameter global log-scale calibrator. **[V]** `paper/analysis/FINDINGS.md`.
- V5 builds a decomposed "GPSD" head on MoGe-2 **ViT-L** (centred/gated local corrections, anchors, LoRA, decoder adaptation). **[V]**
- V6 treats foundations as frozen feature/prediction sources (MoGe-2 ViT-B/ViT-L, FoundationGeo-1.1, Depth Pro 2) and studies learned scale heads, robustness objectives, camera and physical evidence, representation learning and multi-view supervision. **[V]**
- V7 (design only) proposes view-invariant physical quantity fields plus a metric reconciliation layer. Its own CPU analysis found explicit object "rulers" noisier than the implicit scale. **[V]** `v7_proposal/V7_ARCHITECTURE_PROPOSAL.md` §1.

### 2.3 Foundation-model integration
MoGe-2 is loaded through pinned, source-only third-party copies (`campaigns/v5_macos_20261216/third_party/moge_pinned`), checkpoints are SHA-256 verified and loaded weight-only. This session reproduced the V5 macOS D001 numbers on the same 200-image cohort to within a median per-image |ΔAbsRel| of 0.0007–0.0009 (composite unknown-K AbsRel 0.1184 vs 0.1186 for ViT-L; 0.0997 vs 0.1000 known-K) **[V, new measurement E001]**.

### 2.4 Learned metric-scale correction experiments
| Study | Result in distribution | Result on held-out family/domain | Status |
|---|---|---|---|
| V4-A1 (frozen ViT-B + 106 k head) | KITTI −32.7 % [−36.2, −28.8] vs ViT-B | ETH3D **+115 %**, DDAD +5.7 % | **[V]** FINDINGS.md |
| V5 original (17 trained entries) | winner raw +12.1 % (worse) | reserved iBims-1 + ETH3D **+58.2 %**; 17/17 entries worse than their init | **[V]** strategic review §2.1 |
| V5 follow-up decoder (12.9 M weights, 80 GPU-h) | confirmation −4.4 % (2 groups/domain) | KITTI **+30.5 %** [+25.4, +35.7]; scale underestimation deepened 0.908 → 0.864 | **[V]** FINDINGS.md |
| V6 S1 MLP scale heads (frozen ViT-B/L/FG) | −22.8 / −18.6 / −10.1 % (metric-averaged seeds; reported −23.9/−19.5/−11.1 % were a 3-seed prediction ensemble) | leave-one-domain-out mixed (4/6, 1/6, 2/6 units improve) | **[V]** V6_GENERALIZATION_REPORT §B |
| V6 S2 ERM/DRO/robust heads | camera-numbers-only head −15.4 % in-dist | zero-shot ARKitScenes **+55/+64/+41 %**; LOFO **+11/+17/+19 %**; best nested-α −4.2/+1.0/+4.9 % = training constant | **[V]** |
| V6 S4 dense metric decoder, neck adapters, LoRA, partial unfreeze, camera-aware losses | −13 % (mostly offsets) | LOFO-5 +8.3 %; family-centred variant −3.9 % = constant −3.8 %; ARKit +18…+118 % in every arm | **[V]** CURRENT_STATE (V6) |

**Verified conclusion:** across ≥ 9 mechanism classes on 3 foundations, corrections learned from 10³–10⁴ images of 2–9 domains learned dataset/camera offsets (dataset identity decodable at 0.98 balanced accuracy from pooled tokens) and did not transfer to unseen camera families. **What this does not show:** that large-scale representation learning cannot improve metric scale — that was never tested **[V, strategic review §3.2–3.3]**.

### 2.5 Oracle scale-correction experiments
- V5 macOS, 200 exposed images, ViT-L unknown-K: composite raw 0.1186 → per-image oracle scalar 0.0417 **[V]**; reproduced here: 0.1184 → 0.0414 (AbsRel-optimal scalar; E001) **[V]**.
- V6 LOFO composite (5 families): ensemble 0.0959 → scalar oracle 0.0389 **[V]**.
- Variance of the per-image oracle log-scale y\*: 3–12 % between camera families, 19–28 % between scenes, **62–80 % between views of the same scene** **[V, strategic review R1]**. ICC within ARKit visits 0.13–0.26.

### 2.6 Cross-domain generalisation failures
See §2.4. Every V6 gate (pre-registered ≥ 10 % aggregate LOFO improvement) failed for every foundation **[V]**.

### 2.7 Ensemble results
- Untrained per-pixel geometric mean of MoGe-2 ViT-L and FoundationGeo-1.1: LOFO composite **0.0959** vs ViT-L 0.1009, FG 0.1088 (U), reproduced in S2, S3, S4 **[V]**. Learned fusion adds ≤ 1.5 % in-domain **[V]**.
- ViT-L/FG per-image scale-error correlation 0.68 (U) / 0.72 (K); ensemble floor ≈ 0.82σ **[V]**.
- New in this session (historical per-image records, H001): on HAMMER the per-image log-scale errors of MoGe-2 B/L, MoGe-3 L/G, UniDepthV2-L, DA3-Metric-L and Metric3Dv2-L correlate at median 0.84–0.85 (min 0.65–0.79) **[V]**.

### 2.8 Camera calibration experiments
- Known intrinsics are worth −15.2 % to the ensemble **[V]**; 75 % of the scale-error variance persists under known K **[V]**.
- GeoCalib focal: raw use worsens AbsRel +32…+45 %; consensus gain (−6.3 %) equals a constant focal-bias control (−6.0 %) **[V]**.
- Learned camera estimators (ridge on tokens) fail leave-one-dataset-out (camera-family recognition) **[V]**.

### 2.9 External physical metric evidence
- Hand-sourced object sizes (Grounding DINO + SAM 2.1): availability of usable instances 3.7 % (Wilson upper 8.4 %) → pre-registered STOP **[V]**.
- V7 X0: explicit rulers with oracle localisation are noisier than the implicit scale (robust SD 0.083–0.127 vs 0.050–0.067) **[V]**.
- Multi-view (S5/E0): calibrated geometry validated (true AV2 poses beat perturbed on 96–98 % of pairs) but frozen foundations' cross-view consistency gave no usable per-image *absolute* scale (corr ≤ 0.21 AV2, ≤ 0.42 ETH3D). E0 consensus-label audit (ARKitScenes, 142 scenes): **INCONCLUSIVE (coverage 21 %)**, every point estimate on the failure side (+3.9 % all-view, +8.5 % LOO vs required −12 %/−8 %) **[V]**. The E0 extension and the triangulation study were interrupted and are **not results** **[I]**.

### 2.10 Locked partitions
V6 `confirm` (ARKitScenes/TUM/AV2/SUN groups) and `final` partitions were never evaluated; one locked ETH3D scene (`pipes`) was downloaded by mistake, used only for geometry-only validation, deleted and disclosed **[V]** `session5/quarantine_locked_partition/README.md`. This session did not read any locked partition.

## 3. Verification of the summary given in the prompt
| Prompt statement | Verdict |
|---|---|
| Learned correction heads improved training domains but failed on unseen families | **Confirmed** (§2.4) |
| V6 development generalisation gates failed for all foundations | **Confirmed** |
| Large oracle improvements → absolute scale is a major remaining error | **Confirmed**; refined: 62–80 % of scale variance is *within-scene, view-level*, shared across foundations |
| Camera and object-size approaches did not pass their gates | **Confirmed** |
| Fixed geometric-mean ensemble ViT-L + FoundationGeo composite AbsRel ≈ 0.0959 | **Confirmed** (LOFO composite over 5 adequately sampled families, U, raw, 2,048 cached GT pixels/view) |
| Confirmation and final partitions untouched | **Confirmed**, with the disclosed `pipes` incident |

## 4. Unresolved questions inherited
1. Is the shared view-level scale error *teacher excess* (learnable from more/better data) or *Bayes ambiguity*? Only a student trained at scale can tell **[H]**.
2. Does any architectural change, trained with an established large data mixture, reduce metric error on families unseen by *both* the base model and the modification? Never tested — every prior learned test was a small-data correction.
3. Are the frontier models' failures shared (DIMED: 79 % scale-only, shared across 12 models) because of shared data biases? **[Lit]**
4. How large is the camera/zoom sensitivity of current metric scale heads? (Answered partly in this session: E001.)

## 5. Lessons adopted for the reset
- Do not train corrections on small cohorts and judge them on generalisation: in this setting the learner finds offsets.
- Any proposed modification must be compared against an **identically trained** baseline on an established data mixture; the local 200-image screen can test feasibility and mechanisms, not generalisation.
- Keep the evaluation discipline (leave-family-out, scene-clustered bootstrap, pre-registration, locked partitions, separate protocols).
- Preserve the negative results; the untrained committee (0.0959) remains the strongest measured deployable baseline on the V6 cohort.
