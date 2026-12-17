# V5 Reconnaissance Report

Prepared 2026-12-16 for the DepthModelMax V5 research campaign. Read-only investigation. The only file created is this report. No existing file was modified, no checkpoint was deserialized, no model was initialized, nothing was downloaded, and no remote machine was contacted.

Conventions used below:

- **Confirmed** means directly shown by code, a receipt, or a recomputed value in this session.
- **Recomputed** means a value I calculated in this session from archived CSV/JSON, with the method stated.
- **Reported** means the value appears in an existing report, and I did not independently verify it.
- Protocol names follow the archive: `common` = 384 px short-side input, `native` = native input; `unknown` = camera intrinsics withheld, `known` = intrinsics supplied.

---

## 1. Executive summary

1. **V5 has not demonstrated a benefit over its pretrained backbone on any held-out real outdoor benchmark.** The selected V5 decoder (`vitl.decoder.w0411`) raises raw AbsRel on KITTI by **+30.52%** over pretrained MoGe-2 ViT-L (95% CI +25.40% to +35.68%, 652 images, 28 scene clusters). Its only gain is a **−4.39%** change on the development-style confirmation cohort, which has 36 images and 2 scene groups per domain. (`reports/v5_followup_closeout/publication/FINAL_REPORT.md`; `DepthModelMax_Research/benchmarks/raw/_v5_followup_vitl_fullwindow/sustained/vitl.decoder.w0411/result.json`.)
2. **The original V5 winner was worse than its initialization.** `G.vitl.s0.lora` raised reserved iBims-1 + ETH3D raw error by **+58.2%** (CI +31.5% to +91.2%). Its five-domain raw geometric mean is **+28.7% worse** than `A.vitl` (recomputed, Section 7). (`reports/v5_recovery/FINDINGS.md`.)
3. **The dominant failure is metric scale, not local shape.** On KITTI, the median predicted-to-reference scale ratio fell from 0.908 (pretrained) to 0.864 (decoder). Aligned AbsRel stayed at 0.0489 for both. On ETH3D the V5 winner overestimates depth by **+19.6%** (median metric bias), and V4-A1 by **+26.3%**. The sign flips across domains, so no single global scalar correction is consistent. (Reported in `FINDINGS.md`; ETH3D bias recomputed from `_v5_recovery/accuracy.csv`.)
4. **The strongest positive result in the archive is V4-A1, not V5.** A1 (a ViT-B calibration-only head) lowered KITTI raw AbsRel by **−32.7%** versus its ViT-B initialization (CI −36.2% to −28.8%). It is not a general improvement: on ETH3D it is **+115.1%** worse, and its five-domain composite is worse than ViT-B (recomputed). (`paper/analysis/FINDINGS.md`.)
5. **Selection and evaluation integrity are weaker than the documentation states.**
   - The "untouched confirmation cohort" is used for admission, ranking, and final selection across 531 candidate windows, 439 of which passed both gates (`depthModelMax/v5/followup.py::select`, `followup_window.py::shortlist`).
   - Development and confirmation scores correlate at **r = 0.91**, so the confirmation cohort is not an independent test.
   - Virtual KITTI 2 scenes in the pilot and confirmation cohorts map to KITTI drives, including drive `2011_09_26_drive_0009`, which contributes 24 images to the reserved KITTI archive (`benchmarks/consolidated/kitti_clone_exposure.csv`). Exact-RGB checks cannot detect this.
6. **Two code-level defects are confirmed.**
   - Original ViT-L training uses **2,400 tokens** (`depthModelMax/v5/train.py` L288), while the common protocol evaluates at **1,800** tokens and native at 3,600 (`worker.py` L125). The effect on results is unknown.
   - Invalid base depths for some pixels come from a negative focal and shift in the base solver. FP32 reproduces them, so this is not a precision effect (`_v5_recovery/precision_diagnostic.json`).
7. **The winning checkpoint is reproducible only from uncommitted code.** The full-window campaign's code identity `513aec99…` matches the working tree and the archived copy in `DepthModelMax_Research/models/v5_continuation/depthModelMax`, but not HEAD. HEAD matches the first follow-up (`7b1a972a…`), and the original V5 matches commit `215120d` (`a0cf72…`). I recomputed all three.
8. **Archive integrity passes.** All **9,784** entries of `DepthModelMax_Research/manifests/SHA256SUMS` verify (`shasum -c`, exit 0). Eleven key weights were also recomputed and match their registry, sidecar, or roster values (Section 10). The check is against the archive's own manifest, not an independent source.
9. **Recommended starting point:** the unmodified pretrained MoGe-2 ViT-L export (`DepthModelMax_Research/models/v5_continuation/exports/A.vitl/model.pt`) for ViT-L work, and the V4-A1 export for ViT-B calibration work. No adapted V5 weight is supported as a production initialization by the current evidence.
10. **The MacBook is capable of inference and small adaptation, but not yet set up.** MPS is built and available (torch 2.8.0, Python 3.9.6, 32 GiB unified memory). The `moge` package the code imports is not installed, no evaluation dataset is local, and several code paths call CUDA-only APIs (Section 12).
11. **Tests:** 47 CPU-compatible tests across all nine V5 test files pass in the shared environment. Selection and gating logic (`shortlist`, `select`) has no test coverage.
12. **Documentation contradictions to resolve:**
    - `FINDINGS.md` says NYU and DIODE values are common-input. Its NYU (−20.0%) and DIODE (−10.5%) values are the native-input protocol. The common-input values are −16.7% and −12.2%.
    - MoGe-3 ViT-L on DIODE indoor (common, unknown) reads **0.2305** in V4 but **0.2142** in V5, although the MoGe-2 ViT-B values agree exactly across the two campaigns.
    - `AGENTS.md` (uncommitted) duplicates and conflicts with itself (Section 16).

---

## 2. Repository state

### 2.1 Git

| Item | Value | Source |
|---|---|---|
| Path | `/Users/Shared/Code/Projects/VisualOdometry` | `pwd` |
| Branch | `main` | `git branch --show-current` |
| HEAD | `484d4340f45730644c56ff4811f5de89cfdd7434` ("rot", 2026-12-13) | `git rev-parse HEAD` |
| Recent commits | `e5d4301 changes`, `21258c3 v5 fixes`, `215120d Implement DepthModelMax V5 research campaign` | `git log` |
| Uncommitted tracked changes (7) | `AGENTS.md`; `depthModelMax/v5/followup.py`, `followup_data.py`, `followup_final.py`, `followup_smoke.py`, `followup_training.py`; `scripts/monitor_v5_followup.py` | `git status` |
| Untracked (15 entries) | `DepthModelMax_Research/` (entire archive); `depthModelMax/v5/followup_window.py`; `depthModelMax/v5/tests/test_closeout_stdlib.py`, `test_followup_window_stdlib.py`; `reports/v5_followup_closeout/`; `reports/v5_recovery/lambda_launch/full_window/`; `directoryShape.txt` (839 KB, not inspected); nine `scripts/*` files for V5 continuation, closeout, and packaging | `git status` |
| V2, V3, V4 source | Unchanged in the working tree | `git status` |

The uncommitted `followup_window.py` path is the path that produced the winning checkpoint. Because it is untracked, **HEAD cannot reproduce the winner** (Section 8, C-16).

### 2.2 Code identity map

`depthModelMax/v5/config.py::code_identity()` hashes every `.py` file under `v2`, `v3`, `v4`, and `v5` excluding tests. I recomputed the digest for each candidate source (hashlib only, no imports).

| Source | Digest (first 16 hex) | Matches |
|---|---|---|
| Original V5 campaign (`_v5/research_protocol.json`) | `a0cf72b4ab23b1ca` | commits `215120d` and `eb48ffd` |
| First follow-up (`_v5_followup_20261213/protocol.json`) | `7b1a972a4bc015b5` | commit `484d434` (HEAD) and `e5d4301` |
| Full-window follow-up (`_v5_followup_vitl_fullwindow/protocol.json`) | `513aec99a38a1095` | current working tree; `DepthModelMax_Research/models/v5_continuation/depthModelMax` (108 files) |
| Cloud snapshot (`DepthModelMax_Research/cloud/source/depthModelMax`) | `8de6507eafb4a2ea` (107 files) | older A1-era subset; lacks `v4/frontier.py` |

### 2.3 Active V5 implementation

Active code: `depthModelMax/v5/`. V4 modules are imported throughout: `depthModelMax/v4/gpsd.py` (base student and correction heads), `v4/estimators.py` (`MoGeEstimator`, `Prediction`, `finish`), `v4/evaluation.py`, `v4/gpu.py`, `v4/scheduler.py`, and `v4/common.py`.

Historical implementations:

| Generation | Location | Summary (from its README or report) |
|---|---|---|
| V2 | `depthModelMax/v2/` | Learned distance-conditioned ratio responses S(q,x) ≈ min(q/z, z/q), recovered by a differentiable curve fit (`README.md`). |
| V3 | `depthModelMax/v3/` | Direct log-depth transformer with separate scale and geometry branches; DirectDepth was best on internal validation (`benchmarks/raw/_v3/report.md`). |
| V4 | `depthModelMax/v4/` | GPSD: a pretrained MoGe-2 ViT-B student plus zero-initialized correction heads, distilled from a MoGe-3 teacher cache. The selected candidate is A1 (`v4/README.md`, `benchmarks/raw/_v4/report.md`). |
| V5 | `depthModelMax/v5/` | Decomposed GPSD with anchored routing, centered and gated local corrections, separated teacher evidence, and follow-up pilots (`v5/README.md`, `v5/RELATED_WORK.md`). |
| Original root model | `depthModelMax/model.py`, `depthModelMax/train.py`, `depthModel/` | 206 M-parameter Max model with a YOLO teacher. Its probability and ratio ideas are the origin of the compatibility representations (`depthModelMax/README.md`). |

### 2.4 Research infrastructure

- `DepthModelMax_Research/` is 10.7 GB and untracked. Its README states that it is the archive of record (`DepthModelMax_Research/README.md`).
- Campaign logs and receipts: `DepthModelMax_Research/benchmarks/raw/` (1.9 GB) and `reports/v5_recovery/`, `reports/v5_followup_closeout/`.
- Campaign directory: `DepthModelMax_Research/campaigns/v5_macos_20261216/` **does not exist**. `DepthModelMax_Research/.scratch/` **does not exist**.
- Shared Python environment: `/Users/Shared/Code/Globals/globalEnv` (Python 3.9.6, torch 2.8.0). The Lambda runtime was Python 3.10 with torch 2.9.1+cu128 (`models/v5_continuation/README.md`).
- The `Globals` folder also contains files named `apikeys.txt` and `github-recovery-codes.txt`. **I did not open them and they should not be read.**

### 2.5 Tests

Run in this session with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` (no repository files were written):

| File | Tests | Result | Coverage intent |
|---|---:|---|---|
| `test_calibration_stdlib.py` | 4 | pass | scalar and affine inverse-depth fits; extrapolation rejection |
| `test_protocol_stdlib.py` | 3 | pass | protocol digest and validation |
| `test_followup_window_stdlib.py` | 1 | pass | recipe and parent selection for full-window jobs |
| `test_decomposition_gpu.py` | 4 | pass on CPU | centering, zero-weight invariance, LoRA merge, supervised-term masks (no CUDA required) |
| `test_followup_stdlib.py` | 6 | pass | `qualify` admission and rejection rules, scene split, guarded-model bounds, controller ordering |
| `test_closeout_stdlib.py` | 4 | pass | closeout packaging and relocation |
| `test_recovery_stdlib.py` | 10 | pass | archive camera conventions, pair rejection, failure retention |
| `test_campaign_stdlib.py` | 13 | pass | scheduler, continuations, roster |
| `test_recovery_runtime.py` | 2 | pass | adapter parity snapshots and float-mask compatibility |
| **Total** | **47** | **all pass** | |

Not covered: `shortlist` and `select` (confirmation-based ranking, C-6); the `paired` statistics on real records; the `qualify` thresholds when inputs are near the boundary; any teacher or training-loss path beyond the decomposition helpers.

### 2.6 TODOs and limitations

- A search of `depthModelMax/v4` and `depthModelMax/v5` for `TODO`, `FIXME`, `XXX`, and `HACK` returned **no matches**.
- Documented limitations (not TODOs) that remain open:
  - Upstream pretraining overlap is "not established" (`_v5/data_manifest.json` `pretraining_overlap`).
  - NYU scene grouping uses cache blocks as a proxy (`v4/IMPLEMENTATION_AUDIT.md` hypothesis 11; follow-up `sampling` note).
  - Bitwise continuation is untested across devices (`models/v5_continuation/README.md`).
  - The cloud continuation path has not been run on a Linux CUDA runtime (`DepthModelMax_Research/manifests/VERIFICATION.md`).
  - The A1 export states that "physical scale requires independent validation" (`models/v4_a1/export/verification.json`).
  - Edge and normal metrics are recorded in raw receipts but not in the consolidated accuracy tables (Section 7.6).

---

## 3. Research objective and mathematical formulation

### 3.1 Objective and evolution

**Objective.** Single-image, camera-aware or camera-agnostic **metric** depth in meters, with no ground truth at inference, evaluated on public benchmarks under pre-registered protocols. The repository's scope excludes SLAM, tracking, optical flow, and pose estimation (`AGENTS.md` §2; `depthModelMax/v3/README.md`).

| Gen | Representation | Decoding | Key idea | Outcome in archive |
|---|---|---|---|---|
| V2 | Per-query similarity S(q,x) from a learned decoder | Differentiable ratio-curve fit | Shared image features, cheap per-query heads | "Modest gains"; DIODE-outdoor near AbsRel 0.5; fine-tuning sometimes hurt (`v3/README.md`) |
| V3 | Direct metric log-depth with scale and geometry branches | Direct | Drop the ratio representation; augmentation and EMA | Internal-validation geomean 0.2305 (DirectDepth) vs 0.2461 (ScaleDepth) (`_v3/report.md`) |
| V4 | Pretrained MoGe-2 student, zero-initialized correction heads | MoGe point map × metric scale | GPSD: additive global and local log-corrections | A1 best (global-only); KITTI −32.7% vs ViT-B; ETH3D +115% (`v4/README.md`; FINDINGS) |
| V5 | Same base, decomposed and anchored corrections, separated evidence | Same | Test whether full-image mean-zero local correction and independent branch supervision improve metric depth after matched adaptation (`RELATED_WORK.md`) | Negative on held-out real outdoor data (Sections 5–8) |

### 3.2 V5 hypothesis (as stated in the archive)

From `depthModelMax/v5/RELATED_WORK.md`: V5 tests "whether a full-image mean-zero effective local correction and independent branch supervision improve metric depth after matched adaptation." Three mechanisms are named:

1. **Global scale** is the observed mean log-depth error. It is estimated from the sparse observed pixels.
2. **Local shape** is re-centered on the same observed pixels, so sparse labels can still bias the scale target.
3. **Anchor** constrains base scale drift from the frozen initial predictor as the decoder and backbone adapt.

`RELATED_WORK.md` cites prior work that already establishes camera conditioning, scale-invariant log objectives, distillation, and gated corrections. It states explicitly that the prior art "establishes neither novelty nor a performance gain for V5." I did not verify the literature independently and make no novelty claim.

### 3.3 Formulation (as implemented)

**Variables** (units in brackets):

| Symbol | Meaning |
|---|---|
| x | RGB image, values in [0,1] (`v4/estimators.py::to_rgb01`) |
| K = (f_x, f_y, c_x, c_y) | pixel intrinsics, optional; `None` = unknown |
| (u_x, u_y, u_z) | MoGe affine-invariant point map at pixel u (dimensionless) |
| m(u) ∈ [0,1] | MoGe validity mask |
| s_m | predicted metric scale per image [m] |
| t | shift solved by MoGe's `recover_focal_shift` on detached points [unitless] |
| f | focal in MoGe's normalized convention. Known: f = (W/H)/√(1+(W/H)²) / tan(fov_x/2) (`gpsd.py::focal_from_fov`) |
| z(u) = u_z + t | camera-plane depth before scale |
| D_base(u) = s_m · z(u) | base metric depth [m]; valid if m(u) > 0.5, z(u) > 0, finite |
| ℓ_base(u) = log max(D_base(u), 10⁻³) | base log-depth |
| δ_g ∈ [−B_g, B_g] | per-image global log correction (B_g = 0.25 in the follow-up, 0.7 in V4-A1 and in the original V5 default spec) |
| δ_l(u) ∈ [−B_l, B_l] | local log correction (B_l = 0.035 follow-up, 0.25 V4/V5 default) |
| g(u) ∈ (0,1) | gate. σ(logit) in E/F/G; 1 in D; absent otherwise |
| c(u) | local correction after centering (below) |
| μ = mean_u ℓ_base(u) | image mean of base log-depth |
| T(u) | MoGe-3 ViT-L teacher log-depth (training only) |
| ℓ_anc(u) | frozen initial MoGe-2 log-depth (training anchor only) |

**Base depth** (`gpsd.py::depth_from_output`):

  z(u) = u_z + t,  D_base(u) = s_m · z(u),  valid(u) = [m(u) > 0.5] ∧ [z(u) > 0] ∧ [D_base(u) finite]

**Global correction** (`gpsd.py::GlobalCalibration`): δ_g = B_g · tanh(MLP(LN(φ))), with φ = [cls ⊕ mean(neck₀) ⊕ median(ℓ_base) ⊕ std(ℓ_base) ⊕ cam₅]. The output layer is zero-initialized.

**Camera features** (`gpsd.py::cam_features_batch`), with side = max(H,W): cam₅ = [log(f_x/side), log(f_y/side), c_x/W − ½, c_y/H − ½, 1] when intrinsics are supplied, else zeros.

**Local correction** (`gpsd.py::LocalCorrection`): δ_l = B_l · tanh(conv(h)), gate logit a_g from a second conv, g = σ(a_g) (E/F/G), or g = 1 (D).

**Anchored route** (`decomposition.py::DecomposedStudent.forward`, training only): the base log-depth enters the loss through

  r(u) = ℓ_base(u) − (μ − sg(μ))

Its value equals ℓ_base, but its gradient removes the image-mean direction. Global level changes therefore pass only through δ_g.

**Centered correction** (`decomposition.py::centered_correction`): c(u) = w(u) · (p(u) − Σ_u w p / Σ_u w), with p the raw local proposal and w = g. The weighted mean over the whole grid is zero. The Eraw arm omits centering.

**Final prediction:**

  log D̂(u) = r(u) + δ_g + c(u)  (V5 centered)
  log D̂(u) = ℓ_base(u) + δ_g + g(u) δ_l(u)  (V4/GPSD form, `gpsd.py::combine`)

**Calibration baselines** (`v5/calibration.py`, fitted on training pixels only, weights normalized per image):
- scalar: D' = a·D with a = Σ w x y / Σ w x², x = prediction, y = ground truth.
- affine inverse-depth: 1/D' = a/D + b, fitted by weighted least squares on (1/x, 1/y) with a ≥ 10⁻⁸ and b ≥ 0 when positive everywhere is required.

**Original V5 loss** (`decomposition.py::supervised_terms`, `training_loss`). Let M be the pixels with finite ground truth in range, and t(u) = log g(u) the ground-truth log-depth:

- metric = mean over images with ≥ 64 valid pixels of mean_M |ℓ_pred − t|
- global = mean over images of |δ_g − s*|, with s* = mean_M(t − ℓ_base.detach()) (detached target)
- local = mean of |c − mean_M(c) − (t − ℓ_base − s*)| over M
- anchor = mean_u |mean(ℓ_base − ℓ_anc)|, weight 1.0
- teacher = [teacher scale evidence] + mean_M |pred − T| (weight 0.25)
- total (F/G/Gshared): metric + anchor + 0.25·teacher + 0.5·(global + local); G/Gshared add 0.1·(gate BCE + preserve + frozen-geometry)

**Follow-up loss** (`followup_training.py::_loss`, ViT-L only). With e(u) = D̂(u)/g(u) − 1 over the valid mask M:

  L = SmoothL1_{β=0.05}(e) + 0.25 · [mean|c| + λ_a(4·shape_drift + 0.1·|mean_drift|)] + 0.05 · mean(δ_g²)

λ_a ∈ {1, 2, 3} from `TRIALS`, shape_drift and mean_drift are measured against the frozen anchor on reliable pixels.

**Admission and selection** (`followup_training.py::qualify`, `followup.py::select`):
- A candidate passes development if its paired raw log-ratio point ≤ −2% with 95% CI upper < 0, per-domain raw change ≤ +5%, per-domain aligned change ≤ +2%, and aligned CI upper ≤ +1%. Confirmation requires ≤ −1%.
- The score is the geometric mean of AbsRel over the five development domains (`statistics.py::score`).
- Accuracy role = argmin of the **confirmation** score among eligible finalists. Efficiency role = fastest within 5% of the best score.

**Metrics** (`v2/metrics.py::depth_metrics`): AbsRel = mean |p−g|/g; SqRel = mean (p−g)²/g; RMSE = √mean (p−g)²; MAE = mean |p−g|; δ_k = fraction of pixels with max(p/g, g/p) < 1.25^k; log RMSE = √mean (log p − log g)². Aligned metrics divide p by its per-image median ratio to g (`aligned_metrics`). Scale bias (as defined in `paper/analysis/PROTOCOLS.md`) = exp(mean log(median p / median g)) − 1.

**Paired uncertainty** (`statistics.py::paired`): cluster bootstrap by scene (or by image when scene grouping is unavailable), 2,000 resamples, domains weighted equally on the log scale.

### 3.4 Original proposal versus later modifications

| Element | Original V5 (Dec 9–11) | Follow-up (Dec 13–15) | Source |
|---|---|---|---|
| Training data | NYU (686 after guard), DIODE (22,157), Hypersim (2,000), VKITTI2 (2,590), TartanAir (3,224) | NYU (567 train), DIODE indoor (4,715) and outdoor (9,172) only | `_v5/data_manifest.json`; `full_window/protocol.json` |
| Teacher | MoGe-3 ViT-L cache | None (ground truth only) | `v5/config.py` `TEACHER`; `followup_training.py` |
| Loss | Log-depth L1 with teacher and anchor terms | Relative-error SmoothL1 with anchor | §3.3 |
| Global bound B_g | 0.7 (default spec) | 0.25 | `v5/config.py`, `followup_training.py::spec_for` |
| Local bound B_l | 0.25 | 0.035 | same |
| Schedule | Decoder-only, then backbone unfrozen at `unfreeze_at`; warmup then inverse-sqrt decay | Constant AdamW rates; effective batch 4; gradient clip 0.5 | `v5/train.py` L258–268; `followup_training.py` |
| Tokens (ViT-L train / eval) | 2,400 / 1,800 common, 3,600 native | 1,800 / 1,800 | `train.py` L288; `worker.py` L125; `followup_training.py` L95 |
| Selection | Development domains (NYU, DIODE, Hypersim, VKITTI2) | Pilot cohort for gating; **confirmation cohort for final ranking** | `scheduler.py::_freeze_selection`; `followup.py::select` |

---

## 4. Current architecture

### 4.1 Pipeline

1. **Input.** RGB image as `uint8` H×W×3, plus optional intrinsics. `v4/estimators.py::to_rgb01` converts to [0,1] and `check_intrinsics` validates the principal point against the image grid.
2. **Preprocessing.** Common protocol: short side resized to 384 px (`v5/config.py::CONTROLLED_SHORT`), patch grid chosen from a token budget (`v5/adapters.py::token_grid`; 1,800 tokens common, 1,800 ViT-B native, 3,600 ViT-L native).
3. **Encoder.** MoGe-2 DINOv2-style ViT. Parameter counts imply width 768 for ViT-B and 1,024 for ViT-L (derived, Section 4.3). Exact layer counts and register tokens are inside the upstream `moge` package, which is not installed here, so they are **unverified**.
4. **Neck and heads.** MoGe-2 neck (multi-level features), points head (affine-invariant point map), mask head, and scale head (reads the class token; `gpsd.py::GPSDStudent` registers hooks on `scale_head` and `neck`).
5. **Recovery.** Focal from `fov_x` (known) or from the MoGe solver (unknown); shift from `recover_focal_shift` on detached points; D_base = s_m · (u_z + t) (`gpsd.py::depth_from_output`).
6. **Correction heads** (V5 arms): global MLP on pooled features and base-depth statistics; optional gated local conv at neck level 2 (`gpsd.py::CorrectionHeads`).
7. **Combination** (§3.3). Output is log D̂; metric depth is exp(log D̂).
8. **Validity.** Output valid mask is the MoGe mask and z > 0 (`StudentEstimator._predict`). Unmasked evaluation uses the finite positive depths (`predict_for_evaluation`).

### 4.2 Mermaid diagram

```mermaid
flowchart TD
  A["RGB uint8 H×W×3<br/>optional K = (fx, fy, cx, cy)"] --> B["Preprocess: to [0,1]<br/>common: short side 384<br/>tokens 1800 (ViT-B/L common), 3600 (ViT-L native)"]
  B --> C["MoGe-2 DINOv2-style ViT encoder<br/>pretrained (ViT-B or ViT-L)<br/>optional LoRA on last 4 blocks (qkv)"]
  C --> D["Neck: multi-level features<br/>neck₀, neck_local (level 2)"]
  C --> E["Class token → scale head"]
  D --> F["Points head → (u_x, u_y, u_z)"]
  D --> G["Mask head → m(u)"]
  E --> H["Metric scale s_m (scalar)"]
  A -. "intrinsics (if known)" .-> I["Focal f: from fov_x (known) or solver (unknown)<br/>Shift t: recover_focal_shift on detached points"]
  F --> I
  I --> J["z = u_z + t; D_base = s_m · z<br/>valid = m > 0.5 ∧ z > 0"]
  H --> J
  J --> L["ℓ_base = log max(D_base, 1e-3)"]
  L --> M1["Global head: MLP(LN[cls, mean neck₀, median/std ℓ_base, cam₅])<br/>δ_g = B_g · tanh(·), zero-init"]
  D --> M2["Local head (D/E/F/G): conv on [neck_local, ℓ_base gradients, mask]<br/>δ_l = B_l · tanh(·), gate g = σ(·)"]
  L --> R["Anchored route (training): r = ℓ_base − (μ − sg μ)"]
  M1 --> N["log D̂ = r + δ_g + c<br/>c = centered g·δ_l (V5) or g·δ_l (GPSD)"]
  M2 --> N
  N --> O["Metric depth D̂ = exp(log D̂) [m]<br/>valid mask"]
  T["MoGe-3 ViT-L teacher cache (training only)"] -.-> N
  Z["Frozen MoGe-2 anchor copy (training only)"] -.-> R
```

### 4.3 Components, files, and parameter counts

| Component | Implementation | Trainable in V5 arms | Parameter count | Source |
|---|---|---|---|---|
| MoGe-2 ViT-B student (`moge2_vitb_normal`) | `moge.model.v2.MoGeModel` via `v5/models.py::load_base` | Top blocks and decoder, arm-dependent | total **104,743,592** (A.vitb) | `consolidated/inference.csv` |
| MoGe-2 ViT-L student (`moge2_vitl_normal`) | same | same | total **330,901,544** (A.vitl) | same |
| Global calibration head (ViT-B) | `gpsd.py::GlobalCalibration` | yes | **106,127** (A1 and V5 ViT-B scale) | `FINDINGS.md`; derived below |
| Global calibration head (ViT-L) | same | yes | **139,919** | derived: 331,041,463 − 330,901,544 (`inference.csv`) |
| Gated local head | `gpsd.py::LocalCorrection` | arms E–G | varies (not separately recorded) | `v4/gpsd.py` |
| LoRA on last 4 blocks, qkv (rank 8) | `decomposition.py::install_lora` | joint, LoRA follow-ups | **131,072** | 4 blocks × 8 × (1024 + 3072) = 131,072 |
| Decoder fine-tuning (neck, points, scale head) | `followup_training.py::build` | decoder arm | **12,949,924** pretrained weights | `FINAL_REPORT.md`; `summary.json` |
| Original V5 G.vitl (conventional) | `train.py` | yes | total 331,154,297; trainable **77,180,793** | `training_jobs.csv` |
| Original V5 G.vitl LoRA | same | yes | trainable **26,916,729** | same |
| MoGe-3 ViT-L teacher | `v4/estimators.py::MoGeEstimator` | never trained | 370,284,393 | `inference.csv` |
| MoGe-3 ViT-G | same | never trained | 1,250,741,129 | `inference.csv` |

Derivation of the global head size. The head is LayerNorm(in) → Linear(in→64) → GELU → Linear(64→64) → GELU → Linear(64→1), with in = cls + neck₀ + 7 (`GLOBAL_EXTRA = 2 + 5`). Its size is 66·in + 4,289. With neck₀ equal to the width d, the two measured sizes give exactly d = 768 (ViT-B: 66·1,543 + 4,289 = 106,127) and d = 1,024 (ViT-L: 66·2,055 + 4,289 = 139,919). This is a consistency check on the formula, not a direct measurement of the upstream dimensions.

### 4.4 Which components depend on pretrained models

| Component | Pretrained dependency | Pinned identity |
|---|---|---|
| MoGe-2 ViT-L and ViT-B (student, anchor, export base) | Required | `v5/models.py`: `Ruicheng/moge-2-vitl-normal` at `b135031bae30`, SHA-256 `280741fd…`, 1,323,815,904 bytes; `Ruicheng/moge-2-vitb-normal`, SHA-256 `16b8110e…` |
| DINOv2 encoder inside MoGe-2 | Inherited from MoGe-2 pretraining | Not separately pinned in this archive |
| MoGe-3 ViT-L (teacher, original V5 only) | Required for the original V5 teacher cache | SHA-256 `9b41b7b9…`, 1,481,333,394 bytes (`v5/models.py` and `research_protocol.json`) |
| MoGe-3 ViT-G (optional frontier) | Comparator only | SHA-256 `ce7c1541…` |
| DA3 Metric Large, UniDepth V2 ViT-L14, Metric3D V2 ViT-L | Comparators only | Pinned in `v5/models.py` and `_v5/research_protocol.json` |

### 4.5 Standalone or adaptation?

V5 is an **adaptation** of MoGe-2 (student) with a MoGe-3 teacher used only during training. It is not a standalone estimator. The adapted exports (`exports/vitl.decoder.w0411`, `exports/vitl.scale.s1`) wrap the full MoGe-2 state dict and add correction heads (`config.json` `"kind": "gpsd"`; `model.pt` contains `moge_model_config`). The `A.vitl` export is the unmodified MoGe-2 checkpoint (`config.json` `"kind": "moge"`). The standalone inference script (`v5/standalone.py`) loads `moge.model.v2`, asserts that the teacher package is not imported, and runs without a teacher. Verification receipts report zero absolute difference between exported and in-process predictions (`exports/*/verification.json`).

### 4.6 Exactly what MoGe contributes

| MoGe-2 element | Role in V5 |
|---|---|
| Encoder and neck weights | Initialization for every arm; the frozen copy is the anchor |
| Points head | Supplies the affine-invariant depth shape (u_z) that V5 leaves unchanged in the base |
| Mask head | Sets validity; V5 uses m(u) > 0.5 |
| Scale head and metric scalar s_m | Supplies the base metric scale that V5 corrects through δ_g |
| `recover_focal_shift` solver | Supplies the focal (unknown camera) and shift; not differentiable, computed on detached points |
| Official `infer` parity | Checked by `adapters.verify_parity` and export receipts |

MoGe-3 contributes only the teacher labels in the original V5 (weight 0.25). The follow-up removed it. MoGe-3 is also one of the frontier comparators, and it is not better than MoGe-2 ViT-L on KITTI (0.1189 vs 0.1128, unknown camera; Section 7.4).

---

## 5. Historical campaign timeline

All times UTC. Sources are the archive's own timestamps and reports.

| # | Campaign | Dates | Purpose | Outcome | Final artifact | Source |
|---|---|---|---|---|---|---|
| 1 | V2 ratio-query model | 2026-11 | Shared transformer with cheap per-query heads | Modest gains; DIODE-outdoor near 0.5 AbsRel | none retained | `depthModelMax/v2/README.md` |
| 2 | V3 direct log-depth | 2026-11-15 to 11-16 | Drop ratio representation; add augmentation | Internal validation only; DirectDepth best | none retained | `benchmarks/raw/_v3/report.md` |
| 3 | V4 GPSD (A-series) | 2026-12-04 | Test calibrated correction on pretrained MoGe-2 ViT-B | A1 selected (global calibration only); KITTI and NYU gains, ETH3D loss | `models/v4_a1/export` (verified) | `benchmarks/raw/_v4/report.md`; `paper/analysis/FINDINGS.md` |
| 4 | Original V5 matched campaign | 2026-12-09 to 12-11 (47.0 wall-h) | Compare arms B–G, E/F seeds, teacher-based V5 | Winner `G.vitl.s0.lora` worse than pretrained on reserved data | receipts only; **weights not in archive** | `benchmarks/raw/_v5/`, `_v5/campaign.json` |
| 5 | V5 Lambda recovery | 2026-12-11 to 12-13 | Re-run inference with failure audit, retry, precision diagnostics | Confirmed invalid predictions; ETH3D and iBims-1 regressions | `reports/v5_recovery/` | `reports/v5_recovery/REPORT.md` |
| 6 | Follow-up 1 (calibration) | 2026-12-13 22:30 to 12-14 00:38 (2.14 h; 3.63 worker GPU-h) | Scalar / scale / scale-local calibration on pretrained ViT-B and ViT-L; reserved HAMMER and DDAD | Selected `vitl.scale.s1`; paired uncertainty not computable for DDAD (no scene groups) | `benchmarks/raw/_v5_followup_20261213/` | `_v5_followup_20261213/REPORT.md`; `summary.json` |
| 7 | Follow-up 2 (full window) | 2026-12-13 23:01 to 12-15 17:12 (42.17 elapsed h; 80.36 worker GPU-h) | Decoder, LoRA, joint adaptation with 531 windows; reserved KITTI and GSO | Selected `vitl.decoder.w0411`; KITTI +30.5% | `reports/v5_followup_closeout/`, `benchmarks/raw/_v5_followup_vitl_fullwindow/` | `FINAL_REPORT.md` |

Operational facts from campaign 7 (`_v5_followup_vitl_fullwindow/timeline.json`, `training_stop.json`): training was **drained** at 2026-12-15 16:10 UTC after 41.13 training hours, not at the 60-hour ceiling. The archive does not say why. The drained worker was `vitl.joint.w0530`, whose result file exists in the archive.

Campaign-level accounting:

| Campaign | Wall-clock h | Training worker GPU-h | Total worker GPU-h | Optimizer updates | Image draws | Source |
|---|---:|---:|---:|---:|---:|---|
| V4 | n/a | 3.94 | n/a | 14,750 | n/a | `consolidated/campaign_compute.csv` |
| Original V5 | 47.01 | 25.13 | 35.73 | 59,720 | 477,760 | `_v5_recovery/training_and_selection.json` |
| Follow-up 1 | 2.14 | n/a | 3.63 | n/a | n/a | `_v5_followup_20261213/REPORT.md` |
| Follow-up 2 | 42.17 | 78.47 | 80.36 | 328,064 | 1,312,440 | `_v5_followup_vitl_fullwindow/summary.json` |

---

## 6. Experimental variant definitions

### 6.1 Original V5 arms (`v5/ablations.py`, `v5/config.py::Recipe.model`, `v5/decomposition.py`)

| Arm | Structure | Losses | Role | Result (common/unknown, five domains, recomputed) |
|---|---|---|---|---|
| A.vitb / A.vitl | Unmodified MoGe-2 | none | Pretrained reference | raw geo-mean 0.1823 / 0.1608 |
| B | No correction heads, no anchor. Conventional fine-tuning | Metric + teacher (uniform) | Conventional control | ViT-L 0.4547; ViT-B 0.3077 |
| C | Global calibration only, anchored | Metric + anchor + teacher | Scale-only with backbone | ViT-B 0.3250 |
| D | Ungated local, no global, centered, anchored | Metric + anchor + teacher | Ungated local | ViT-B 0.2887; known-camera collapse (DIODE-indoor 35.1) |
| E | Global + gated centered local, anchored | Metric + anchor + teacher | Primary correction | ViT-L: incomplete; ViT-B: ETH3D incomplete (unknown camera); known-camera values reach 80 AbsRel |
| Eraw | As E, no centering | as E | Centering ablation | ViT-B 0.2594 |
| F | E + independent branch losses (uniform teacher) | + 0.5·(global + local) | Independent supervision | ViT-L 0.4658; ViT-B 0.2605 |
| G | F + separate teacher evidence + gate BCE + preserve + frozen-geometry | + 0.1·(gate + preserve + frozen) | Base-preservation and teacher-evidence ablation | ViT-B 0.2535 |
| Gshared | G with a shared (joint) acceptance rule | as G | Teacher-evidence ablation | ViT-B 0.2869 |
| G.vitl.s0 (conventional) | G at ViT-L, 1,240 updates | as G | ViT-L conventional | not in archive (see below) |
| G.vitl.s0.lora | G with LoRA rank 8 on last 4 blocks (qkv), 2,480 updates | as G | **Accuracy role** (dev-selected) | **ViT-L 0.2069 (+28.7% vs A.vitl)** |
| main.vitl / main.vitb | Continuation of the dev-selected arm to a plateau. `main.vitl` continued `G.vitl.s0.lora` for 3,720 updates; best retained at parent step 2,480 | as parent | **Efficiency role** | ViT-L identical to G.lora on every evaluated cell (within float rounding) |
| H.vitl/vitb.scalar_depth | Scalar calibration fitted on training pixels | none (no network training) | Calibration baseline | ViT-L 0.1603 (−0.3%) |
| H.vitl/vitb.affine_inverse_depth | Affine inverse-depth fitted on training pixels | none | Calibration baseline | ViT-L 0.1573 (−2.2%); aligned +9.6%; reserved +3.8% |
| Seeds 1 and 2 (E, F, ViT-B) | Replications | as E / F | Variance | F.vitb.s0 0.2605; F.vitb.s1 and s2 differ widely (F.vitb.s2 DIODE-indoor 4.45 AbsRel) |

Notes on the original arms:

- **Schedule.** Decoder heads train from step 0. The backbone top blocks unfreeze at `unfreeze_at` (policy in `scheduler.py::_duration_plan`). Learning rates: decoder 2e-5, encoder 4e-6, correction 2e-4, LoRA 5e-5 (`config.py::LEARNING_RATE`), with warmup and inverse-sqrt decay.
- **Known-camera probability** is 0.5 during training.
- **ViT-B vs ViT-L.** ViT-B trains and evaluates at 1,800 tokens. ViT-L trains at 2,400 tokens and evaluates at 1,800 (common) or 3,600 (native). This mismatch is **confirmed in code** and its effect is unknown (C-10).
- **Checkpoints.** No original V5 student checkpoint is in the local archive. The packaged models are the follow-up checkpoints and V4-A1 (`DepthModelMax_Research/models/`: 7 `best.pt`, 7 `latest.pt`, 6 `model.pt`, all accounted for in Section 10).

### 6.2 Follow-up adaptation methods (`v5/followup_training.py::RECIPES, ADAPTATION`, `followup_window.py::TRIALS`)

| Method | Trainable | Head LR | Base LR | Init | Window and gating | Result |
|---|---|---|---|---|---|---|
| scalar | global output bias (1 parameter) | 2e-3 | none | pretrained | pilot 192 steps | ViT-L: no passing checkpoint (best step 0) |
| scale | global head, 139,919 (ViT-L) | 3e-5 | none | pretrained | pilot 192 steps | **Passed dev and confirmation** (`vitl.scale.s0` step 128; `vitl.scale.s1` step 192) |
| scale_local | global head + gated local | 2e-5 | none | pretrained | pilot 192 steps | ViT-L `vitl.scale_local.s0` **failed confirmation**: point −1.22% met the −1% threshold, but the raw paired CI [−3.53%, +0.19%] includes zero and Hypersim worsened +3.21% |
| decoder | global head + neck/points/scale head, 12,949,924 pretrained | 1e-5 | 8e-7 × rate factor | scale calibration `vitl.scale.s1` | 512 steps per trial, interval 128 | **Selected** `w0411`: dev −4.23%, confirmation −4.39% |
| lora | global head + LoRA 131,072 | 1e-5 | 4e-6 × rate factor | pretrained | as decoder | `w0267` confirmation −4.25% (best LoRA) |
| joint | decoder + LoRA, 13,080,996 | 1e-5 | 6e-7 × rate factor | pretrained | as decoder | `w0415` confirmation −4.16% |
| sustained (follow-up 1) | global head, continued | 3e-5 | none | pilot best | 640 steps max | `vitl.sustained` **reproduced `vitl.scale.s0`'s scores exactly** (no further gain); `vitb.sustained` selected step 448 |
| full-window continuation | as parent | as parent | as parent | parent `w0526`/`w0529` | 2,048 steps | `w0528` (confirmation −3.22%) and `w0530` (−3.00%) qualified but were **not selected** |

Trial rate factors and anchor weights (`followup_window.py::TRIALS`): (decoder, 0.5, 2), (lora, 0.75, 2), (joint, 0.65, 2), (decoder, 1.0, 3), (lora, 1.25, 3), (joint, 1.0, 3), (decoder, 0.35, 1), (lora, 0.5, 1), (joint, 0.4, 1).

### 6.3 Follow-up hypotheses and outcomes

| Method | Hypothesis | Outcome |
|---|---|---|
| scalar | A single image-level log-scale correction removes the metric scale bias | Did not pass gating on ViT-L; ViT-B passes only as scale |
| scale | An image-conditioned bounded global correction improves raw metric accuracy while leaving shape alone | Passed development and confirmation on synthetic and indoor/outdoor cohorts; **raw KITTI +12.2%** vs pretrained (unknown) and **+15.0%** (known, recomputed) |
| scale_local | A gated local term adds shape-level correction | Failed confirmation for ViT-L; no gain over scale |
| decoder | Fine-tuning the decoder beyond calibration yields further gains | Confirmation −4.39%, but KITTI **+16.3%** vs calibration and **+30.5%** vs pretrained |
| lora | Low-rank backbone updates change less geometry than full decoder updates | Confirmation similar to decoder; KITTI +25.0% vs pretrained (recomputed; `consolidated/accuracy.csv`) |
| joint | Combining decoder and LoRA adds capacity | Confirmation similar; KITTI +26.2% vs pretrained (recomputed) |
| sustained | Longer optimization improves the calibration | No gain; duplicate record for ViT-L |
| full-window | More exposure with more trials finds a better adaptation | 531 trials, 439 qualified, median confirmation −3.26%, best −4.39%; the winner's advantage over the median is about one point |

---

## 7. Benchmark results

### 7.1 Methods used to produce these tables

- Source files: `benchmarks/consolidated/accuracy.csv` (990 rows), `benchmarks/consolidated/inference.csv`, `reports/v5_followup_closeout/accuracy.csv` (48 rows), `reports/v5_recovery/` (`accuracy.csv`: 750 rows, `paired_comparisons.csv`, `image_failures.csv`), and raw paired files.
- **Role filtering.** Original V5 rows contain both development (76 NYU, 300 DIODE, 250 Hypersim, 300 VKITTI2) and historical or final rows. Composites use only `role ∈ {historical, final}` (NYU test 654, DIODE-indoor test 325, DIODE-outdoor test 446, iBims-1 100, ETH3D 454). An earlier draft of this analysis matched the first row per domain and mixed development into test. That error is corrected here.
- **Composite** = geometric mean of per-domain mean AbsRel over the listed domains. This is an unweighted, descriptive recomputation and is **not** the campaign's `paired` statistic, which resamples scenes.
- Latency and VRAM are from RTX 3090 batch-one measurements, unit ms, with peak allocated VRAM in GiB (`inference.csv`).

### 7.2 Original V5 test and reserved sets (recomputed from `_v5_recovery/accuracy.csv`)

Raw AbsRel, common input, unknown camera:

| Model | NYU test (654) | DIODE-in test (325) | DIODE-out test (446) | iBims-1 (100) | ETH3D (454) | 5-domain geo-mean | Aligned 5-domain geo-mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A.vitl (pretrained) | 0.0862 | 0.2122 | 0.4188 | 0.1270 | 0.1107 | **0.1608** | 0.0685 |
| H.vitl.scalar | 0.0856 | 0.2112 | 0.4194 | 0.1262 | 0.1107 | 0.1603 | 0.0685 |
| H.vitl.affine | 0.0828 | 0.1869 | 0.4109 | 0.1131 | 0.1339 | 0.1573 | 0.0751 |
| G.vitl.s0.lora (V5 accuracy role) | 0.1010 | 0.2013 | 0.5306 | 0.1613 | 0.2180 | 0.2069 | **0.0671** |
| B.vitl.s0 | 0.2171 | 0.6248 | 0.9103 | 0.3771 | 0.4177 | 0.4547 | 0.0878 |
| F.vitl.s0 | 0.1877 | 0.6297 | 1.3988 | 0.3441 | 0.3854 | 0.4658 | 0.0774 |
| E.vitl.s0 | 2.2535 | incomplete | 2.2353 | incomplete | incomplete | not computable | not computable |
| A.vitb (pretrained) | 0.1050 | 0.1930 | 0.4852 | 0.1496 | 0.1368 | 0.1823 | 0.0785 |
| V4-A1 | 0.0875 | 0.1695 | 0.4800 | 0.1278 | 0.2943 | 0.1930 | 0.0785 |
| MoGe-3 ViT-L | 0.0896 | 0.2142 | 0.4164 | 0.1300 | 0.1095 | 0.1626 | 0.0686 |
| MoGe-3 ViT-G | 0.1028 | 0.2253 | 0.4328 | 0.1079 | 0.1313 | 0.1700 | 0.0604 |
| UniDepth V2 ViT-L14 (retrospective) | 0.0815 | 0.1395 | 1.3031 | 0.0806 | 0.2218 | 0.1926 | 0.0707 |

Reserved (iBims-1 and ETH3D) geometric mean: A.vitl **0.1185**; G.vitl.s0.lora **0.1875** (+58.2%, matching the recovery report); V4-A1 0.1939 (+63.6% vs A.vitl; +35.5% vs A.vitb 0.1431). The campaign's paired intervals for these comparisons are in `reports/v5_recovery/REPORT.md`.

Known camera (`common/known`): A.vitl 5-domain geo-mean **0.1522**; H.vitl.scalar 0.1520; H.vitl.affine 0.1704; G.vitl.s0.lora 0.1720; A.vitb 0.1739; V4-A1 0.2216; MoGe-3 ViT-L 0.1483; UniDepth V2 0.1690. Known-camera collapses (raw AbsRel > 2): D.vitb.s0 (DIODE-in 35.08, geo 2.59), E.vitb.s0 (geo 16.07), B.vitb.s0 (DIODE-in 3.84, geo 0.72).

**Relative changes in the five-domain composite (recomputed):**

| Comparison | Raw geo-mean change | Aligned geo-mean change |
|---|---:|---:|
| G.vitl.s0.lora vs A.vitl | +28.7% | −2.0% |
| H.vitl.affine vs A.vitl | −2.2% | +9.6% |
| H.vitl.scalar vs A.vitl | −0.3% | 0.0% |
| V4-A1 vs A.vitb | +5.9% | 0.0% |
| B.vitl.s0 vs A.vitl | +182.8% | +28.2% |

Interval estimates for these composites are not available in the archive. They would require the paired `statistics.py` machinery run on the local records.

### 7.3 Follow-up 1 reserved (HAMMER 775 images, DDAD 1,000 images)

Recomputed from `benchmarks/consolidated/accuracy.csv` (`campaign = V5 calibration follow-up`, reserved final):

| Model | HAMMER raw (unknown) | DDAD raw (unknown) | Geo (unknown) | Geo (known) |
|---|---:|---:|---:|---:|
| A.vitl | 0.2450 | 0.1638 | 0.2003 | 0.1822 |
| `vitl.scale.s1` (selected calibration) | 0.2417 | 0.1600 | 0.1967 (−1.8%) | 0.1863 (+2.2%) |
| `vitl.scale.s0` | 0.2427 | 0.1603 | 0.1972 | 0.1854 (+1.7%) |
| `vitl.scalar.s0` | 0.2443 | 0.1653 | 0.2009 | 0.1853 (+1.7%) |
| A.vitb | 0.2048 | 0.1866 | 0.1955 | 0.1669 |
| V4-A1 | 0.1913 | 0.1973 | 0.1943 | 0.2398 |
| MoGe-3 ViT-L | 0.2283 | 0.1747 | 0.1997 | 0.1803 |
| MoGe-3 ViT-G | 0.2627 | 0.1503 | 0.1987 | 0.1972 |
| UniDepth V2 ViT-L14 | 0.4379 | 0.1836 | 0.2835 | 0.2271 |
| DA3 Metric Large | not applicable | not applicable | n/a | 0.1576 |
| Metric3D V2 ViT-L | not applicable | not applicable | n/a | 0.1735 |

Paired intervals for the selected calibration are **not available**. The campaign's `paired.csv` returns `ok: False` with "ddad_reserved: insufficient independently grouped scenes" (`_v5_followup_20261213/paired.csv`). Aligned AbsRel is identical to four decimals across all calibration variants, as expected when a global scalar is the only change.

### 7.4 Follow-up 2 reserved (KITTI 652 images, 28 drive clusters; GSO 1,030 images)

| Model | KITTI raw, unknown | KITTI raw, known | KITTI aligned, unknown | GSO aligned, unknown | Median pred/GT, KITTI unknown |
|---|---:|---:|---:|---:|---:|
| A.vitl (pretrained) | **0.1128** | 0.0952 | 0.0489 | 0.0158 | 0.908 |
| V5 calibration reference (`vitl.scale.s1`) | 0.1266 | 0.1095 | 0.0489 | 0.0158 | 0.887 |
| **`vitl.decoder.w0411` (selected)** | 0.1472 | 0.1294 | 0.0489 | 0.0158 | **0.864** |
| `vitl.joint.w0415` | 0.1423 | 0.1250 | 0.0489 | 0.0158 | 0.869 |
| `vitl.lora.w0267` | 0.1410 | 0.1238 | 0.0488 | 0.0158 | 0.870 |
| A.vitb | 0.1458 | 0.0947 | 0.0565 | 0.0190 | 0.867 |
| **V4-A1** | **0.0981** | **0.0789** | 0.0565 | 0.0190 | 0.934 |
| MoGe-3 ViT-L | 0.1189 | 0.1084 | 0.0479 | 0.0154 | 0.893 |
| MoGe-3 ViT-G | 0.1164 | 0.0732 | 0.0436 | 0.0126 | 0.907 |
| UniDepth V2 ViT-L14 | 0.0977 | 0.0633 | 0.0518 | 0.0341 | 1.079 |
| DA3 Metric Large | not applicable | 0.0976 | n/a | 0.0313 (known) | 0.943 (known) |
| Metric3D V2 ViT-L | not applicable | 0.0515 | n/a | 0.0228 (known) | 1.002 (known) |

KITTI decoder vs pretrained (paired, from `FINAL_REPORT.md`): **+30.52%**, 95% CI +25.40% to +35.68%. Decoder vs calibration reference: +16.32% (CI +13.95% to +18.67%). Decoder vs pretrained on the aligned metric: +0.02% (CI −0.02% to +0.07%).

Additional decoder-versus-pretrained KITTI metrics (unknown camera, recomputed from `reports/v5_followup_closeout/accuracy.csv`): RMSE 3.78 vs 3.28 m (+15.2%); SqRel 0.564 vs 0.416 (+35.6%); δ₁ 0.778 vs 0.881; edge AbsRel 0.175 vs 0.147 (+18.8%); normal error essentially unchanged (36.75° vs 36.75°).

The GSO raw values are archive-scale diagnostics with no metric unit in the publisher's protocol. Only the aligned GSO comparisons should be used for shape claims.

### 7.5 Frontier and efficiency measurements

Batch-one latency on RTX 3090 (`consolidated/inference.csv`; follow-up profiles; original profiles in parentheses). The "common" protocol uses 1,800 tokens unless noted. These are Lambda measurements and must not be compared with unlike hardware.

| Model | Parameters | Latency median ms | Peak VRAM GiB | Internal grid |
|---|---:|---:|---:|---|
| A.vitb | 104,743,592 | 42.79 (42.40) | 1.12 | 518×686 |
| V4-A1 | 104,849,719 | 42.53 (42.15) | 1.13 | 518×686 |
| A.vitl | 330,901,544 | 66.20 (66.51) | 2.38 | 518×686 |
| `vitl.decoder.w0411` | 331,041,463 | 66.05 | 1.78 | 518×686 |
| `vitl.joint.w0415` | 331,041,463 | 67.38 | 1.78 | 518×686 |
| `vitl.lora.w0267` | 331,041,463 | 66.54 | 1.75 | 518×686 |
| MoGe-3 ViT-L | 370,284,393 | 306.22 (275.07) | 1.96 | 518×686 |
| MoGe-3 ViT-G | 1,250,741,129 | 613.97 (582.92) | 5.91 | 518×686 |
| UniDepth V2 ViT-L14 | 353,831,043 | 62.80 | 2.70 | 532×700 |
| DA3 Metric Large | not measured | not measured | not measured | — |
| Metric3D V2 ViT-L | not measured | not measured | not measured | — |

V4-A1 and A.vitb have the same latency to within about 1% on the same hardware, so calibration adds no measurable runtime cost.

### 7.6 Other measured quantities

**Scale behavior.** Mean metric bias over the five original domains (unknown camera, recomputed from `_v5_recovery/accuracy.csv`): A.vitl −0.059; H.vitl.affine −0.050; G.vitl.s0.lora **+0.129**; B.vitl +0.377; F.vitl +0.383; V4-A1 +0.063. Per-domain bias for the V5 winner is +0.057 (NYU), −0.005 (DIODE-in), +0.120 (DIODE-out), +0.101 (iBims), +0.196 (ETH3D). Pretrained is −0.043, −0.156, +0.045, −0.069, −0.016 (`_v5_recovery/accuracy.csv`).

**Boundary and normal metrics** (recomputed from `_v5_recovery/accuracy.csv`, five-domain arithmetic mean, unknown camera): edge AbsRel A.vitl 0.272; H.vitl.affine 0.260; G.vitl.s0.lora **0.342** (+25.7%); B.vitl 0.602; F.vitl 0.713. Edge F1: A.vitl 0.308; G.lora 0.275. These boundary numbers are computed on raw predictions, so part of the increase may reflect the scale bias. Aligned boundary metrics are not in the archive.

**Invalid predictions and coverage.** The recovery reports 707 complete cells, 23 incomplete cells with documented failed predictions, and 20 camera-inapplicable cells (`_v5_recovery/REPORT.md`). `image_failures.csv` contains 147 rows (66 original, 81 recovery). The largest counts are `F.vitl.s0` 48, `B.vitl.s0` 32, `E.vitl.s0` 25, `F.vitb.s2` 24.

### 7.7 Paired comparisons with the campaign's own statistics

| Comparison | Metric | Point | 95% CI | Source |
|---|---|---:|---|---|
| Decoder vs A.vitl (KITTI, unknown) | AbsRel | +30.52% | +25.40% to +35.68% | `FINAL_REPORT.md` |
| Decoder vs A.vitl (GSO, unknown) | AbsRel (archive scale) | −1.82% | −1.85% to −1.80% | `FINAL_REPORT.md` |
| Decoder vs A.vitl (GSO aligned) | aligned | −0.02% | −0.05% to +0.01% | `FINAL_REPORT.md` |
| G.lora vs A.vitl (reserved, iBims and ETH3D) | AbsRel | +58.2% | +31.5% to +91.2% | `_v5_recovery/REPORT.md` |
| G.lora vs A.vitl (historical) | AbsRel | +12.1% | +4.6% to +17.7% | `_v5_recovery/FINDINGS.md` |
| V4-A1 vs A.vitb (KITTI, unknown) | AbsRel | −32.7% | −36.2% to −28.8% | `paper/analysis/FINDINGS.md` |
| V4-A1 vs A.vitb (KITTI, unknown, excluding clone drives) | AbsRel | −32.7% | −36.3% to −28.5% | same |
| V4-A1 vs A.vitb (ETH3D, unknown) | AbsRel | +115.1% | +74.5% to +180.5% | same |
| V4-A1 vs A.vitb (NYU, **native**) | AbsRel | −20.0% | −23.1% to −16.4% | same (see §12 contradiction note) |

### 7.8 Conclusions about benefit over the pretrained backbone

- **Raw metric accuracy on real outdoor data:** no V5 variant improves on pretrained MoGe-2 ViT-L. The selected decoder is 30.5% worse on KITTI, and the calibration reference is 12.2% worse (unknown camera).
- **Shape:** aligned metrics are unchanged within the reported intervals. The original G.lora arm improves aligned shape by about 2% in the composite, but its boundary and bias errors increase.
- **Indoor and synthetic:** the confirmation cohort improves by 4.4%, with wide uncertainty (Section 8, C-7). Synthetic and indoor cohorts are the data used to select the model.
- **Best descriptive V5 result:** the scalar and affine calibration baselines are marginally better than pretrained on raw composites, but they are not consistently better on reserved data.

---

## 8. Confirmed failure modes

Status legend. **Confirmed**: shown by data or code in this session or cited receipt. **Strongly supported**: consistent multi-source evidence, not isolated. **Weakly supported**: single source or plausible inference. **Unknown**: no evidence either way.

### 8.1 Confirmed problems

| ID | Problem and evidence | Repaired in active code? |
|---|---|---|
| C-1 | **Metric-scale bias with domain-dependent sign.** KITTI median pred/GT scale 0.908 (pretrained) → 0.864 (decoder); ETH3D bias +0.196 (V5 winner) and +0.263 (V4-A1); DIODE-outdoor bias +0.045 (pretrained) → +0.120 (winner). (`FINAL_REPORT.md`; `_v5_recovery/accuracy.csv`) | No. The follow-up bounded correction (B_g = 0.25) limits the magnitude, not the sign. |
| C-2 | **Global scale adaptation degrades raw error while aligned shape is unchanged.** KITTI aligned 0.0489 for pretrained, calibration, decoder, joint, LoRA (Section 7.4). Raw error rises by 12–30%. (`FINAL_REPORT.md`) | No. |
| C-3 | **Conventional fine-tuning (B) destroys geometry.** B.vitl raw +182.8% (composite), aligned +28.2%, edge AbsRel +121% (recomputed). Reserved iBims-1 +234.8% raw (`_v5_recovery/FINDINGS.md`) | No. Retained as a negative control. |
| C-4 | **Known-camera collapse for ungated, uncentered, or unanchored heads.** D.vitb.s0 DIODE-indoor known raw 35.08; E.vitb.s0 known composite 16.07; B.vitb.s0 DIODE-indoor 3.84. Unknown-camera values for the same arms are normal. (`_v5_recovery/accuracy.csv`) | No. Root cause unknown (C-5 hypotheses). |
| C-5 | **Camera conditioning is not robust to the training distribution.** Not directly tested. The collapse appears only with known intrinsics and only in arms whose heads read camera features. | No. |
| C-6 | **Selection uses the confirmation cohort for admission, ranking, and final selection.** `followup.py::select` ranks finalists by `score(confirmation)`; `followup_window.py::shortlist` ranks by confirmation point; 439 of 531 windows qualify. The closeout calls the cohort "untouched," which is inaccurate. (`followup.py` L285; `followup_window.py` L119–137) | No. Documented as a limitation in `FINAL_REPORT.md` ("confirmation results were used to select among hundreds of trials"). |
| C-7 | **Confirmation and development are small and correlated.** 36 images per domain (50 and 63 for NYU), 2 scene groups per domain (4 for NYU); Pearson r = 0.91 between development and confirmation point estimates across 439 qualifiers; the selected candidate's paired CI is [−8.9%, −1.7%]. (`_v5_followup_vitl_fullwindow/sustained/*/result.json`; recomputed correlation) | No. |
| C-8 | **Clone-level provenance overlap with reserved KITTI.** VKITTI2 Scene01 (pilot, 900 rows in A1 training) maps to KITTI drive `2011_09_26_drive_0009`, which has 24 images in the reserved archive. Scene06 and Scene18 (confirmation) map to drives not in the archive. The follow-up's exact-RGB check cannot detect clones. (`benchmarks/consolidated/kitti_clone_exposure.csv`) | No. Sensitivity analysis excludes the mapped drives and leaves the KITTI result essentially unchanged (A1: −32.5% vs −32.7%). |
| C-9 | **Near-duplicate candidates between training and evaluation roles.** `_v5/data_manifest.json` lists 50 candidate pairs, of which five have non-zero counts: DIODE-train vs DIODE-indoor dev 13; DIODE-train vs DIODE-outdoor test 2; DIODE-train vs ETH3D-final 2; Hypersim-train vs DIODE-indoor dev 1; TartanAir-train vs DIODE-indoor test 3. The policy checks exact decoded RGB identity only. | No. Candidate pairs are not individually verified. |
| C-10 | **ViT-L train/eval token mismatch.** `train.py` L288 uses `recipe.tokens` = 2,400 for ViT-L; `worker.py` L125 uses 1,800 for the common protocol and 3,600 for native. The anchor is also computed at 2,400 tokens. | No. Effect on results unmeasured. |
| C-11 | **Invalid predictions from the base solver, not precision.** E.vitb.s0 on ETH3D row 211: negative focal (−0.0039 campaign FP16, −0.0050 FP32) and 3,825 (campaign) or 3,812 (FP32) pixels with z ≤ 0, leaving 14,187 (FP16) or 14,134 (FP32) of 1,538,740 GT pixels invalid. F.vitb.s0 on DIODE-outdoor row 362 (known camera): 113 pixels with z ≤ 0 and focal 1.39; 386 (FP16) or 382 (FP32) invalid GT pixels. (`_v5_recovery/precision_diagnostic.json`) | Partly. Retry and reporting exist (`image_failures.csv`, `failure_sensitivity.csv`). The solver failure is not fixed. |
| C-12 | **Training instability with clipping saturated.** Original G.vitl: median pre-clip gradient norm 11.29 (max 156.26), every logged sample above the clip threshold 1.0. LoRA: median 8.07 (max 17.83). (`_v5_recovery/FINDINGS.md`) | Partly. Follow-up lowers the learning rates and clip threshold (0.5) and uses constant schedules. |
| C-13 | **Early saturation in the follow-up.** 402 of 439 qualifying windows selected step 128 (of up to 2,048). Development plateau is reached quickly; more optimization does not help. (`_v5_followup_vitl_fullwindow/window_shortlist.json`; recomputed selected-step histogram) | No. Interpreted as weakly-supported overfitting or objective mismatch (§8.2). |
| C-14 | **Duplicated records counted as candidates.** `vitl.sustained` in follow-up 1 is identical to `vitl.scale.s0` (ViT-L, same eligible score 0.185632). `vitl.decoder.w0416` duplicates `vitl.decoder.w0411` (dev −4.23%, conf −4.39%, same selected step). | No. |
| C-15 | **Benchmark inconsistency for MoGe-3 ViT-L on DIODE indoor.** V4 reports 0.2305 (common, unknown, 325 images) and V5 reports 0.2142 for the same checkpoint and image set. MoGe-2 ViT-B agrees exactly across campaigns (for example NYU 0.1050 and DIODE-in 0.1930). The MoGe-3 adapter path differs between campaigns. (`consolidated/accuracy.csv`, `_v5_recovery/accuracy.csv`) | No. |
| C-16 | **Winner not reproducible from committed code.** The full-window selection (`513aec99`) requires uncommitted `followup_window.py`, `followup_training.py`, `followup.py`, `followup_data.py`, `followup_final.py`, `followup_smoke.py` changes. HEAD (`7b1a972a`) produces a different code digest. | No. Requires committing the working tree. |
| C-17 | **Documentation states a different protocol than the table.** `paper/analysis/FINDINGS.md` header says "common-input" but NYU and DIODE values are native (NYU −20.0% native vs −16.7% common; DIODE-indoor −10.5% native vs −12.2% common). | No. |
| C-18 | **Boundary and normal metrics exist in receipts but not in consolidated tables.** `edge_abs_rel` is present in 1,861 raw receipt files, and `_v5_recovery/accuracy.csv` includes edge F1 and normal error. `consolidated/accuracy.csv` has zero `edge_abs_rel` entries. | No. |
| C-19 | **Pretraining overlap is not measured.** MoGe-2 known intersection includes Hypersim; UniDepth V2 includes TartanAir (`_v5/data_manifest.json` `pretraining_overlap`). The follow-up uses Hypersim as a selection domain, and MoGe-2 is known to have trained on Hypersim, so Hypersim scores are not independent of the initialization's pretraining. | No. Documented as "not established." |
| C-20 | **Paired interval unavailable for DDAD (and one scene group for iBims-1).** Scene grouping is absent, so the campaign cannot report a scene-resampled interval for those domains. (`_v5_followup_20261213/paired.csv`; `FINDINGS.md`) | No. |

### 8.2 Strongly supported hypotheses

| ID | Hypothesis | Support |
|---|---|---|
| H-1 | V5 raw losses are dominated by scale, not shape. | Aligned metrics unchanged while raw rises (C-2). Composite raw +28.7% vs aligned −2.0% (G.lora). |
| H-2 | A single global scalar cannot correct the bias because the sign differs across domains. | KITTI negative, ETH3D positive for both V5 and V4-A1 (C-1). |
| H-3 | Indoor and synthetic selection data do not represent outdoor geometry. | Confirmation gains of −4.4% coexist with KITTI +30.5%. Selection domains are indoor (NYU, DIODE-indoor, Hypersim), synthetic outdoor (VKITTI2), and real outdoor only through DIODE-outdoor (C-7). |
| H-4 | Small, correlated selection cohorts overstate gains. | r = 0.91 and 2-scene domains (C-7); winner's advantage over median qualifier only about one point. |
| H-5 | A teacher is not the right target for outdoor scale. | MoGe-3 ViT-L is worse than MoGe-2 ViT-L on KITTI (0.1189 vs 0.1128) and on the reserved composite (0.1626 vs 0.1608). |

### 8.3 Weakly supported hypotheses

| ID | Hypothesis | Basis and what would test it |
|---|---|---|
| W-1 | Part of the ViT-L regression is due to the token mismatch (C-10). | Unmeasured. Test with E1 in Section 14. |
| W-2 | The relative-error loss in the follow-up (D̂/g − 1) penalizes over- and under-estimation asymmetrically and so biases the scale. | Analytical asymmetry only (under-estimation bounded at −1, over-estimation unbounded). Test with E4. |
| W-3 | Boundary degradation in the V5 winner is mostly the scale bias, not shape. | Edge AbsRel is raw-scale, and the bias is +0.13. Test with E9. |
| W-4 | Known-camera collapse (C-4) arises from camera features outside the training range. | Plausible, untested. Test with E3. |
| W-5 | The affine inverse-depth baseline (H) improves raw error on indoor and outdoor domains by reducing scale error but damages shape on ETH3D. | Raw −11.9% on DIODE-in, aligned +54% on ETH3D (recomputed). |
| W-6 | The global head is structurally limited to one scalar per image, so it cannot express bimodal scale ambiguity. | Theoretical. Test with E7. |

### 8.4 Unknown

- Whether the V5 winner's boundary degradation survives a fixed scale.
- Whether the token mismatch changes ViT-L results (C-10).
- Whether `E.vitl.s0` and `E.vitb.s0` would stabilize with the token fix.
- How much pretraining data overlaps with KITTI, GSO, HAMMER, DDAD, iBims-1, and ETH3D.
- Whether the KITTI decoder regression survives a fresh real outdoor cohort.
- Whether V4-A1's known-camera failure on HAMMER (raw 0.344 vs 0.187 for A.vitb, recomputed) is general.
- Why training was drained at 41.1 h (§5).

---

## 9. Previously attempted solutions

| Attempt | Hypothesis | Result | Keep, revise, or reject |
|---|---|---|---|
| V2 ratio queries | Distance-conditioned responses recover metric depth with shared computation | Modest gains; DIODE-outdoor near 0.5 | Keep as a representation reference (AGENTS requires preserving it) |
| V3 direct log-depth + augmentation | Drop ratio representation; zoom augmentation fixes focal confounding | Internal validation 0.2305 geomean; DirectDepth best | Keep the augmentation audit findings |
| V4 A1 (global calibration) | A zero-initialized bounded global correction removes most metric scale bias of the frozen student | KITTI −32.7% (unknown), −16.7% (known); ETH3D +115% | **Keep as lead baseline** for calibration; validate on fresh data |
| V4 A-series campaign candidates | Local heads, teacher-distilled corrections | Not selected (receipts only) | Reject for now |
| V5 B (conventional fine-tuning) | Full adaptation under teacher and metric supervision | Raw +183% composite, aligned +28%, edge +121% | Reject; keep as a control |
| V5 C, D, E, Eraw | Global, ungated local, gated local, uncentered local | Known-camera collapses (D, E); E incomplete on ViT-L | Reject D and Eraw; revisit E only with the token fix and fresh data |
| V5 F, G, Gshared | Separate or shared teacher evidence and gating | F ViT-L raw +190% composite; G ViT-B 0.2535 (lower than F ViT-B 0.2605) | Keep G gate and preservation ideas as research directions; reject as currently implemented |
| V5 H (scalar, affine) | Post-hoc calibration without network training | Scalar: neutral. Affine: −2% raw, +10% aligned, ETH3D +21% | Keep scalar as a control; affine is a plausible but unsupported candidate |
| V5 main | Longer optimization of the dev-selected arm | Plateau; no gain over parent | Reject |
| Follow-up 1 scalar | Single image-level correction | No passing ViT-L candidate | Reject |
| Follow-up 1 scale | Image-conditioned bounded global correction | Passed gating; HAMMER/DDAD −1.8% (unknown) with no paired interval | Keep as the cheapest candidate; validate on fresh outdoor data |
| Follow-up 1 scale_local | Gated local correction on top of scale | Failed confirmation | Reject for now |
| Follow-up 1 sustained | Longer scale calibration | No gain (duplicate) | Reject |
| Follow-up 2 decoder | Decoder adaptation beyond calibration | Selected by confirmation; KITTI +30.5% | Reject for real outdoor; keep as negative control |
| Follow-up 2 LoRA and joint | Lower-capacity backbone adaptation | Similar to decoder on KITTI (+25%, +26%) | Reject for real outdoor |
| Follow-up 2 full-window selection | More trials find a better adaptation | Winner's curse: best confirmation only ~1 point above median | Reject the selection protocol (C-6) |

---

## 10. Lambda artifact and checkpoint inventory

All paths are relative to `DepthModelMax_Research/`. Sizes are bytes from `ls -l`. "Hash" records whether I recomputed the SHA-256 in this session (`shasum -a 256`), or whether it was verified only by the archive-wide manifest (`manifests/SHA256SUMS`, which passed all 9,784 entries).

| Path | Bytes | Architecture and content | Optimizer state | Training history (source) | Benchmarks | Inference | Resumable | Source implementation | External deps | Hash |
|---|---:|---|---|---|---|---|---|---|---|---|
| `models/v4_a1/export/model.pt` | 419,488,335 | MoGe-2 ViT-B + A1 global calibration | no | 750-step best of 1,250-step run; 0.276 worker GPU-h (`FINDINGS.md`) | §7 | yes; clean-process verification passed | no (export) | `v4/gpsd.py`, `estimators.py` (in `models/v5_continuation/depthModelMax/v4` and `cloud/source`) | `moge`, torch | recomputed `07305eae…` matches roster |
| `models/v4_a1/pretrained/model.pt` | 419,110,160 | MoGe-2 ViT-B pinned unmodified | no | n/a | A0 | yes | n/a | registry | `moge` | recomputed `16b8110e…` matches registry |
| `models/v4_a1/training/ckpt/best.pt` | 419,542,285 | A1 step 750 weights | no (0 optimizer entries) | selected best | | yes | warm start only (new optimizer) | `v4` | `moge` | recomputed `61d9b5b6…` matches sidecar |
| `models/v4_a1/training/ckpt/latest.pt` | 420,413,579 | A1 step 1,250, AdamW + RNG | yes (8 entries) | scheduled end | | yes | yes, with cloud README procedure | `v4` | `moge`, torch 2.9.1+cu128 | manifest only |
| `models/v4_a1/training/ckpt/latest.pt.prev` | 420,413,579 | A1 step 1,250 (previous) | yes | | | yes | yes | | | manifest only |
| `models/v5_continuation/exports/A.vitl/model.pt` | 1,323,815,904 | MoGe-2 ViT-L unmodified (efficiency role) | no | n/a | §7 | yes, parity 0.0 | no | `standalone.py`, `decomposition.py`, `estimators.py`, `gpsd_model.py` | `moge` | recomputed `280741fd…` matches registry |
| `models/v5_continuation/exports/vitl.decoder.w0411/model.pt` | 1,324,351,023 | Full MoGe-2 ViT-L + decoder adaptation + global head (accuracy role) | no | step 128 selected from 512 | §7.4 | yes, parity 0.0 | no | as above | `moge` | recomputed `7e4cb48f…` matches manifest |
| `models/v5_continuation/exports/vitl.scale.s1/model.pt` | 1,324,351,023 | MoGe-2 ViT-L + global head only (calibration reference) | no | step 192 | §7.3–7.4 | yes, parity 0.0 | no | as above | `moge` | manifest only |
| `models/v5_continuation/checkpoints/vitl.decoder.w0411/best.pt` | 157,196,255 | Trainable decoder + heads, selected step 128 | yes (AdamW) | 512 steps, seed 26, latest step 512 | dev −4.23%, conf −4.39% | no (use export) | yes (via `resume.py --checkpoint best`) | `followup_training.py` (archived `depthModelMax/v5`) | `moge`, torch | recomputed `5d0f7c85…` matches roster |
| `…/vitl.decoder.w0411/latest.pt` | 157,197,387 | same, step 512 | yes | | | no | yes (default `--checkpoint latest`) | same | same | manifest only |
| `models/v5_continuation/checkpoints/vitl.decoder.w0528/best.pt` | 157,192,095 | Decoder, parent `w0526`, selected step 128 of 896 | yes | 768 new steps, plateau | dev −4.21%, conf −3.22% | no | yes | same | same | recomputed `bf4d5b99…` matches manifest |
| `…/vitl.decoder.w0528/latest.pt` | 157,197,451 | same, step 896 | yes | | | no | yes | same | same | manifest only |
| `models/v5_continuation/checkpoints/vitl.joint.w0415/best.pt` | 158,778,463 | Decoder + LoRA, selected step 128 | yes | 512 steps, seed 26 | dev −4.20%, conf −4.16% | no | yes | same | same | sidecar and roster `0baee018…` (not recomputed) |
| `…/vitl.joint.w0415/latest.pt` | 158,779,659 | same, step 512 | yes | | | no | yes | same | same | manifest only |
| `models/v5_continuation/checkpoints/vitl.joint.w0530/best.pt` | 158,773,983 | Joint, parent `w0529`, selected step 128 of 896 | yes | 768 new steps | dev −4.04%, conf −3.00% | no | yes | same | same | recomputed `24152e48…` matches manifest |
| `…/vitl.joint.w0530/latest.pt` | 158,779,723 | same, step 896 | yes | | | no | yes | same | same | manifest only |
| `models/v5_continuation/checkpoints/vitl.lora.w0267/best.pt` | 3,272,675 | LoRA 131,072 + heads, selected step 256 of 512, seed 17 | yes | 512 steps | dev −4.51%, conf −4.25% | no (LoRA merge at load, `followup_final.py::load`) | yes | same | same | recomputed `d44fcd4e…` matches roster |
| `…/vitl.lora.w0267/latest.pt` | 3,273,135 | same, step 512 | yes | | | no | yes | same | same | manifest only |
| `models/v5_continuation/checkpoints/vitl.scale.s1/best.pt` | 1,690,371 | Global head only (139,919 parameters), selected step 192, seed 1 | yes | 192 pilot steps | dev −3.49%, conf −2.70% | no (use export) | yes | same | same | recomputed `248b6a03…` matches roster |
| `…/vitl.scale.s1/latest.pt` | 1,690,767 | same | yes | | | no | yes | same | same | manifest only |
| `models/v5_continuation/hf_cache/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/b135031b…/model.pt` | 1,323,815,904 | Pinned MoGe-2 ViT-L (`moge2_vitl_normal`) | no | n/a | n/a | yes | n/a | official `moge` | `moge` | recomputed `280741fd…` matches registry |

Notes:

- **Original V5 student weights are not packaged.** The archive has no weights for `G.vitl.s0`, `G.vitl.s0.lora`, `B.*`, `E.*`, `F.*`, `H.*`, or `main.*`. These arms exist only as receipts in `benchmarks/raw/_v5/` and `_v5_recovery/`, and their checkpoints remain on Lambda, so they cannot be re-evaluated locally.
- **Follow-up candidates not in the archive:** the 531 windows except the six packaged. Their checkpoints remain on Lambda.
- **Checkpoint file formats.** Follow-up checkpoints are dictionaries with keys `heads`, `adapted` (decoder or LoRA weights, when applicable), `optimizer`, `spec`, `seed`, `step`, `validation`, `images_processed`, `rejected_images`, `unproductive`, `origin_step` (`followup_training.py` L295–299). The file size (about 3 × trainable parameters × 4 bytes) confirms the optimizer buffers are included.
- **Loading.** The code uses `torch.load(..., weights_only=True)` throughout (`models.py`, `resume.py`, `followup_final.py`), and the export verifies its own manifest before use.
- **Missing from the package.** (1) The `moge` source at the pinned commit `74fbce05…` (`cloud/environment/requirements-core.txt`, `resume.json`). (2) DA3, UniDepth, and Metric3D upstream source trees (`local_source` paths under `runs/_v5/upstream`). (3) The MoGe-3 teacher checkpoint and cache. (4) Datasets (by design). (5) `cloud/source` lacks `v4/frontier.py` present in the campaign code.
- **Export contents.** Each export includes `__pycache__` `.pyc` files for CPython 3.10 (`models/v4_a1/export/artifact_manifest.json`). They are harmless but unnecessary.

### 10.1 Which model should start future experiments?

Based on the evidence:

1. **ViT-L reference and anchor:** `models/v5_continuation/exports/A.vitl/model.pt` (unmodified MoGe-2 ViT-L, verified). It is the baseline that every V5 result is measured against, On the reserved composite it ties `H.vitl.scalar` (0.1185 vs 0.1182) and beats every adapted ViT-L option.
2. **ViT-B calibration candidate:** `models/v4_a1/export/model.pt` (A1). It is the only archived model with a reproduced raw improvement on real outdoor data (KITTI), but it is non-general (ETH3D, HAMMER-known).
3. **Calibration-only ViT-L:** `checkpoints/vitl.scale.s1/best.pt` (139,919 parameters; the cheapest V5 correction). It is marginally better than pretrained on HAMMER and DDAD in the unknown-camera protocol (−1.8%) but worse on KITTI (+12.2%). Use only as a control.
4. **Do not start from** the decoder, LoRA, joint, or sustained checkpoints for real outdoor work. They are negative controls, and their selection is contaminated (C-6, C-7).

---

## 11. Dataset inventory

### 11.1 Roles and status

| Dataset | Role in V4 / V5 | Size documented | Local presence | Fresh for new claims? | Notes |
|---|---|---|---|---|---|
| NYU Depth V2 (Ultralytics PNG) | Original training (686 rows after guard, 52 scenes), development (76, 6 blocks), historical test (654, 57 scenes) | 0.45 GB archive (`v4/datasets.py`) | none | **No** (train and test used) | Scene grouping is a cache-block proxy; guard band of 5 indices (`_v5/data_manifest.json`) |
| DIODE | Training (indoor 6,746 + outdoor 15,411 rows in original V5; follow-up 4,715 + 9,172), development (300 + 300), historical test (indoor 325, outdoor 446) | val 2.8 GB; train 86.8 GB streamed (`v4/datasets.py`) | none | **No** | 17 training scenes; development uses 1 scene each; test uses 3 scenes each |
| Hypersim | Original training (2,000 rows, 40 scenes); development (250); follow-up pilot and confirmation (36 each) | 6.0 GB estimate | none | **No** | Nominal camera conversion, "approximate" (`data.py` L307). Known MoGe-2 intersection (C-19) |
| Virtual KITTI 2 | Original training (2,590 rows, 4 scenes); development (300); follow-up pilot Scene01, Scene02, confirmation Scene06, Scene18 | 15.7 GB estimate, stride 5 | none | **No** | Clone mapping to KITTI drives (C-8) |
| TartanAir (left RGB/depth subset) | Original training only (3,224 rows, 2 environments) | 20.9 GB downloaded on Lambda (`_v5/download_ledger.json`) | none | **No** | Known UniDepth V2 intersection; excluded from follow-ups |
| iBims-1 (`iBims-1.zip`) | Original reserved (100 rows, 1 scene group) | 641 MB (stat) | none | **No** (exposed) | `lab_11` skewed intrinsics excluded from known camera (§12 notes) |
| ETH3D (`ETH3D.zip`) | Original reserved (454 rows, 13 scenes) | 641 MB | none | **No** (exposed) | Row 211 failure in E.vitb (C-11) |
| KITTI (`KITTI.zip`) | Follow-up 2 reserved (652 rows, 28 drives) | 665 MB | none | **No** (exposed, final evaluation done) | Drive 0009 has clones in pilot (C-8) |
| GSO (`GSO.zip`) | Follow-up 2 reserved (1,030 objects); archive-scale raw only | 665 MB | none | **No** (exposed) | Aligned metrics only for shape |
| HAMMER (`HAMMER.zip`) | Follow-up 1 reserved (775 rows) | 664 MB | none | **No** (exposed) | Used in follow-up 1 selection and final |
| DDAD (`DDAD.zip`) | Follow-up 1 reserved (1,000 rows); no scene grouping | 664 MB | none | **No** (exposed) | No independent scene groups (C-20) |

Archive sizes are the `stat` byte counts recorded in `benchmarks/raw/_v5_followup_vitl_fullwindow/protocol.json`. The four follow-up archives (KITTI, GSO, HAMMER, DDAD) are all about 664.5 MB, and the iBims-1 and ETH3D archives differ by 2 bytes. Sizes this close are unusual but plausible for similarly-encoded zip files. The SHA-256 values in the protocol are the authoritative identity check, and they differ.

### 11.2 Depth conventions and camera conventions

- NYU: planar metres from millimetre PNG (`data.py` L305).
- DIODE: official reprojection depth in metres with supplied validity mask (`data.py` L306).
- Hypersim: Euclidean-to-planar conversion with nominal camera (approximate, `data.py` L307).
- Virtual KITTI 2: planar metres from centimetre PNG (`data.py` L308).
- TartanAir: official left-camera planar metres, sky and far depth excluded above 80 m (`data.py` L309).
- iBims-1 and ETH3D (MoGe archive): log-coded planar metric z, 0 or 65,535 invalid (`data_manifest.json`).
- Depth ranges used for scoring: NYU [0.001, 10] m; DIODE [0.1, 300] m (indoor [0.1, 50]); Hypersim [0.05, 60]; VKITTI2 [0.1, 80]; iBims-1 [0.1, 10]; ETH3D [0.1, 100]; KITTI [0.1, 80]; GSO [0.01, 10]; HAMMER [0.1, 10]; DDAD [0.1, 200].
- Intrinsics: iBims-1 and ETH3D provide normalized K. The lab_11 iBims matrix has nonzero skew and is excluded from the known-camera cohort (`_v5_recovery/REPORT.md`).

### 11.3 Overlap and contamination

- Exact decoded-RGB identity: checked across roles, no matches reported (`data_manifest.json` leakage policy; `followup_final.py::freeze_final`).
- Near-duplicates: 50 candidate pairs listed, five with non-zero counts (C-9).
- Clones: VKITTI2 to KITTI (C-8).
- Pretraining: MoGe-2 (Hypersim known; other sets not established), UniDepth V2 (TartanAir known), MoGe-3 (inherits MoGe-2) (C-19).
- NYU: guard band plus cache-block grouping (proxy, V4 audit hypothesis 11 still open).

### 11.4 Deleted after remote training

The archive does not document deletion. The Lambda cache directory `/home/dsarvaiya/vo_max/data` is referenced but not present locally. **Current status on Lambda is unknown.**

### 11.5 Re-acquisition requirements

To reproduce the follow-up protocol, the following would be needed again (the closeout packages cache metadata and identity checks, `models/v5_continuation/README.md`):

- NYU PNG conversion (0.45 GB) and DIODE validation (2.8 GB) for development, plus DIODE train (86.8 GB streamed) for training.
- Hypersim selected frames (6.0 GB estimate) and VKITTI2 (15.7 GB at stride 5).
- Reserved archives from `Ruicheng/monocular-geometry-evaluation` at revision `574610d7…`, pinned by SHA-256 (`followup_window.py::ARCHIVES`, `followup_data.py::FRESH`).

The reserved archives are already exposed, so they should not be used as final test sets again.

### 11.6 Suitability of reserved test data

No reserved set remains fresh for new claims. The NYU and DIODE test sets, iBims-1, ETH3D, KITTI, GSO, HAMMER, and DDAD have all produced decisions. Hypersim and VKITTI2 have been used for selection, and their overlap with MoGe-2 and KITTI is documented. Any new claim needs a new cohort with group IDs and a pre-registered protocol.

### 11.7 Candidate small subsets for MacBook experiments

Nothing has been downloaded. Candidates, with the caveats that apply:

- **Synthetic and smoke tests:** generated images with known geometry (no download). Use for correctness only.
- **Smoke-level real images (historical, not fresh):** a few images from the NYU PNG archive (0.45 GB) for pipeline and numerical checks only. The archive has been used for training and selection, so any metric from it is diagnostic.
- **Fresh real outdoor and indoor data (needed):** the closeout recommends Waymo Perception for real outdoor development, with group IDs, documented calibration, and licence review. Its size and access terms are **not verified here**. Other candidates would need the same checks.

### 11.8 Acquisition strategy under the 30 GB limit

`AGENTS.md` §4 sets a hard 30 GB limit for new bytes and a 25 GB working target. Proposed budget (all estimates; verify each listing before download):

| Item | Allowance | Notes |
|---|---:|---|
| New dataset archive downloads | ≤ 12 GB | One selective subset per dataset, with a byte limit enforced during transfer |
| Extraction peak (archive + extracted copy) | ≤ 6 GB | Delete the archive after verified extraction |
| Derived caches (RGB, depth, features) | ≤ 5 GB | Feature caches for the scale head only (E1, E7) |
| Checkpoints and outputs | ≤ 2 GB | Keep only scientifically necessary checkpoints, with hashes |
| Margin | ≥ 5 GB | Required by `AGENTS.md`; do not consume |
| Existing archive weights | 0 GB new | `A.vitl` and `A1` are already local and excluded from the cap as research evidence (verify with the ledger) |

Track a download ledger in the campaign folder with source, expected and actual sizes, checksums, and cleanup status. Do not start a download without a byte limit.

---

## 12. MacBook feasibility

### 12.1 Measured system facts (lightweight inspection)

| Item | Value | Method |
|---|---|---|
| Model | Mac17,2 | `sysctl hw.model` |
| CPU | Apple M5, 10 cores; performance cluster 4 cores (6 efficiency cores inferred) | `sysctl machdep.cpu.brand_string`, `hw.ncpu`, `hw.perflevel0.physicalcpu` |
| GPU | Apple M5, 10 cores, Metal 4, built-in display | `system_profiler SPDisplaysDataType` |
| Unified memory | 34,359,738,368 bytes (32 GiB) | `sysctl hw.memsize` |
| Disk (boot volume) | 926 GiB, 614 GiB available | `df -h /` |
| macOS | 26.6.2 (build 25G83) | `sw_vers` |
| Python | 3.9.6 at `/Users/Shared/Code/Globals/globalEnv/bin/python` | `python --version` |
| PyTorch | 2.8.0; torchvision 0.23.0 | `importlib.metadata` (no model load) |
| MPS | `torch.backends.mps.is_built() = True`, `is_available() = True` | `python -c` |
| CUDA | not available | `torch.cuda.is_available() = False` |
| Installed relevant packages | numpy 2.0.2, opencv-python 4.13.0.92, huggingface_hub 0.36.2, safetensors 0.7.0, pillow 11.3.0, matplotlib 3.9.4, scipy 1.13.1, pandas 2.3.3, pytest 8.4.2 | `importlib.metadata` |
| **Not installed** | `moge` (pinned commit `74fbce05…`), `utils3d`, `mmengine`, `unidepth`, `depth_anything_3`, `timm`, `h5py`, `peft`, `xformers` | `importlib.metadata` |
| Local model caches | `~/.cache/huggingface` is 176 KB; no MoGe checkpoints outside the archive | `du` |
| Local datasets | none found at depth ≤ 6 under `/` (shallow search) | `find` |

### 12.2 Estimates for each task (ESTIMATES, NOT MEASUREMENTS)

These are order-of-magnitude estimates from Lambda RTX 3090 measurements and FLOP-scale reasoning. Each must be replaced by a measured smoke test before use.

| Task | Basis | Estimated feasibility on this Mac |
|---|---|---|
| ViT-B inference, single image, 1,800 tokens | 42.8 ms on 3090 | Feasible. Estimated 0.15–0.5 s per image |
| ViT-L inference, single image, 1,800 tokens | 66.2 ms on 3090 | Feasible. Estimated 0.2–0.8 s per image |
| Standalone export inference (`standalone.py`) | same as above plus the `moge` package | Feasible once `moge` is installed. Standalone run needs `--device mps` (default is `cuda:0`) |
| Frozen-backbone calibration (scale head only), effective batch 4 | Encoder forward for four images per step, no backward into the encoder | Feasible. Estimated 1–3 s per step; 192-step pilot in about 3–10 min |
| Decoder training (heads and neck, backbone frozen) | Backward through heads, one anchor forward | Marginal. Estimated 2–7 s per step; 512 steps in 17–60 min per trial |
| LoRA training (last 4 blocks) | Backward through the last 4 blocks | Marginal. Similar to decoder, somewhat slower |
| Joint training | Decoder plus LoRA | Marginal. Comparable to decoder |
| Full conventional ViT-L training | 2.38 s per step at batch 8 on 3090 | Not recommended locally. Estimated 8–30 s per step; 1,240 steps would take many hours. Conflicts with `AGENTS.md` §3 (no foundation-model training locally) |
| Feature caching (neck inputs) | Assumes four intermediate token maps at 1,800 tokens, fp16 | ViT-L about 14.7 MB per image; 500 images about 7.4 GB (within the 25 GB working target). **Unverified: the number of neck input layers in MoGe-2** |

Memory: fp32 weights are 1.32 GB (ViT-L) and 0.42 GB (ViT-B). Activations for batch-one inference are estimated at 1–3 GB. Total use is well under 32 GiB. The 3090 measured peak allocated VRAM of 2.38 GiB for ViT-L inference (Section 7.5).

### 12.3 CUDA-specific assumptions in the code (blockers or risks)

| Location | Assumption | Impact on the Mac |
|---|---|---|
| `v5/followup.py` L98, `v5/recovery.py` L36, `v5/train.py` L394, `v5/worker.py` L370 | Hard-coded `torch.device('cuda:0')` | Blocks execution on MPS |
| `v5/followup.py` L99, `recovery.py` L37, `followup_smoke.py` L45 | `torch.cuda.get_device_properties(device).uuid` for GPU identity | Blocks execution |
| `v4/gpu.py` L25–58 | `nvidia-smi` queries, GPU UUIDs | Blocks GPU locking; must be bypassed by a device-agnostic path |
| `v5/benchmark.py` L198–214 | `torch.cuda.synchronize`, `reset_peak_memory_stats`, `max_memory_allocated`, `get_device_properties().uuid`, `get_device_name` | Timing and VRAM reporting fail on MPS |
| `v5/followup_training.py` L111, L129 | `torch.cuda.is_bf16_supported()` and `torch.autocast(device_type='cuda', ...)` | Autocast on MPS is not the same path; bf16 choice undefined |
| `v5/followup_training.py` L109 | `dtype = torch.float16` for the forward pass | FP16 numerical behavior on MPS not validated |
| `v5/train.py` L149, L179, L244, L309 | `torch.cuda.set_rng_state`, `get_rng_state`, `max_memory_allocated` | Resume and peak-memory logging fail on MPS |
| `v5/train.py` L391 | Refuses to train without CUDA and bf16 | Training blocked by design |
| `v5/followup_final.py` L127, `export.py` L84, `worker.py` L289, L328, L334 | `torch.cuda.empty_cache()` | Likely harmless but must be checked |
| `v5/standalone.py` L11, L21, L43 | Default device `cuda:0`; explicit check for CUDA only | Works with `--device mps` if the rest of the path does |
| `v5/decomposition.py` L69, L90 | fp16 autocast only when `device.type == 'cuda'` | Correct gating; FP32 on MPS |
| `v4/estimators.py` (MoGe path) | Uses `use_fp16` only on CUDA (inferred) | Probably fine |

### 12.4 Likely MPS compatibility issues

- Operators used by the MoGe-2 encoder and neck may not all be implemented on MPS in torch 2.8.0. This must be checked with a smoke test before any experiment.
- `torch.autocast` on MPS supports a subset of dtypes; bf16 and fp16 behavior may differ from CUDA, which changes the reported precision and can alter the invalid-pixel behavior in C-11.
- `torch.linalg` or solver ops used by `recover_focal_shift` may fall back to CPU. This should be logged, as `AGENTS.md` requires.
- No `xformers` on macOS; the upstream code path should be verified with it absent.

### 12.5 Recommendation

Do not run any V5 experiment on the Mac yet. First install or verify the `moge` package at the pinned commit (requires authorization because it changes the shared environment; check compatibility first). Then run a synthetic-input single-image smoke test on CPU and on MPS, logging any fallbacks. Only after that, run ViT-L inference on one image.

---

## 13. Reusable implementation infrastructure

| Function | Path | Purpose | Restrictions |
|---|---|---|---|
| Checkpoint verification | `v5/models.py::verified_checkpoint`, `checkpoint_path`, `prepare_checkpoint` | Pinned MoGe checkpoint identity, SHA-256 and size verification | Refuses mismatches; uses `huggingface_hub` for download (do not call without authorization) |
| Base model load | `v5/models.py::load_base` | Loads MoGe-2 with `weights_only=True` | Requires `moge` package |
| Frontier adapters | `v5/adapters.py` (`MoGe`, `UniDepth`, `DA3Metric`, `Metric3D`, `load_frontier`, `verify_parity`) | Official inference parity and camera transformations | Upstream packages required; DA3 and Metric3D need intrinsics |
| GPSD student | `v4/gpsd.py` (`GPSDStudent`, `CorrectionHeads`, `depth_from_output`, `cam_features_batch`) | Base depth and correction heads | `moge` required |
| Decomposed student | `v5/decomposition.py` (`DecomposedStudent`, `centered_correction`, `supervised_terms`, `teacher_loss`, `training_loss`, `install_lora`, `merge_lora`) | Anchored routing, centering, losses, LoRA | Pure torch |
| Standalone inference | `v5/standalone.py` (`load`, `main`) | Single-image inference from an export without the teacher | Default `--device cuda:0`; pass `--device mps` or `cpu` |
| Export and verification | `v5/export.py`, `v4/integrity.py::export_is_verified`, `v4/export.py` | Packaging and manifest checks | Export must pass clean-process parity |
| Calibration baselines | `v5/calibration.py` (`fit`, `Calibration`) | Scalar and affine inverse-depth fits, training-only | Training pixels only (enforced by `role='train'`) |
| Dataset freezing | `v5/data.py::freeze`, `load_frozen`, `training_splits`, `eval_sets`, `ArchiveSet`; `v5/followup_data.py::freeze_internal`, `freeze_final`, `scene_split` | Scene-grouped cohorts and reserved archives | Archive SHA-256 checks; refuses reserved overlap |
| Benchmark | `v5/benchmark.py::sample`, `pipeline`, `evaluate`, `profile` | Batch-one evaluation and profiling | CUDA-specific timing (§12.3) |
| Metrics | `v2/metrics.py::depth_metrics`, `aligned_metrics`, `boundary_metrics`, `eigen_crop_mask`; `v4/evaluation.py::image_metrics`, `evaluate_set` | AbsRel, SqRel, RMSE, MAE, δ, edges, normals, scale bias | Stateless |
| Paired statistics | `v5/statistics.py::score`, `paired`, `canonical` | Cluster bootstrap with domain weighting | Requires scene grouping; fails closed when unavailable |
| Qualification | `v5/followup_training.py::qualify` | Development and confirmation gates | Thresholds hard-coded in code |
| Adaptation trainer | `v5/followup_training.py::train_variant`, `build`, `restore_adaptation`, `evaluate` | Bounded pretrained adaptation with gating and resume | CUDA-specific autocast (§12.3) |
| Window allocation | `v5/followup_window.py::next_window`, `shortlist`, `TRIALS` | Persistent trial allocation | **Ranks by confirmation (C-6)**; do not reuse as-is |
| Follow-up controller | `v5/followup.py::run`, `schedule`, `select`, `prepare` | Phase control, scheduling, selection | GPU and UUID checks (§12.3); selection flaw (C-6) |
| GPU locks | `v4/gpu.py::acquire`, `snapshot` | Physical GPU ownership | `nvidia-smi` only |
| Process supervision | `v4/scheduler.py::Supervisor`, `child_env`, `job_command` | Child-process control | Linux assumed |
| Checkpoint I/O | `v5/train.py::atomic_save`; `v4/storage.py::load_verified`, `checkpoint_reservation`, `require_space` | Atomic saves with sidecar checksums and disk checks | Good for resume |
| Resume (portable) | `DepthModelMax_Research/models/v5_continuation/resume.py` | Validates cache bytes and code identity, then resumes | Requires CUDA; `code_identity()` must match |
| Recovery | `v5/recovery.py`, `recovery_inputs.py`, `recovery_report.py`, `recovery_audit.py`, `recovery_env.py` | Receipt-based re-evaluation, failure audit, reports | GPU-bound workers |
| Packaging | `scripts/package_v5_continuation.py`, `scripts/finalize_v5_followup.py`, `scripts/report_v5_closeout.py`, `scripts/publish_v5_closeout.sh` | Closeout packaging and reports | Untracked; review before use |
| Monitoring | `scripts/monitor_v5_followup.py`, `scripts/monitor_v5.sh`, `v5/launch.py::monitor` | Progress and GPU dashboards | Read-only |
| Launching | `scripts/train_v5.sh`, `train_v5_followup.sh`, `prepare_v5.sh`, `recover_v5.sh`, `drain_v5_followup.sh` | Detached Lambda execution | **Do not execute on the Mac** (`AGENTS.md` §3) |
| Tests | `depthModelMax/v5/tests/` | Lightweight checks (47 pass) | Run only the selected lightweight tests |

Infrastructure to reuse rather than rewrite: the verified checkpoint loader, the export verifier, the calibration fits, `statistics.paired` (after its scene-group requirement is respected), the metric functions, `atomic_save`, and the portable resume validator.

Infrastructure to fix before reuse: `window.shortlist` and `select` (confirmation ranking); the CUDA-only benchmark timing; the GPU-identity code path for non-CUDA hosts.

---

## 14. Prioritized future experiments

Ranked by expected information gained per unit of compute. Each experiment should first be run as a diagnostic on existing receipts or existing archived checkpoints where possible. Mark any use of exposed reserved data as **diagnostic only**.

### E1. ViT-L token-protocol diagnostic (highest priority, cheap)

- **Evidence.** C-10: ViT-L trained at 2,400 tokens, evaluated at 1,800 and 3,600. A.vitl is evaluated at 1,800 and 3,600 in the archive (`inference.csv`).
- **Hypothesis.** A part of the ViT-L regression, for example for `vitl.decoder.w0411`, `vitl.scale.s1`, and `A.vitl`, comes from the token mismatch and not from the correction itself.
- **Modification.** None to training. Evaluate the three archived checkpoints at 1,800, 2,400, and 3,600 tokens on the same labeled cohort.
- **Dataset.** Any labeled cohort, with exposed sets (DIODE-indoor and NYU test) flagged as diagnostic only. A fresh cohort is preferable.
- **Checkpoint.** `exports/A.vitl`, `exports/vitl.decoder.w0411`, `checkpoints/vitl.scale.s1/best.pt` (needs the head loader).
- **Cost.** Inference only: about 200 images × 3 token counts × 3 models. On the 3090, about 20 minutes. On the Mac, an estimated 1–3 hours (unmeasured).
- **Training.** Not needed.
- **Evaluation.** Raw and aligned AbsRel per token count, paired by image.
- **Success.** A change of more than 5% in raw AbsRel between 1,800 and 2,400 tokens for any checkpoint means the protocol contributes to the reported results.
- **Files.** `v5/train.py` L288, `v5/worker.py` L125, `v5/benchmark.py`, `v5/followup_final.py`.

### E2. Scale attribution with oracle diagnostics (cheap)

- **Evidence.** C-1, C-2, H-1. A.vitl KITTI raw 0.1128 (unknown) vs 0.0952 (known). The median ratio is 0.908.
- **Hypothesis.** Most of the unknown-versus-known gap and most of the raw-versus-aligned gap come from the metric scale, including the focal estimate that sets the shift.
- **Modification.** Diagnostic decomposition: (a) raw; (b) per-image median-aligned; (c) per-image oracle scale replacement; (d) focal from the solver versus GT intrinsics where available.
- **Dataset.** KITTI with its archived intrinsics, labeled exposed and diagnostic only; or a fresh cohort with intrinsics.
- **Checkpoint.** `exports/A.vitl`, `exports/vitl.decoder.w0411`, `exports/A.vitb`, `models/v4_a1/export`.
- **Cost.** Inference only; minutes on the 3090, under an hour on the Mac (estimated).
- **Success.** Explicit percentage of raw error explained by scale and by focal, with paired intervals.
- **Files.** `v4/gpsd.py::depth_from_output`, `v2/metrics.py`, `v5/statistics.py`.

### E3. Camera-feature sensitivity of existing global heads (cheap)

- **Evidence.** C-4, C-5, W-4. Known-camera collapse in D and E arms. For the archived scale and decoder checkpoints, KITTI known-camera values are finite and do not collapse (0.1095 and 0.1294).
- **Hypothesis.** The global head uses the camera features `cam₅` directly, so out-of-range focal or principal-point values cause instability.
- **Modification.** At inference only: replace `cam₅` with zeros, with clipped values, and with values drawn from the training range. Measure the change in raw error on DIODE, NYU, and KITTI.
- **Dataset.** Diagnostic cohorts with intrinsics.
- **Checkpoint.** `checkpoints/vitl.scale.s1/best.pt` (head only), `exports/vitl.decoder.w0411`.
- **Cost.** Minutes of inference.
- **Success.** A clear dependence (a change of more than 5% in raw error) on camera features would support C-4 and motivate a bounded camera encoding.
- **Files.** `v4/gpsd.py::cam_features_batch`, `GlobalCalibration`.

### E4. Loss-symmetry ablation on the scale head (medium)

- **Evidence.** W-2. The follow-up loss is relative error (D̂/g − 1) while the original loss is log-L1. Scale ratio moved downward on KITTI.
- **Hypothesis.** The relative-error loss biases the learned scale downward on outdoor data.
- **Modification.** Scale head only, three objectives: log-L1 (original), relative SmoothL1 (follow-up), and symmetric log (for example, |log D̂ − log g| with Huber). Same data, same steps, three seeds.
- **Dataset.** Fresh real outdoor development with group IDs (required); NYU and DIODE as training.
- **Checkpoint.** `exports/A.vitl` (frozen backbone), new head.
- **Cost.** Scale-head training is cheap if neck features are cached (E7). Estimated 1–3 s per step on the Mac; 3090 much faster.
- **Success.** Pre-registered: bias on the outdoor development set moves toward zero without aligned damage.
- **Files.** `followup_training.py::_loss`, `decomposition.py::supervised_terms`.

### E5. Fresh-cohort replication of the calibration-versus-decoder question (high value, needs data and GPU)

- **Evidence.** The closeout's first recommendation; C-6, C-7, H-3, H-4.
- **Hypothesis.** On real outdoor data, a bounded global calibration matches or beats pretrained, and decoder adaptation adds no measured benefit beyond calibration.
- **Modification.** Equal exposure: pretrained, calibration, decoder, each with three seeds. Pre-register the aggregate, the scene-grouped unit, and the non-inferiority margin before training.
- **Dataset.** New real outdoor development cohort with group IDs and a separate final cohort held out from selection. Exposed sets are excluded.
- **Checkpoint.** `exports/A.vitl` as initialization.
- **Cost.** About 0.15 GPU-h per decoder window on the 3090 (`_v5_followup_vitl_fullwindow` accounting), so about 1–2 GPU-h for nine trainings, plus the data cost.
- **Training.** Yes.
- **Success.** Paired raw interval excludes a regression on the held-out final cohort, with aligned non-inferiority.
- **Files.** `followup.py`, `followup_training.py`, `statistics.py`.

### E6. Independent validation of V4-A1 and the calibration baseline H (high value, cheap)

- **Evidence.** A1 is the lead result, but the KITTI gain is from one dataset family, and its ETH3D and HAMMER-known results are poor (Section 7).
- **Hypothesis.** A1's gain on outdoor data is general across fresh real outdoor cohorts, and it is not a known-camera collapse.
- **Modification.** Inference only: A1, A.vitb, A.vitl, and H.vitb.affine on fresh outdoor and indoor cohorts with known and unknown cameras.
- **Dataset.** Fresh cohort (requires acquisition under §11.8).
- **Checkpoint.** `models/v4_a1/export/`, `exports/A.vitb` (needs the pinned ViT-B), H variants from the archived fit receipts `benchmarks/raw/_v5/jobs/fit_vitl` and `fit_vitb`.
- **Cost.** ViT-B inference, estimated 0.15–0.5 s per image on the Mac. Two hundred images times four models is 20–60 minutes.
- **Success.** Pre-registered paired raw interval for A1 versus A.vitb excludes zero, with no known-camera collapse.
- **Files.** `v4/predict.py`, `v5/standalone.py`, `v5/adapters.py`.

### E7. Distributional log-scale head versus regression (research direction, medium)

- **Evidence.** W-6, H-2. Bias sign flips across domains. The repository has a distribution-based idea in V2 and the original Max model (AGENTS §5 asks that these be kept).
- **Hypothesis.** A discrete distribution over log-scale bins, conditioned on the same features, represents bimodal scale ambiguity better than a single regressed value, and its readout reduces the worst-domain bias.
- **Modification.** Replace the global scalar by a softmax over K log-scale bins (for example K = 32 in ±0.25 log units), trained with cross-entropy to the observed scale target and read out by expectation or by mode. Compare to the regression head on the same frozen features. Label the output as a probability distribution, not a compatibility score.
- **Dataset.** Same as E4.
- **Checkpoint.** `exports/A.vitl` frozen, new head (about 140k parameters at ViT-L width).
- **Cost.** Cache neck features once (estimated 7 GB for 500 images at ViT-L, §12.2), then train the head in minutes on the Mac.
- **Success.** Worst-domain absolute bias reduced by more than 30%, with aligned metrics unchanged within 1%.
- **Files.** `v5/decomposition.py` (new head), `v4/gpsd.py::GlobalCalibration`.

### E8. Winner's-curse measurement on the existing 531 windows (cheap if checkpoints are accessible)

- **Evidence.** C-6, C-7, H-4.
- **Hypothesis.** The selected candidate's confirmation advantage is inflated by selection among 439 qualifiers.
- **Modification.** Re-evaluate the top-10 by confirmation, top-10 by development, and a random 10 of the qualifiers on a fresh development-only cohort.
- **Dataset.** Fresh cohort (E5).
- **Checkpoint.** The 439 qualifying `best.pt` files are on Lambda only; six are local.
- **Cost.** Inference over 30 candidates. About 0.5 GPU-h on the 3090 for 200 images each. Requires Lambda access, which is outside this session.
- **Success.** Quantifies how much of the −4.4% confirmation gain survives on new data.

### E9. Aligned boundary attribution (cheap)

- **Evidence.** C-18, W-3. Edge metrics exist only as raw values.
- **Hypothesis.** The V5 winner's edge degradation (+25.7%) is mostly scale, and the aligned edge change is near zero.
- **Modification.** Compute edge AbsRel and edge F1 on median-aligned predictions for A.vitl, the follow-up LoRA `vitl.lora.w0267` (nearest archived substitute, since G.lora weights are not archived), decoder, and H.affine.
- **Dataset.** Diagnostic cohorts.
- **Checkpoint.** Archived exports (A.vitl, decoder, A1).
- **Cost.** Inference only.
- **Success.** An aligned edge change within the paired interval of zero supports W-3. A significant aligned change identifies a shape-level boundary defect.
- **Files.** `v2/metrics.py::boundary_metrics`, `v4/evaluation.py`.

### E10. Loss and gating ablation for the local branch in its known-good setting (medium, low priority)

- **Evidence.** C-14 (E incomplete, F worse than G, Gshared versus G), W-2.
- **Hypothesis.** Centering and gating help only when the global scale is already correct.
- **Modification.** Start from calibration `vitl.scale.s1` and add the centered gated local branch with the token fix applied. Three seeds.
- **Dataset.** Fresh cohort.
- **Checkpoint.** `checkpoints/vitl.scale.s1/best.pt`.
- **Cost.** Decoder-class per trial, about 0.15 GPU-h each on the 3090.
- **Success.** Pre-registered paired improvement in aligned and raw error on the fresh cohort, with no known-camera collapse.

---

## 15. Unresolved questions

1. Does the ViT-L token mismatch (2,400 train / 1,800 eval) change any result? (C-10, E1)
2. Why does MoGe-3 ViT-L read 0.2305 on DIODE-indoor in V4 and 0.2142 in V5? (C-15)
3. What is the source of the negative focal and z ≤ 0 solutions (C-11), and is it avoidable with a bounded solver or by masking?
4. Does the known-camera collapse in D and E (C-4) come from the camera features, the local branch, or the anchor? (E3)
5. How much of the KITTI decoder regression is scale drift versus shape drift when both are measured on aligned metrics? (E2, E9)
6. Does the decoder advantage on the confirmation cohort replicate on fresh outdoor data? (E5)
7. What fraction of the 531-window search is genuinely independent of the confirmation cohort? (C-6, E8)
8. Which pretraining datasets overlap with KITTI, GSO, HAMMER, DDAD, iBims-1, and ETH3D? The archive records only partial overlap (C-19).
9. Why was the full-window training drained at 41.1 hours (`training_stop.json`)? The archive does not say.
10. Were the Lambda cache directories deleted after training? Their current state is unknown (§11.4).
11. Does the NYU cache-block grouping isolate rooms? V4 audit hypothesis 11 remains open.
12. Is the NYU depth stored as the filled or the raw variant? V4 audit hypothesis 12 remains open.
13. How do MoGe-2 and MoGe-3 behave on MPS, and which operators fall back to CPU? (§12.4)
14. Does A1's known-camera collapse on HAMMER (0.344 vs 0.187 for A.vitb) appear on other datasets? (E6)
15. What are the MoGe-2 neck input layers and the token layout? Needed for feature caching (§12.2) and cannot be answered without the `moge` source.
16. The follow-up's `vitl.sustained` (parent `vitl.scale.s0`) and `vitl.decoder.w0416` (parent `vitl.decoder.w0411`) reproduce their parents' scores exactly, which indicates continuations that never improved. The archive does not state this explicitly.
17. Does bitwise continuation work on a different GPU or driver? (`models/v5_continuation/README.md`)

---

## 16. Recommended changes to AGENTS.md

`AGENTS.md` is modified and uncommitted. Its current contents include a new "Instructions for future sessions" block that duplicates parts of the earlier text and contradicts it. I recommend a single consolidated file and the following edits. This section makes recommendations only; I did not edit the file.

1. **Resolve the MacBook contradiction.** The top section ("V4 remote training: session lessons") says the MacBook must not "initialize or run models, training, GPU tests, dataset processing, large installs, or downloads." Section 3 authorizes local inference, bounded experiments, and downloads within the 30 GB limit. Keep the later rule and state which restrictions remain.
2. **Remove the duplicated blocks.** The file repeats sections 1–3 in two forms. Keep one canonical version.
3. **Declare the exposed reserved sets.** List KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU test, and DIODE val as "exposed; diagnostic only." Require a new fresh cohort for any claim.
4. **Forbid confirmation-based ranking.** A confirmation cohort may gate a candidate but may not rank candidates or drive final selection. Require a separate selection-only split for ranking.
5. **Require clone and provenance checks.** Exact RGB hashes are insufficient. Require documented mappings (for example VKITTI2 to KITTI) and scene-group identifiers, with an explicit check.
6. **Require reproducible code identity.** Before any campaign run, commit or tag the source and record its code digest. A run must not depend on uncommitted changes.
7. **Require device-agnostic code for MacBook runs.** Forbid `torch.cuda` calls in any path a MacBook experiment will use, or require a device guard.
8. **Name the Python environment.** The shared environment is Python 3.9.6, but the Lambda runtime is 3.10. Require a compatibility note before installing `moge`.
9. **Protect credential files.** Add an explicit rule that `/Users/Shared/Code/Globals/apikeys.txt` and `github-recovery-codes.txt` must not be opened, copied, or logged.
10. **Create the campaign directory before use.** `DepthModelMax_Research/campaigns/v5_macos_20261216/` and `.scratch/v5_macos_20261216/` do not exist. Specify who creates them and what they contain.
11. **Fix factual claims in the archive.** Require `FINDINGS.md` to state the protocol of every number it reports (common or native).
12. **Require boundary and aligned metrics** in every consolidated table.

---

## 17. Recommended instructions for the next research agent

Read before acting: `AGENTS.md`, `depthModelMax/v5/README.md`, `depthModelMax/v5/RELATED_WORK.md`, `DepthModelMax_Research/README.md`, `DepthModelMax_Research/paper/analysis/FINDINGS.md`, `PROTOCOLS.md`, and `NEXT_EXPERIMENTS.md`, then `reports/v5_recovery/REPORT.md` and `reports/v5_followup_closeout/publication/FINAL_REPORT.md`.

Steps, in order:

1. **Establish state before anything else.** Run `git status --porcelain` and `git log -1`. Do not reset, clean, or overwrite anything. Record the code digest with `depthModelMax/v5/config.py::code_identity()` (hashlib only) and compare it with `513aec99…`.
2. **Verify the key artifacts without loading them.** Recompute SHA-256 for `exports/A.vitl/model.pt`, `models/v4_a1/export/model.pt`, and `checkpoints/vitl.scale.s1/best.pt`. Compare with the values in Section 10. Do not call `torch.load`.
3. **Do not install packages or download anything** until the Python environment is confirmed compatible and any required authorization is recorded. `moge` at commit `74fbce05…` is required for any model execution.
4. **Create a campaign ledger before any work.** Save the user's campaign prompt in `RULES.md` under `DepthModelMax_Research/campaigns/v5_macos_20261216/`, as `AGENTS.md` §7 requires, and open `CURRENT_STATE.md`, `RESEARCH_JOURNAL.md`, `NEXT_EXPERIMENTS.md`, `results.csv`, and `events.jsonl`.
5. **Run the diagnostics before any training.** In order: E2 (scale attribution), E1 (token protocol), E3 (camera-feature sensitivity), and E9 (aligned edges). Use archived exports. Mark exposed sets as diagnostic.
6. **Obtain a fresh real outdoor cohort** only after the byte-limited acquisition plan in §11.8 is written and approved in the ledger. Group IDs and a separate final split are mandatory.
7. **Pre-register** each experiment's hypothesis, metric, margin, and stopping rule before running it.
8. **Use the calibration-only head as the training starting point** (`vitl.scale.s1` or a fresh head on A.vitl), not the decoder, LoRA, or joint checkpoints.
9. **Keep exposed sets out of selection.** Use the new cohorts for every decision.
10. **Stop and record** if any check fails. A failed diagnostic is a valid result. Preserve negative findings in the journal and `results.csv`.
11. **Reserve GPU work for the Lambda or another remote GPU only after authorization.** The MacBook can run inference and small adaptation within the limits in `AGENTS.md` §3.
12. **At closeout,** remove only ledger-listed campaign-owned downloads and caches inside the scratch root, verify the cleanup, and record retained files and sizes.

---

## Appendix A. Verification performed in this session

| Check | Method | Result |
|---|---|---|
| Git state | `git status --porcelain`, `git branch`, `git rev-parse HEAD`, `git log` | 22 changes (7 tracked modified, 15 untracked), matching the start of the session |
| Code identity (three campaigns) | hashlib over `depthModelMax/{v2,v3,v4,v5}/**/*.py` excluding tests, via `git show` for historical revisions and file reads for the working tree | `513aec99…` = working tree = `models/v5_continuation/depthModelMax`; `7b1a972a…` = HEAD; `a0cf72…` = `215120d` and `eb48ffd` |
| Key hashes | `shasum -a 256` on eleven files in two commands (about 4.5 GB) | All eleven match the recorded values |
| Full archive manifest | `shasum -a 256 -c manifests/SHA256SUMS` | 9,784 entries, exit 0 (about 22 s) |
| Portable manifest copy | `cmp` of the closeout copy and the continuation package copy | Identical (3,154 lines) |
| Tests | `python -m pytest -p no:cacheprovider` with `PYTHONDONTWRITEBYTECODE=1` on nine V5 test files | 47 passed |
| MPS and CUDA availability | `torch.backends.mps.is_built()`, `is_available()`, `torch.cuda.is_available()` | MPS built and available; CUDA not available. No allocation |
| Structured parsing | Python csv and json on the consolidated and recovery tables, the follow-up protocols and results, the manifests, and the portable resume spec | Recomputed composites, paired intervals, and failure counts as stated |
| Not performed | Model initialization, checkpoint deserialization, training, dataset or model download, installation, remote access, execution of campaign or deployment scripts, or any edit to existing files | — |

Files read but not executed: `resume.py` (portable), `standalone.py`, `followup*.py`, `train.py`, `worker.py`, `scheduler.py`, `decomposition.py`, `statistics.py`, `calibration.py`, `adapters.py`, and the V4 modules listed in §2.3.

Unread by design: `directoryShape.txt` (untracked, 839 KB), the two `Globals` credential files, and any `.pt` contents.
