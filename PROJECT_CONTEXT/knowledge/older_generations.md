# Older generations: V1–V7, PMCN, research_reset (before research_autonomy)

Compiled 2026-12-24 by a read-only reader for the team lead. Scope: `depthModel/`, `depthModelMax/` (V1–V6), `DepthModelMax_Research/`, `research_pmcn/`, `research_reset/`, and the owner's original ideas (AGENTS.md §5). Paths are repo-relative.
- Protocol shorthand. **common** = 384 px short side (1,800 tokens for MoGe-2); **native** = native input. Exception: research_reset S6–S12 "common" = labels on a 384 px **long-side** grid, RGB at 896 px long side (S6 report; S7 PROTOCOL.md). **U** = unknown intrinsics, no true camera given; **K** = true camera given. **raw** = metric AbsRel as predicted; **aligned** = per-image median or oracle scale, a diagnostic only.
- **Sign conventions differ between tracks.** In V4/V5/V6 a negative % means better. In the research_reset S7 tables a negative % means the candidate is worse. S6 reports "reduction" with positive = better.
- Status tags. [ESTABLISHED] = measured and reviewed or recomputed. [MEASURED] = a single pass. [HYPOTHESIS]. [OPEN]. [STOPPED-not-negative]. [KILLED].

## 1. Bottom line

Across seven generations (Nov 9 – Dec 22 2026) the project kept relearning one fact: **foundation models (MoGe-2, FoundationGeo) already get shape right. The remaining error is per-image metric scale.**
- Size of the scale error. An oracle scalar (GT-derived, diagnostic only) cuts common-U raw AbsRel of MoGe-2 ViT-L by about 65%, from 0.1186 to 0.0417, on 200 exposed images in 5 domains (`DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md`).
- Learned corrections did not generalise. Every correction trained on small data learned dataset/camera offsets:
  - V4-A1: KITTI −32.7%, but ETH3D +115%.
  - V5: all 17 trained entries with complete reserved common/U coverage were worse than their capacity-matched initialization. The selected FU2 decoder was +30.5% on KITTI.
  - V6 heads: −11.1% to −23.9% in-domain (3-seed prediction ensembles; per-seed means −10.1% to −22.8%), but leave-one-domain-out was mixed to negative.
  - research_reset: nothing beat ordinary fine-tuning. Ordinary fine-tuning itself trades boundary F1 for metric gain.
  - PMCN: texture physics was exact on synthetic data and lost on real data.
- **The owner's founding representation never received a matched head-to-head against direct regression at any scale [OPEN].** This is a per-pixel, distance-conditioned compatibility map S(q,x) ≈ min(q/z, z/q) recovered by a curve fit. V3 dropped it without a controlled comparison. Only nearby variants were ever compared (§3b).
- Assets. **No trained weights from V4–V6, PMCN or research_reset survive** (owner instruction, 2026-12-23). On this checkout the hash-verified pretrained MoGe-2 ViT-L and the S7 caches survive (§7).

## 2. Timeline (dates from source docs; "commit" = git commit date only)

| Date | ID | What | Outcome | Source |
|---|---|---|---|---|
| 2026-11-09..11 | V1 | 128×128 distance-query patch transformer; compatibility maps + ratio-curve decode; patch 8 vs 16; RGB refiner | ≈ layout-template level | `reports/nyu-analysis-20261110-165316/`, `reports/nyu-patch8-validation-20261111-083305/` |
| 2026-11 | V1-Max | 206M scaled copy, kept as baseline | no result archived | `depthModelMax/README.md` |
| 2026-11 | V2 | DINOv2-L + per-query FiLM decoder learning S(q,x) + differentiable soft curve fit; RayQuery/SpatialQuery/GeoSpatialQuery | ran to step 27,525 (NCCL crash); "modest gains"; internal val only | `depthModelMax/v2/QUERY_TEACHER_PLAN.md` §1,§3; `depthModelMax/v3/README.md` §1 |
| 2026-11-15..16 | V3 | Direct log-depth (DirectDepth) vs ScaleDepth vs GeometryFormer, 39,200 steps each (+ext, stopped at 31,581) | DirectDepth best; ratio representation dropped | `DepthModelMax_Research/benchmarks/consolidated/{accuracy,training_jobs}.csv` |
| 2026-12-04 | V4 | GPSD: frozen MoGe-2 ViT-B + zero-init correction heads, MoGe-3 teacher; A1–A6; 14,750 updates, 3.94 GPU-h | A1 (global scale only, best step 750/1,250) selected; A2–A6 best step 0/250 | `DepthModelMax_Research/paper/analysis/FINDINGS.md`; `training_jobs.csv` |
| 2026-12-09..11 | V5 orig | ViT-B/ViT-L arms B–G, Eraw, Gshared, LoRA (19 jobs); 47.0 wall-h, 25.13 train GPU-h, 59,720 updates | winner G.vitl.s0.lora worse than init; weights never archived | `V5_RECONNAISSANCE.md` §5, §6.1 |
| 2026-12-11..13 | V5 recovery | Lambda re-inference, failure audit | confirmed regressions, 147 failure rows | `reports/v5_recovery/` |
| 2026-12-13..14 | V5 FU1 | scalar / scale / scale_local calibration heads, 2.14 h | `vitl.scale.s1` selected | `V5_RECONNAISSANCE.md` §6.2, §7.3 |
| 2026-12-13..15 | V5 FU2 | decoder/LoRA/joint, 531 windows, ranked on the confirmation cohort; 42.17 h, 78.47 train GPU-h | `vitl.decoder.w0411`, KITTI +30.5% | `reports/v5_followup_closeout/` |
| 2026-12-16 | Recon | Read-only audit of V2–V5 | 2 code defects; selection invalid | `V5_RECONNAISSANCE.md` |
| 2026-12-16 | V5-macOS D000–D009 | Inference-only diagnosis, 200 exposed images, 5 domains | explained the failure: scale, focal, noise head | `DepthModelMax_Research/campaigns/v5_macos_20261216/` |
| 2026-12-16..18 | V6 (+V7 design) | Frozen foundations + small scale heads on cached features; distributional, regional, camera, multi-view and object-size pilots | in-domain only; archived 2026-12-18; V7 never built | `DepthModelMax_Research/campaigns/v6_development_20261216/{README_ARCHIVED.md,src/report_template.md}` |
| 2026-12-18..20 | reset S1–S4 | Error budget; 4 candidate modules screened; E020 zoom audit; E1 GPU pilot built, CPU-tested | no architecture selected; E1 never run | `research_reset/{ARCHITECTURE_DECISION,FINAL_RECOMMENDATION,CURRENT_STATE}.md` |
| 2026-12-20..22 | reset S5–S12 | Fusion, ordered transport, DMC, regional oracles, relation decoders, ratios, ordinary-FT ablations, broader data | only ordinary FT gains; boundary F1 cost | `research_reset/architecture_v1/s5..s12/` |
| commit 2026-12-22 | reset extended E001–E056 | Edge preservation, gradient interference, synthetic-first decoders | 0 candidates passed joint screen; confirmation sets sealed, never scored | `research_reset/extended/` |
| commit 2026-12-22 | PMCN pilot + H01–H68 | Physical metric compatibility (spectral transport), then camera rules, RL, activation edits, decoder FT | operator exact; no transferable gain; H14 small gain | `research_pmcn/PMCN_REPORT.md`, `research_pmcn/continuation/` |
| 2026-12-23 | Owner housekeeping | `.scratch/` deleted; `models/` + `benchmarks/raw/` archived then the archive deleted; all `.pt/.pth/.npz` deleted ("just text and code") | no weights in repo on the owner's machine | `reasonedIdeas/REASONED_IDEAS.md` (housekeeping notes) |

## 3. Results table (positive, neutral and bounding facts)

| # | Claim | Number (protocol; n; CI) | Status | Source |
|---|---|---|---|---|
| R1 | V1 small model ≈ layout template | AbsRel 0.4165 vs per-pixel train-mean template 0.4027 vs constant 0.4780. NYU test 654, raw, 128×128, 0.5–10 m, pixel-weighted, not the official protocol. Model wins image MAE on 46.9% (307/654) | [MEASURED] | `reports/nyu-analysis-20261110-165316/{metrics,layout_baseline}.json` |
| R2 | V1 refined (best V1) | AbsRel 0.3630, RMSE 1.027 m, δ1 0.4531, aligned 0.2432. NYU 654, raw, Eigen crop, native; 4,474,289 params | [MEASURED] | `reports/v2-baseline-small-refined/eval_small-refined_direct.md` |
| R3 | V1 patch16 > patch8 | val AbsRel 0.3771 vs 0.4063 (template 0.4018). 79 NYU-train val images | [MEASURED] | `reports/nyu-patch8-validation-20261111-083305/validation_comparison.json` |
| R4 | V2 query_teacher | **Internal val, not test**: NYU 0.127 / δ1 0.865; DIODE-in 0.173; DIODE-out 0.489 | [MEASURED] | `depthModelMax/v2/QUERY_TEACHER_PLAN.md` §3 |
| R5 | V2/V3 camera confound | focal at training scale: NYU 415, DIODE 443, Hypersim 443, vKITTI2 738 px (one camera per dataset); model got no intrinsics | [ESTABLISHED] | `QUERY_TEACHER_PLAN.md` §3; `v3/README.md` §1 |
| R6 | V3 DirectDepth best of V3 | official, native/U, native GT range: NYU 0.1006 (654), DIODE-in 0.2162 (325), DIODE-out 0.4302 (446); NYU aligned 0.0665. ScaleDepth 0.1242/0.2136/0.4601; GeometryFormer 0.1230/0.2111/0.4614 (on DIODE-in DirectDepth is worst of the three); DirectDepth ext DIODE-out 0.4022. Internal val geomean 0.2305 (Direct) vs 0.2461 (Scale). One run each | [MEASURED] | `benchmarks/consolidated/accuracy.csv`; `V5_RECONNAISSANCE.md` §3.1 |
| R7 | **V4-A1 KITTI gain** | common/U raw 0.09807 vs ViT-B 0.14578 = **−32.7% [−36.2, −28.8]**, 652 images, 28 drives. Excluding clone drives (604): −32.7% [−36.3, −28.5]. K: −16.7% [−26.2, −7.0]. KITTI aligned unchanged (0.0565). 106,127 params, 0.276 worker GPU-h | [ESTABLISHED] | `DepthModelMax_Research/paper/analysis/FINDINGS.md`; recomputed in `V5_RECONNAISSANCE.md` §7.7 |
| R8 | V4-A1 non-general | ETH3D **+115.1% [+74.5, +180.5]**; DDAD +5.7% (no CI); HAMMER −6.6% [−31.3, +17.9]; NYU **native** −20.0% [−23.1, −16.4] (common −16.7%); 5-domain common/U geomean +5.9% vs ViT-B | [ESTABLISHED] | same; `V5_RECONNAISSANCE.md` §1.12, §7.2 |
| R9 | **V5 original never beat init** | G.vitl.s0.lora vs A.vitl, reserved iBims-1 (100) + ETH3D (454), common/U raw **+58.2% [+31.5, +91.2]**; aligned +3.0% [+0.3, +6.0]. Historical NYU+DIODE +12.1% [4.6, 17.7], aligned −5.3%. All 17 trained entries worse than init. 5-domain geomean 0.2069 vs 0.1608 (+28.7%, recomputed) | [ESTABLISHED] | `reports/v5_recovery/FINDINGS.md`; `V5_RECONNAISSANCE.md` §7.2 |
| R10 | Conventional FT destroys geometry | B.vitl 5-domain common/U: raw +182.8%, aligned +28.2%. Known-camera collapses: D.vitb DIODE-in 35.08; E.vitb geo 16.07 | [ESTABLISHED] | `V5_RECONNAISSANCE.md` §7.2 |
| R11 | LoRA ≪ conventional drift | LoRA arm vs matched conventional G, reserved raw −61.6% [51.8, 69.1 reduction]; both still worse than init | [MEASURED] | `reports/v5_recovery/FINDINGS.md` |
| R12 | **V5 FU2 decoder fails outdoors** | KITTI 652 / 28 drives, common/U raw 0.1472 vs 0.1128: **+30.52% [+25.40, +35.68]**. vs calibration ref +16.32% [+13.95, +18.67]. Aligned +0.02% [−0.02, +0.07]. Confirmation −4.39% (36 images, 2 groups/domain) | [ESTABLISHED] | `reports/v5_followup_closeout/`; `V5_RECONNAISSANCE.md` §7.4, §7.7 |
| R13 | FU2 selection is a winner's curse | 531 windows, 439 qualified; dev–confirmation r = 0.91; winner ≈1 pp above the median qualifier (−4.39 vs −3.26%) | [ESTABLISHED] | `V5_RECONNAISSANCE.md` §1.5, §6.3 |
| R14 | FU1 calibration head | `vitl.scale.s1` HAMMER (775) + DDAD (1,000) geo common/U 0.1967 vs 0.2003 (−1.8%, no CI: DDAD has no scene groups); K +2.2%; KITTI U +12.2% | [MEASURED] | `V5_RECONNAISSANCE.md` §7.3, §6.3 |
| R15 | **Oracle scale ceiling** | exposed 200-image cohort, common/U: A.vitl raw 0.1186 → per-image oracle scalar 0.0417 (−65%); median-aligned 0.0454. Scale = 46–81% of raw error. Reproduced by reset E001 (191 images, U): 0.1216 → 0.0418 | [ESTABLISHED] (oracle = diagnostic) | `campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md` §A.3; `research_reset/FAILURE_MODE_ANALYSIS.md` |
| R16 | V5 learned correction is noise | corr(δ_g, oracle) −0.06 (scale.s1) / −0.10 (decoder); sd(δ_g) 0.020–0.025 vs oracle sd 0.152. A1 corr +0.14 pooled but applies +0.216 on ETH3D vs oracle −0.014 | [MEASURED] | same §D.4 |
| R17 | Focal → scale | elasticity 0.74–0.87; solver focal biased low 19% (DIODE-in) / 11% (DIODE-out). True K: composite 0.1216 → 0.1012 (−17%, U→K). KITTI keeps −0.080 log under K. Head camera inputs unused (fx ±20% moves δ_g ≤ 0.002) | [ESTABLISHED] | v5_macos §A.4, §E.2; `research_reset/FAILURE_MODE_ANALYSIS.md` |
| R18 | Variance location | per-image oracle log-scale variance: 62–80% between views of the same scene, 19–28% between scenes, 3–12% between camera families. HAMMER cross-model scale-error corr median 0.84 (K) / 0.85 (U) | [MEASURED] | `research_reset/PREVIOUS_RESEARCH_REVIEW.md` §2.5; `FOUNDATION_MODEL_COMPARISON.md` |
| R19 | **V6 scale heads work in-domain** | dev composite, U, 3-seed: ViT-B −23.9% [−29.4, −19.5], ViT-L −19.5% [−25.9, −14.2], FoundationGeo −11.1% [−16.2, −7.1]. Confirm (42 groups): −29.1 / −20.7 / −14.5%. Recovers 36% (ViT-L) / 20% (FG) of oracle headroom. Caveat: the report calls these "3-seed means", but they are a 3-seed prediction ensemble; per-seed means are −22.8 / −18.6 / −10.1% (report's own per-seed values; `research_reset/PREVIOUS_RESEARCH_REVIEW.md` §2.4) | [ESTABLISHED in-domain] | `campaigns/v6_development_20261216/src/report_template.md` §G |
| R20 | V6 does not transfer | leave-one-domain-out (U): 4/6, 1/6, 2/6 units improve; range −13.9% to +35.4%. Dataset ID decodable from pooled tokens at 0.98 balanced accuracy | [MEASURED] (transfer not established) | report_template §G4; review §2.4 |
| R21 | V6 oracle ladder (dev, U) | scalar FG 0.1004→0.0453, ViT-L 0.1027→0.0471; scale+shift 0.0401/0.0408; 4×4 held-block field 0.0374/0.0390 vs matched global 0.0455/0.0473 (≈18% beyond scale) | [MEASURED] (bound, not result) | report_template §C |
| R22 | Untrained ensemble | geometric-mean ViT-L + FG: dev 0.0909 vs 0.1004 (−9.5%). Best training-free baseline measured; LOFO composite 0.0959 vs ViT-L 0.1009 / FG 0.1088 (review §2.7, §5) | [MEASURED] | report_template §H |
| R23 | reset S6 ordinary FT | MoGe-2 ViT-L, 1,728 tokens, common U raw .09885 vs .10998 = −10.12% [6.77, 13.53]; 128 scene-separated dev images (exposed families), 1 seed. Edge F1 .50031 → .48849 (fell). S7 re-run (3 seeds) +10.11% [6.61, 13.63], but vs one fitted log-scale offset only +5.33% [−2.28, +10.98] (offset alone +5.06%): about half is calibration. FT_hi (full upstream objective, 800 images) beats calibration: dev +10.1% [4.0, 15.7], SUN +13.1% [5.6, 19.9]; vs untouched default on SUN +5.2% [2.0, 8.1] | [MEASURED] | `research_reset/architecture_v1/ARCHITECTURE_REPORT.md`; `s7/SESSION7_REPORT.md` Q1, Q4 |
| R24 | FT gain sits in the point map | swap: adapted points + original scale head, raw U at 3,600 tokens: ARKit dev (4 visits) .09750 → .06365, AV2 dev (4 logs) .10170 → .07429; Boreas gain CI [−.071, +.068] | [MEASURED] | `research_reset/architecture_v1/s10/FINAL_REPORT.md` |
| R25 | Zoom inconsistency is real | U models drift 0.105–0.218 log at 1.5× crop-zoom; focal follows 37–89% of the zoom | [MEASURED] | `research_reset/E020_AUDIT_REPORT.md` |
| R26 | PMCN operator exact | analytic vs finite-difference max rel. error 6.1e-11; FFT peak median 0.99%. Synthetic familiar .048 vs ruler .140; 42–54° slant .056 vs .207 | [MEASURED] (synthetic) | `research_pmcn/PMCN_REPORT.md` E0 |
| R27 | PMCN H14 camera rule | known-K raw .08870 → .08579 (−3.3%), paired Δ [−.00425, −.00153]; 40 sealed ARKit+AV2 views, 1,800 tokens; gain mostly Argoverse | [MEASURED] (sealed, small) | `research_pmcn/continuation/PROGRESS.md` |
| R28 | PMCN H62 road focal donor | RGB-only ViT-B focal into ViT-L solve: DrivingStereo (2 routes) .17959 → .11833; TransCG (6 groups) .29369 → .44604 | [MEASURED] (cohort-dependent) | `research_pmcn/continuation/MEASURED_STATUS.md` |

### 3b. Owner's representation vs regression: matched comparisons that exist

| Comparison | Matched? | Result | Source |
|---|---|---|---|
| **V1/V2 per-pixel compatibility S(q,x) + curve fit vs direct regression** | **Never.** V2 `--ablation {query, mixture, direct, direct_ratio, bins_ratio, …}` tooling exists. The V2 README Status says "None of this has been run yet". V3 dropped ratios with no controlled run. R4 (internal val) and R6 (official test) are not comparable | **[OPEN]** | `depthModelMax/v2/README.md` "Responses…", "Status"; `v3/README.md` §1 |
| Does the learned S encode >1 depth hypothesis? | `validate_query.py` written, never run | **[OPEN]** | `depthModelMax/v2/README.md` |
| PMCN compatibility scoring vs direct regression on the same transported moments (scale only; ~5.4k vs ~4.9k params; same frames, 3 seeds, 36 epochs) | yes | Synthetic familiar .048 vs .046; slant .056 vs .075. Oracle-real raw (K supplied, oracle geometry): group .667 vs .559; family 1.287 vs 1.418; external 1.054 vs 1.508 → **mixed** | `research_pmcn/PMCN_REPORT.md` E0, E1 |
| V6 V605 probability heads (Gaussian, 41-bin categorical) vs deterministic MLP, global log-scale | yes | NLL 2.51 vs prior 3.04 (ViT-B), so it carries information. Best readouts 0.1017 / 0.0843 vs deterministic 0.1017 / 0.0827 (ViT-B / ViT-L), so no decision gain | report_template §I |
| reset S6 per-pixel 48-bin categorical aux ("plain bins") and ordered CDF transport vs ordinary FT (MoGe-2 ViT-L, 1,728 tokens, common U) | yes, 1 seed | raw .09985 / .09990 vs .09885 FT. Transport vs bins −0.04% [−0.62, 0.52]. The point map stayed the readout | `research_reset/architecture_v1/ARCHITECTURE_REPORT.md` |
| reset S7 dense 64-bin metric consensus (DMC) vs retrained CLS scale head | yes, 3 seeds | DMC worse: dev 10.7% [3.6, 17.7], SUN 33.2% [12.0, 60.1] | `research_reset/architecture_v1/s7/SESSION7_REPORT.md` |

Verdict:
- Probability heads over **global scale** carry information but give no decision gain [MEASURED, twice].
- The **per-pixel distance-conditioned compatibility map**, the owner's founding idea, is untested against regression on any foundation backbone [OPEN].
- The V1 result (R1) is not a fair test: 716 NYU training images, 128 px, small CPU model. Labels were NYU measured depth in the logged runs (`reports/train-20261110-*.txt`); the YOLO teacher is only the code default (`train/train.py`).

## 4. Negative / killed results (one line each; reason: idea / weak proxy / data / scheduling)

- V1 compatibility model ≈ template (R1) — **data/proxy**: tiny data and resolution; the idea itself was not isolated. [STOPPED-not-negative] `reports/nyu-analysis-20261110-165316/`
- V2 query representation dropped — **scheduling/decision**: no matched run. V3's audit of V2 blamed the camera confound and 795 NYU frames, not the representation. [STOPPED-not-negative] `v3/README.md` §1, §15
- V2 Ray/Spatial/GeoSpatial variants — "modest gains", no numbers retained; focal sensitivity stayed low — **data** (one focal per dataset). [STOPPED-not-negative] `v3/README.md` §1
- V3 ScaleDepth, GeometryFormer lost to DirectDepth on internal val, NYU and DIODE-out (R6; both beat it on DIODE-in) — **idea on that data**, one run each. [KILLED]
- V4 A2–A6 (MoGe-3 distillation, local residual, gated GPSD ± risk loss): best step 0 (A3 250) — **idea + small data**. [KILLED] `training_jobs.csv`
- V5 B/C/D/E/Eraw/F/G/Gshared/LoRA: all worse than init on reserved data (R9, R10). Known-camera collapses never root-caused (weights never archived) — **idea + data**. [KILLED]
- V5 H scalar neutral (−0.3%); H affine −2.2% raw but +9.6% aligned (hurts shape) — **idea**. [KILLED] `V5_RECONNAISSANCE.md` §7.2
- V5 FU1 scalar (no passing checkpoint); scale_local (failed confirmation, CI [−3.53, +0.19]%); sustained (no gain) — **idea**. [KILLED] §6.2
- V5 FU2 decoder/LoRA/joint: KITTI +30.5 / +25.0 / +26.2% — **idea + weak proxy** (selection on a 36-image confirmation set; indoor/synthetic training data). [KILLED]
- V6 S1 scale-head transfer (R20) — **data** (13 camera ids, 2 datasets). [KILLED for transfer; in-domain ESTABLISHED]
- V6 abstention/benefit gate (ViT-B): confidence abstention −3.3%, learned benefit gate −23.5%, vs always-correct −23.9% — **idea** (uncertainty does not flag harm). [KILLED] report §I
- V6 regional/spatial heads: ≤3% beyond global (ViT-B −3.0% [−4.3, −1.3]); fine-tuning MoGe's own scale MLP was worse than the frozen aux head (−17…−18% vs −24%); crop-zoom augmentation hurt (−17.7% vs −26.7%) — **idea/data**. [KILLED]
- V6 S2 robust heads: ARKitScenes zero-shot +41…+64%. S4 representation learning: LOFO-5 +8.3%, ARKit +18…+118% — **data**. [KILLED] `research_reset/PREVIOUS_RESEARCH_REVIEW.md` §2.4
- V6 S5 multi-view consensus labels: corr ≤0.21 AV2 / ≤0.42 ETH3D; object-size pilot pre-registered STOP (3.7% usable instances) — **data**. [STOPPED-not-negative] review §2.9
- V7 view-invariant physical fields — designed only; campaign discontinued 2026-12-18 — **scheduling**. [STOPPED-not-negative]
- reset A/GLX global-local exchange: +5.7% [+2.4, +10.3] worse than plain FT — **idea** (re-routing adds no information). [KILLED] `research_reset/ARCHITECTURE_DECISION.md`
- reset B regional field (raw +0.7%, shape +4.4%); C multi-teacher (shared errors, committee 35% worse than best single) — **idea**. [KILLED]
- reset E zoom-consistency loss: −0.3% (CIs include 0) at frozen encoder; costs accuracy at high weight. GPU pilot E1 never run (lite $30 / full $64 central estimate, A100) — **weak proxy + scheduling**. [STOPPED-not-negative] `research_reset/FINAL_RECOMMENDATION.md`
- reset P1/P2/P3 (layer fusion, normal propagation, camera-coupled scale): linear probes and training-free proxies only — **weak proxy**. [STOPPED-not-negative] `ARCHITECTURE_INVESTIGATION.md`
- reset S5 split fusion: lost to the fixed ensemble on 8 procedural dev renders (12 train scenes, 12 updates, 1 seed). S6 DA3/Depth Pro second encoder lost to FT (−1.41% [−3.70, 0.36]) — **weak proxy/idea**. [KILLED]
- reset S7 DMC (§3b); S8 regional no-go (4×4 oracle 15.4% [13.0, 17.5] beyond depth-only, never tested from RGB) — S7 is **idea**; S8 is [OPEN] (blocked by "lost caches", see §8).
- reset S9 graph/pair/frequency decoders; S10 verified ratios (Boreas raw +.00559 [.00177, .00942]); S11 ablations; S12 broader data (Booster F1 .5699 → .4955) — **idea/data**. [KILLED]
- reset extended E001–E056: every synthetic-first decoder failed its joint screen; natural-image transfer (E028) never launched — **weak proxy** (synthetic). [STOPPED-not-negative] `research_reset/extended/FINAL_REPORT.md`
- PMCN E1 oracle-real: family 1.287 vs ruler 1.175 (+.113 [+.002, +.222]). A validity-mask-only probe reached .670 — **data** (material prevalence, 191 frames / 84 groups; overfits after ~6 epochs). [KILLED on this data]
- PMCN E2–E3: on frozen MoGe-2 (1,800-token U caches; K supplied to the transport), family .157 vs recal+RGB context .147 vs frozen .118. PMCN worsened its reference by .010 [+.001, +.019] and frozen by .039 [+.017, +.062]; every recalibration reference was already worse than frozen (.127–.147), and the CLS-conditioned recheck was also negative (.144 vs .140) — **idea/data**. [KILLED]
- PMCN continuation:
  - RL: H07/H10 policies collapse to no-op; H38 policy gradient ≈ differentiable expected loss (family .11912 vs .12047; scene CI includes 0), both beaten by a fixed crop readout on T-LESS — **idea**.
  - H08 counterfactual calibration: .15144 vs .14362 — **idea**.
  - H43 material counterfactuals: held real .11622 → .14153; HOPE replay (H45) .21097 → .36287 — **idea**.
  - H35 dense-ray focal applied to the full map: native real dev .14581 → .17808 — **idea/data**. Not uniformly negative: its RGB-only focal helped ViT-B on TUM (.16813 → .10460) and SUN RGB-D (.16580 → .13572); H41 SUN replication CI vs frozen [−.05403, −.00667] (see R28).
  - H63–H65 dense scale + spatial residual, raw, frozen → dense_shape: real dev .22679 → .21428; DSEC .20165 → .16679; TransCG .20680 → .17548; but DrivingStereo .12999 → .14333, SUN .15534 → .17493, TUM .18033 → .20932. Failure-driven sampling worse than uniform on dev (.21899 vs .21428) — **mixed, cohort-dependent** [MEASURED] (`continuation/runs/summary.json`, stages H64/H65).
  - Status: [KILLED] except H63–H65 (mixed). Source: `research_pmcn/continuation/PROGRESS.md`, `MEASURED_STATUS.md`

## 5. Open questions, ranked

| Rank | Question | What settles it | Cost / gate |
|---|---|---|---|
| 1 | Is the view-level shared scale error (R18) learnable teacher excess or Bayes ambiguity? This decides whether any single-image metric-scale work can win | A student trained at scale on an established mixture, scored on camera families unseen by both base and modification | GPU-scale; owner yes. Review §4: "only a student trained at scale can tell" |
| 2 | Do scale/FOV heads transfer given camera diversity? | ≥20 physical camera families × ≥30 scenes. Pre-registered leave-one-family-out gate: ≥70% of families improve, none worse than +5% (V6 §N) | Downloads within the 30 GB cap (AGENTS §4) + CPU heads on frozen features; owner yes |
| 3 | **Owner's compatibility map vs regression (AGENTS §5 mandate)** | On frozen MoGe-2 ViT-L features (weights local, §7): equal-param V2-style query decoder (target min(q/z, z/q), soft curve fit) vs direct log-depth decoder vs 48-bin categorical (`plain_bins`). Same data and steps, 3 seeds, dev-only ranking; common U raw + aligned + boundary F1. Plus `validate_query.py` multi-hypothesis residual | MPS/CPU-scale if a labelled local cohort exists (check `.scratch/research_reset_s7/data/`); model run → owner yes |
| 4 | Is the 12–18% beyond-scale spatial headroom (R21, S8, S9) predictable from RGB? | S8's "cheapest decisive experiment": re-score S7 caches with swap + held-block oracle + depth-stratified shuffle controls | CPU, no download. **Unblocked on this checkout** (caches present). Outside X12 → owner yes |
| 5 | Why does known K help on roads/TUM/DIODE/SPECTRA but hurt close range (TransCG, T-LESS, Middlebury, Booster)? | Per-frame analysis of existing PMCN and S12 per-frame CSVs against depth range and focal | CPU, stored records only |
| 6 | Does A1 replicate on fresh outdoor data (recon E6; paper arm B)? Why does it apply +0.216 on ETH3D? | Retrain A1 (1,250 steps; 0.276 worker GPU-h on Lambda) on frozen ViT-B; fresh outdoor cohort | Weights deleted → ViT-B download (419,110,160 B) + MPS/GPU; owner yes |
| 7 | Is zoom-consistency (reset's leading hypothesis) still novel and useful? | Prior-art check first: research_autonomy flagged "Zoom In, Scale Out" (arXiv 2611.17903). Then E1 pilot | Literature via a separate chat (no web in research chat); E1 = GPU $30–64 central estimate |
| 8 | Can spectral transport survive real data? | PMCN E4: dense multi-view same-surface test, measured pattern periods, held materials/sites | New posed data; low priority given E1–E3 |
| 9 | MoGe-3 ViT-L DIODE-in 0.2305 (V4) vs 0.2142 (V5), same checkpoint and protocol label | Diff the V4/V5 eval configs | CPU, minutes |
| 10 | Root cause of the known-camera collapses (D/E arms up to 35 / 80 AbsRel); winner's curse on 531 windows; 2,400 vs 1,800 token effect on adapted weights | Lambda checkpoints | **[OPEN-blocked]**: weights only on Lambda / deleted |

## 6. Owner decisions vs agent recommendations

**OWNER decided** (verbatim records):
- AGENTS.md (repo rules):
  - §2: keep V2/V3/V4 code unchanged; repair V5 in place; historical evidence immutable.
  - §5: the original distance-conditioned, probability/compatibility and geometric ideas stay available for comparison. Do not replace them with regression for convenience. Distinguish probability from compatibility.
  - §6: integrity rules.
  - §10: exposed-dataset list (KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU, DIODE, Hypersim, VKITTI2, TartanAir). A confirmation cohort never ranks. Record a code digest per run. No unconditional `torch.cuda`.
- research_reset master prompt: novel, defensible improvement over foundation models; GPU only after explicit approval; aim to publish (`research_reset/RULES.md`).
- 2026-12-20: accepted the ARKitScenes, Argoverse 2 and Taskonomy licences. Taskonomy via direct URLs. IRS manual (`research_reset/RULES.md`, "Owner decisions recorded in session 4").
- PMCN continuation:
  - Priority on LLM-inspired methods: failure-driven training, activation interventions, RL vs differentiable.
  - Removed the credible-improvement stopping condition.
  - Local hardware only, zero spend (`research_pmcn/continuation/RULES.md`).
- 2026-12-23 "just text and code":
  - `.scratch/` deleted (≈30 GB).
  - `models/` (8.9 GB) and `benchmarks/raw/` (1.8 GB) archived, then the archive deleted, together with the V6/V7 tar and all `.pt/.pth/.npz`.
  - Explicitly overrides AGENTS "immutable evidence" for those folders (`reasonedIdeas/REASONED_IDEAS.md`).
- 2026-12-23/24 standing priorities (`research_autonomy/context/driver/OWNER_2026-12-23{d,e,f}.md`):
  - Nothing on GPU without an approved plan.
  - Any download, model run or GPU needs a yes.
  - X12 is the only reopened search task.
  - Side tests end as "stopped, not finished".
  - Derived, not verbatim: reviving any older-generation line in practice needs an owner yes, because it needs a model run, download or GPU; X12 Stage C also requires a concrete reason why the earlier kill no longer holds (`OWNER_2026-12-23f.md` §4).
- `origin` is public: ask before every push. Never push `research/autonomy`.
- V6 discontinued 2026-12-18: **the decider is not recorded** in the files read (`README_ARCHIVED.md`).

**AGENT recommended** (not owner decisions):
- V3: drop ratio queries (`v3/README.md` §1).
- V4: adapt MoGe-2; A1 as lead (`DepthModelMax_Research/README.md`).
- Recon: start from A.vitl / A1; never from decoder/LoRA/joint (`V5_RECONNAISSANCE.md` §10.1).
- V5-macOS: FOV head plus an informative scale head; defer the distributional head (v5_macos §H/§I).
- V6: no GPU run until ≥20 camera families (report §N).
- reset:
  - No architecture selected. Zoom-consistency is the leading hypothesis, unfunded. Stage ~47 GB before renting a GPU.
  - S8: "supervision first". S10: broader ordinary training. S12: keep R158 as reference.
- PMCN: keep the operator and the ruler as controls; run E4.

## 7. Key files and reusable assets

| Path | What |
|---|---|
| `V5_RECONNAISSANCE.md` | Best single digest of V2–V5: protocols §7.1, results §7, failure modes §8, inventory §10, E1–E10 §14 |
| `DepthModelMax_Research/README.md`, `paper/analysis/{FINDINGS,PROTOCOLS,NEXT_EXPERIMENTS}.md` | V4-A1 / V5 closeout; prepared arms B–F |
| `DepthModelMax_Research/benchmarks/consolidated/*.csv` | Tracked: accuracy (990 rows), paired comparisons, training_jobs, campaign_compute, kitti_clone_exposure |
| `reports/v5_recovery/`, `reports/v5_followup_closeout/` | Recovery and closeout CSV/JSON (summary.json holds a remote account path: never copy to public) |
| `DepthModelMax_Research/campaigns/v5_macos_20261216/` | D000–D009 per-image CSVs; `manifests/cohort_v1.json` (200-image exposed cohort); `INVESTIGATION_REPORT.md` |
| `DepthModelMax_Research/campaigns/v6_development_20261216/src/report_template.md` | V6 results text (raw results were in the deleted tar; `v6_v7_research_text/` is **absent on this checkout**) |
| `DepthModelMax_Research/cloud/` | Training source, env pins, `configurations/next/` (arms B–F configs, never run) |
| `depthModel/`, `train/train.py` | V1 compatibility model (owner's founding idea) |
| `depthModelMax/v2/{model,losses,validate_query}.py`, `README.md` | V2 query decoder, soft curve fit, ablation heads; CUDA/DDP scripts |
| `depthModelMax/v3/`, `v4/gpsd.py`, `v5/` (`selection.py`, `backend.py`, `followup_training.py`), `v6/` (`dist.py` distributional heads, `heads.py`) | Later generations |
| `research_reset/{FAILURE_MODE_ANALYSIS,ARCHITECTURE_DECISION,FINAL_RECOMMENDATION,PREVIOUS_RESEARCH_REVIEW,E020_AUDIT_REPORT}.md` | Reset diagnosis and decisions |
| `research_reset/architecture_v1/{model,decoders}.py` + `s5..s12/` | Plain-bins / ordered-transport / DMC code; per-session reports and per-image results |
| `research_reset/extended/{FINAL_REPORT,CURRENT_STATE,RESEARCH_JOURNAL}.md` | E001–E056 |
| `research_pmcn/{PROPOSAL.txt,PMCN_REPORT.md,run.py,models.py}`, `results/*.csv` | PMCN code and per-image data (weights and npz deleted) |
| `research_pmcn/continuation/{PROGRESS,MEASURED_STATUS}.md` | H01–H68 (CURRENT_STATE.md there is stale) |

**Assets checked on this checkout, 2026-12-24:**
- Present (git-ignored scratch, 5.8 GB total):
  - `DepthModelMax_Research/.scratch/research_reset_s7/weights/moge-2-vitl-normal/model.pt`: 1,323,815,904 B, sha256 `280741fd…`. **This equals the registry A.vitl pretrained MoGe-2 ViT-L.**
  - `.scratch/research_reset_s7/cache/` (4.0 GB): o1200/o1728/o3600 outputs; `pred/` for CLS, DMC_U/W/ce, FT_hi@1728/3600, FT_lo@1728/3600, FT_s6@1728, cal*; `heads/` DMC 9 files.
  - `.scratch/research_reset_s7/data/` (583 MB) and `raw/` (65 MB).
- Also present: `interest-points/Depth-Anything-V2/depth_anything_v2_vits.pth` (99,218,434 B), which the housekeeping note says was deleted.
- Absent:
  - `DepthModelMax_Research/models/`: A1 export and checkpoints, V5 continuation exports and checkpoints.
  - `benchmarks/raw/`, `archives/` (both tarballs).
  - R158 / R50L11, S6 DA3 / Depth Pro weights, PMCN weights.
- Never archived: original V5 arm weights (Lambda only).
- Implication: A1 and every V5 / reset checkpoint must be retrained. The 9,784-entry `manifests/SHA256SUMS` now mostly references missing files.

## 8. Risks and pitfalls for a newcomer

- **Two Macs.**
  - Owner's MacBook: M5, 32 GB, has `/Users/Shared/.../globalEnv`.
  - This Mac: M5, 16 GB, no globalEnv (use `~/.venvs/orin` or repo `.venv`), usually loaded.
  - Housekeeping and S8 "absent" claims describe the other host. Verify `ls` before trusting "deleted" or "lost".
- **Protocols are not cross-comparable**:
  - V3: official native/U.
  - V4/V5: common/U, 1,800 tokens.
  - V6: its own dev cohort.
  - reset: common U at 1,728 / 3,600 tokens on ARKit/AV2 dev, labels on a 384 px long-side grid (not V5's short side).
  - PMCN: family-holdout, 4,096 sampled pixels per frame, families equally weighted.
  - GSO raw has no metric unit.
- **Sign conventions flip** (header). Read each table's note.
- **Everything benchmarked is exposed** (AGENTS §10).
  - Exclude the 9 locked ETH3D frames.
  - vKITTI2 → KITTI clone mapping: drive `2011_09_26_drive_0009`, 24 reserved images. Exact-RGB hashes miss clones.
  - Confirmation-set ranking caused the FU2 winner's curse (`depthModelMax/v5/selection.py` now enforces this).
- **Documentation contradictions**:
  - `paper/analysis/FINDINGS.md` labels NYU/DIODE A1 numbers "common"; they are native (common: −16.7% / −12.2%).
  - V2 README "nothing run" vs `QUERY_TEACHER_PLAN.md` (run to step 27,525).
  - `research_pmcn/continuation/CURRENT_STATE.md` is stale (H64–H68 done).
  - S8 says the S7 caches are lost; they exist here.
- **Shortcuts.**
  - GT-validity fraction alone predicts scale (PMCN .670 family).
  - Pooled tokens decode dataset ID (0.98).
  - In-domain gains ≠ transfer.
  - More updates on the same pool hurt transfer (S10, S11).
- **Labels.** Radial vs axial depth confusion alone gives .19163 AbsRel (ROVR, reset E004). One camera height for all scenes (PMCN H03, 1.55 m) broke NYU.
- **V5 code defects.**
  - ViT-L trains at 2,400 tokens and evaluates at 1,800 / 3,600.
  - Negative focal/shift gives invalid base depths (FP32 reproduces it). A feasibility-constrained solver (`depthModelMax/v5/geometry.py`) fixes the synthetic cases but is not wired into any model; 0 of 2,000 local real runs failed (v5_macos §A.5).
  - The FU2 winner's code identity `513aec99…` survives in local commit `ca4328a` (V5-macOS snapshot); the archived copy in `models/v5_continuation/depthModelMax` is deleted. `cloud/source` lacks `v4/frontier.py`.
- **MPS limits.**
  - LayerNorm backward defect (CPU fallback).
  - 3,600-token decoder backward needs 13.1 GB (this Mac has 16 GB).
  - Multinomial issue.
  - MPS FP32 vs CUDA bf16 never compared.
- **Uncertainty is miscalibrated.** PMCN external 39.5% coverage at nominal 90%; H47 TUM 44.4%. V6 risk-coverage is monotone. Do not promise "safe" corrections.
- **Compatibility ≠ probability.** V1/V2 S(q,x) are uncalibrated compatibility scores. Only V6 V605, PMCN posteriors, S6 bins and S7 DMC were normalized distributions. Keep the labels straight in any write-up (AGENTS §5).

Verified by checker 2026-12-24: 85 claims checked, 27 fixed.
