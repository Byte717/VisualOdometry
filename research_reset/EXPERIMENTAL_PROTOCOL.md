# Experimental protocol (pre-registration draft for the controlled GPU pilot)

Status: **draft, to be frozen (hash recorded) before the first pilot job is launched.** Nothing here has been run on a GPU. The pilot is conditional on the E020 audit gate (FINAL_RECOMMENDATION.md §20).

## 1. Hypotheses
- **H1 (primary).** Fine-tuning MoGe-2 with the inherited recipe **plus** the label-free zoom-consistency objective (arm E) lowers raw metric AbsRel under unknown intrinsics on *base-unseen development families*, averaged over camera zoom factors k ∈ {1, 1.5, 2}, relative to the identically fine-tuned baseline B1.
- **H2 (mechanism).** E reduces the zoom inconsistency |Δ| = |log GM(D(zoom_k I)) − log GM(D(I)|window)| on the same development images (GM = geometric mean over mutually valid pixels).
- **H3 (no harm).** At k = 1 (the native camera), E is not worse than B1 by more than 1 % (raw, U), and the oracle-scalar (shape) AbsRel is not worse by more than 2 %.
- **H4 (attribution).** E's gain exceeds the equal-compute control B1x (which spends the same extra forward pass on an independent FOV-augmented supervised view).

## 2. Arms (all share data, sampling, augmentations, upstream losses, optimiser, schedule, steps, seeds, evaluation)
| Arm | Difference from B1 | Purpose |
|---|---|---|
| B0 | no training | reference |
| B1 | — | identically trained baseline |
| B1x | + one extra supervised, independently FOV-augmented view per image | equal-compute control |
| E | + L_zc (asym, weight 0.1, k ∈ [1.25, 2]) | candidate |
| E-sym | L_zc symmetric | ablation: which view should move |
| E-scaleonly | L_zc gradient only into the scale MLP | ablation: which pathway learns the cancellation |
| A+E (optional) | + GLX module | only if the local screen supports GLX (it did not; see LOCAL_EXPERIMENT_REPORT.md) |

Equal-step comparison: E vs B1. Equal-compute comparison: E vs B1x. Both are reported.

## 3. Data
- Training: the 24-dataset MoGe-2 mixture, stratified subset (DATASET_MANIFEST.json, `pilot_frames`), MoGe-2 weights renormalised; frames grouped by scene/log; V6 locked ARKit visits and AV2 logs excluded by id.
- **Development (ranking):** SUN RGB-D non-NYU sensors and TUM RGB-D (V6 train/dev buckets only), nuScenes validation keyframes (LiDAR projected to planar depth). Groups: SUN capture session, TUM sequence, nuScenes scene.
- Zoomed evaluation views are generated from the GT sample with `data/interface.py::zoom` (crop + resize; K updated; depth unchanged; nearest label sampling), k ∈ {1, 1.5, 2}, central window.
- **Gate only (never ranks):** the 10 standard MoGe-2 benchmarks (exposed for this project) at k = 1, and the same at k = 1.5 for camera robustness.
- **Final (once, after the decision):** a fresh pre-registered cohort chosen before the pilot starts (DATA_METHODOLOGY.md §3). V6 confirm/final partitions are not used unless the owner explicitly releases them.

## 4. Metrics (protocol stated next to every number)
Raw metric AbsRel (primary), SqRel, RMSE, log RMSE, SILog, δ1–δ3; oracle-scalar AbsRel (shape, diagnostic); median-aligned AbsRel; per-image log-scale error; boundary-band AbsRel and depth-edge F1 where GT supports them; |Δ| zoom inconsistency; regimes U (primary) and K (secondary); coverage (scored/valid GT pixels) and prediction failures. Mean over images within family; **composite = geometric mean over families of the family means.**

## 5. Statistics
- Paired per-image differences vs B1 on identical pixels.
- 95 % intervals: scene-clustered bootstrap (4,000 resamples), stratified by family; scenes resampled with all their images.
- Each seed reported separately; the decision uses the seed-mean point estimate and requires the sign to agree in both seeds.
- Families with fewer than 20 scene groups are reported but cannot by themselves pass or fail a gate.

## 6. Decision rules
| Gate | Rule |
|---|---|
| **G1: ViT-B pilot → ViT-L confirmation** | H1: composite raw AbsRel (U, mean over k) improves ≥ 3 % vs B1 with the 95 % interval excluding 0, sign agreeing in both seeds; H3 holds; E beats B1x; no development family worse than B1 by > 3 %; H2: |Δ| reduced ≥ 25 % |
| **G2: ViT-L → FoundationGeo transfer + larger-scale request** | G1 criteria reproduced on ViT-L (≥ 3 %, interval excluding 0) and the standard-benchmark gate shows no benchmark worse than B1 by > 3 % at k = 1 |
| Stop | Any of: H3 violated; E ≤ B1x; gain < 2 % at ViT-B; collapse (dev SD of predicted log s falls > 30 % below B1's) |

Interpretation bands from the campaign prompt apply to the confirmed effect size (< 2 % weak, 2–5 % worth investigating, 5–10 % promising, > 10 % strong; > 15 % triggers a confound audit).

## 7. Integrity rules
- No ground truth, ground-truth scale or intrinsics enter any deployable prediction; K-regime numbers are labelled.
- The protocol file, data manifest, code digest (`git rev-parse HEAD` of a commit containing `research_reset/`) and seeds are recorded before launch.
- Ranking uses development families only; gate sets may veto but never rank; final results never feed back.
- Every failure, exclusion and incomplete run is reported.


---
**Session 2 (2026-12-19):** the single-pilot cost plan is superseded by STAGED_PILOT.md (first decision point after ≈ 15–35 GPU-h, Stages 0–3). The arms and gates here still define the zoom-consistency test; the upstream-recipe trainer now exists (`training/trainer.py`, TRAINING_PIPELINE_REPORT.md). E020 results: E020_AUDIT_REPORT.md.


---
**Session 3 (2026-12-19):** arms, hypotheses and thresholds above are unchanged. Budget and design options: STAGED_PILOT.md section 2 and COMPUTE_BUDGET.md section 5 (the 8 x 5,000-step design exceeds 30 GPU-h on RTX cards). Independence wording for every evaluation family: INDEPENDENCE_AUDIT.md (dataset family unseen for MoGe-2 only; image/scene/camera independence not shown). The six-dataset training mixture is only 2/6 validated (DATASET_READINESS.md).

**Session 4 (2026-12-20):** the protocol is implemented as `configs/experiment_E1.json` + `training/run_experiment.py` + `training/analysis.py` (paired, scene-clustered bootstrap, both controls, seed agreement, zoom-1 no-harm, family no-harm, H2). Deviation: the dev frames are scene-held-out frames of the training families (not SUN RGB-D / TUM / nuScenes, which are not staged); the result is a screening gate (GPU_READINESS.md section 3).
