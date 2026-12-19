# Final recommendation — research_reset session 2 (2026-12-19)

Session 1's recommendation (A. NOT READY; next step E020) is preserved in git history (commit 70537a6) and summarised in RESEARCH_JOURNAL.md.

## Conclusions
- **Architectural modifications: A. NOT READY.** No architectural candidate has supporting evidence (seven investigated across two sessions; three new prototypes this session, each rejected by a preregistered mechanistic check).
- **Training pipeline + the zoom-consistency objective: B. READY FOR CONTROLLED GPU PILOT** — Stages 0–3 of STAGED_PILOT.md only, capped at 35 GPU-hours. The objective is the only candidate whose target passed its preregistered gate. Substantial training is not justified.
- **Large-scale training: no.**

## 1. Which data methodology has actually been implemented?
The published **MoGe-2 recipe**, executed with the **unmodified upstream code** for everything per sample: dataset sampling with the published weights, per-batch aspect/area sampling, camera-aware perspective augmentation (virtual rotation, FoV change, crop, planar re-projection), disparity-space depth interpolation, normals, masks, metric/relative handling, all losses with the published per-label-type weights, and the optimiser/scheduler builders. Around it: a trainer port with selective freezing, gradient accumulation, EMA, clipping, mixed-precision hooks, and bitwise-exact resume; scene-isolated split indices with locked-scene exclusion; a format writer; and conversion primitives for every depth convention in the 24-dataset mixture. 22 new tests pass (54 in total).
**Not implemented or verified:** conversion of any real dataset file (no dataset downloads were authorised); HDF5/EXR/PFM readers (missing packages); multi-GPU/Accelerate and bf16 (no CUDA locally); MoGe-2's refined real-data labels (release status unverified). Full reproduction of MoGe-2 training is **not** claimed (TRAINING_PIPELINE_REPORT.md, DATASET_READINESS.md).

## 2. Which architecture should we build upon?
**MoGe-2, unmodified** (ViT-B for screening, ViT-L for confirmation). Reasons:
- Its complete published recipe now runs locally with upstream code.
- It is the best single model on the V6 LOFO cohort.
- MetricAnything (same architecture, retrained on ≈ 20 M pseudo-labels) shows the architecture can absorb data-driven gains: on the 191-image cohort, native unknown-K scale error 0.120 vs 0.127 for MoGe-2 ViT-L.

FoundationGeo now has public training code (verified this session) but is the least camera-consistent MoGe-family model (E020). It remains the transfer target, not the base.

## 3. Which architectural modifications are worth testing at realistic scale?
**None at present.**

| Modification | Preregistered local check | Outcome |
|---|---|---|
| P1 layer-separated (DPT-style) fusion | E021 probe | the sum is the best linear representation; no lost geometry |
| P2 normal-guided refinement | E022 | head knows +3.0°, but propagation gives −0.1° and shape +2.9 % |
| P3 camera-coupled scale | coupling check on E020 records | removes ≤ 0.015 of |Δ| |
| UniDepthV2-style camera module | E020 | least consistent model audited |
| GLX, regional field, distillation (session 1) | E012, H001 | worse than plain fine-tuning, or contradicted |

All prototypes remain implemented and tested (`models/modules.py`) for future use if new evidence appears.

**The one training-level change worth a small test:** the label-free zoom-consistency objective (architecture unchanged), as a gated Stage-2 experiment.

## 4. What evidence supports each?
For the zoom-consistency objective:
- **E020:** the failure is confirmed in all six checkpoints audited. Under unknown intrinsics, five checkpoints change metric depth by 0.10–0.22 log for a 1.5× zoom, and zoomed-view scale error rises 45–69 %.
- **E014:** the objective is optimisable once encoder blocks adapt (−29 % training-pair inconsistency).

Against it:
- No local accuracy gain (E012), and accuracy costs at high weight on 140 images (E013/E014).
- Every model's focal estimate under-responds to zoom, even though MoGe-2 already trains with FoV-crop augmentation. This suggests part of the inconsistency is focal/scale ambiguity that no training signal can remove without camera information.

Prior probability of a ≥ 3 % gain on camera-shifted development data: judged **low to moderate (~20–30 %)**. That is a judgement, not a measurement.

## 5. What did E020 establish?
(E020_AUDIT_REPORT.md)
1. The failure mode exists in MoGe-2 B/L, MetricAnything, FoundationGeo, UniDepthV2 and DA3-Metric. It is not an interpolation artefact: controls ≤ 0.03, and it is larger on images that needed no upsampling.
2. **Preregistered gate:** stop rule not triggered (FoundationGeo 0.149 ≥ 0.04); proceed rule met (FoundationGeo, MetricAnything; also UniDepthV2).
3. **FoundationGeo's focal-diverse training does not resolve it**, so zoom-consistency is not deprioritised on that ground.
4. **Two components:**
   - a near-zero-mean, per-image context effect with known focal (0.06–0.12), common to all families;
   - a systematic unknown-intrinsics component from under-responding focal estimates (37–89 % of the true change).
   Known intrinsics remove the systematic part. DA3's explicit-focal design keeps zoomed accuracy nearly intact given K (scale error +12 %).
5. It establishes a failure mode, **not** the effectiveness of any remedy.

## 6. What remains unknown?
- Whether any change improves accuracy at realistic data diversity: no GPU experiment has been run.
- How much of the camera inconsistency is learnable versus ambiguous.
- Real-data correctness of the 24 dataset conversions.
- GPU throughput and memory: all estimates are unmeasured.
- Depth Pro / Depth Pro 2 and Metric3D v2 camera behaviour.
- The full novelty landscape for consistency objectives.

## 7. What is the cheapest scientifically meaningful GPU experiment?
**Prerequisite: Stage 0–1 (engineering, ≈ 2–5 GPU-h).**
- Upstream-vs-port loss parity on one batch.
- B0 evaluation parity with the MacBook numbers.
- Throughput and memory table.
- Real-sample checks of six datasets.

**Then the Stage 2–3 "E-test" (≈ 12–30 GPU-h).**
- Setup: MoGe-2 ViT-B; last 4 blocks + decoder trainable; 6-dataset subset (Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy, Argoverse2; ≈ 30 k frames; published weights renormalised); 5 k steps × batch 16.
- Arms: **B1**, **B1x** (equal-compute control), **E (w = 0.1)**, **E (w = 1.0)** × 2 seeds.
- Evaluation: SUN RGB-D non-NYU + TUM (V6 train/dev buckets) + nuScenes validation keyframes, at zoom factors {1, 1.5, 2}, U and K.
- Gate S3 (EXPERIMENTAL_PROTOCOL.md / STAGED_PILOT.md): ≥ 2 % composite raw-AbsRel improvement averaged over zooms versus **both** B1 and B1x, 95 % interval excluding 0, consistent across seeds, and no more than 1 % worse at zoom 1.

Estimated total **≈ 15–35 A100-hours (≈ $20–90)**, versus 105–420 A100-h in session 1's plan.

## 8. What exact authorisation is required next?
1. **Compute:** one A100/H100-class GPU for at most **5 GPU-hours** (Stages 0–1). Then, only if Stage-0 parity passes, at most **30 further GPU-hours** (Stages 2–3). Detached, monitored workflow; no other training.
2. **Data, on the GPU machine only (not the MacBook): at most 100 GB.** This covers:
   - subsets of Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy and Argoverse2;
   - SUN RGB-D (non-NYU sensors) and TUM RGB-D (V6 train/dev buckets only);
   - nuScenes validation keyframes.
   The owner must accept the licences: ARKitScenes, Taskonomy, Argoverse 2 (CC BY-NC-SA), and nuScenes registration.
3. **Software, in a GPU-machine virtual environment:** `accelerate`, MoGe's `pipeline` package, `h5py`, `OpenEXR`, `pyarrow`.
4. **Not requested:** large-scale training, architecture pilots, further weight downloads.

**Zero-compute alternative with measured value:** support optional known intrinsics at inference (e.g. EXIF focal). This lowers composite AbsRel by 16–17 % for MoGe-2 ViT-L on this cohort (E001, exposed data) and removes the systematic zoom component. It is a deployment improvement, not a research contribution.
