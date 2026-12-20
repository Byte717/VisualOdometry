# Staged GPU pilot (session 4 note first, session-3 text below)

**Session 4 (2026-12-20):** Stages 0-1 are replaced by the automated 10-20 minute startup check (`deploy/preflight.sh`; GPU_READINESS.md, DEPLOYMENT.md) run after CPU-only staging of environment, data and weights on persistent storage. Stage 2-3 is prepared as experiment E1 (`configs/experiment_E1.json`, `training/run_experiment.py`): arms B0 / B1 / B1x / E(w = 0.1, 1.0), seeds 0 and 1, tiers full / lite / short chosen automatically from the measured step time and the owner's cap. Arms, controls and Gate S3 thresholds are unchanged (the gate is implemented in `training/analysis.py`). **Still not started and still requiring the owner's explicit spending approval** (`train.sh start --max-usd N`).

---
# Staged GPU pilot (revised in session 3, 2026-12-19)

**Nothing here is authorised or has been run on a GPU.** Stages 0-1 are now *prepared and dry-run* (CPU/MPS); Stages 2-3 are *not to be started* and need separate authorisation after the Stage 0-1 numbers are reviewed. The arms, controls, statistics and thresholds below are **unchanged from session 2** (EXPERIMENTAL_PROTOCOL.md is the pre-registration); only the budget and the Stage 0-1 content change.

## 1. Stage 0-1 (engineering validation) - ready to run, <= 5 GPU-hours, one GPU
**Command (detached; survives SSH logout; returns immediately):** `bash research_reset/scripts/s3_gpu_stage0.sh start`. **Monitor (foreground, read-only):** `bash research_reset/scripts/s3_gpu_stage0.sh status` (add `follow` to tail the log). It stops at the first failed phase and leaves the failure in `STATUS`. Wall-clock guard 18,000 s (needs `timeout`/`gtimeout`; Linux has it; the launcher warns if absent). Verified on the MacBook this session: the detach, phase log and status commands work (a dry run on CPU was started and then killed on purpose during phase 4).
| Phase | Content | Pass criterion | Time estimate |
|---|---|---|---|
| 1-2 | preflight (GPU, checkpoint present, no downloads of weights), venv (reused if present), imports of accelerate, h5py, OpenEXR, pyarrow, pipeline | imports succeed | minutes |
| 3-4 | re-fetch 42 MB of Hypersim/TartanAir samples (range requests), convert, real-data checks (alignment, units, range vs planar, masks, intrinsics, normals, augmentation geometry) | identical conclusions to `experiments/S3_real_data/results.json` | ~5 min |
| 5 | upstream `train_moge12.py` vs port on the same batches, on CUDA | losses within 1e-3 relative; parameters within the device's own straight-vs-straight floor | ~10 min |
| 6 | inference parity vs E001 (12 images; SKIPs unless the 645 MB V5 cohort is copied to the host), real-data loading, forward/backward + freezing, accumulation equivalence, optimiser/EMA, checkpoint/resume with determinism floor, zoom hook, **bf16 mixed precision on CUDA**, 300-step sanity training | each test PASS in `cuda_results.json` | ~30-60 min |
| 7 | throughput/memory grid: ViT-B x {frozen, last-4, full} x {1,200, 2,400, 3,600 tokens} x batch {2,4,8} x checkpointing {off, on}, bf16, 8 steps per cell, each cell in its own process (a crash is recorded, not fatal); inference at batch 1 and 4 | measured table replaces COMPUTE_BUDGET.md section 3 | ~1-2 h |
**Not included, deliberately:** E/B1x training arms (they are Stage 2), ViT-L cells (need the 1.3 GB ViT-L checkpoint copied to the host; add `ckpt=<path>` to the grid command if wanted), multi-GPU/DDP. Reserve ~1.5 GPU-h for re-runs.
**New measurement that decides Stage 2:** the Stage-7 table gives the supervised B1 images/s and the loss share on the real hardware; plug into `scripts/s3_cost_model.py` (replace the scenario multipliers) to get the Stage 2 budget.
**Known risks on the GPU host:** (i) the 16 GB RTX 4080 may not fit batch 8 / 3,600 tokens without checkpointing; (ii) `torch.multinomial` is fine on CUDA as far as known but is untested here; (iii) the loader needs >= 8 CPU workers to exceed 15 images/s; (iv) bf16 + gradient checkpointing together are untested.

## 2. Stage 2-3 (the research pilot): revised budget logic, NOT authorised
Arms (unchanged): **B1** (identically fine-tuned baseline), **B1x** (equal-compute control: one extra supervised, independently FOV-augmented view per image), **E** (zoom consistency, asym, weights 0.1 and 1.0), optional E-sym / E-scaleonly ablations; seeds >= 2; ViT-B, last 4 blocks + decoder trainable. Gate S3 thresholds (unchanged): composite raw AbsRel (U, mean over zoom factors {1, 1.5, 2}) improves >= 2 % over **both** B1 and B1x with the 95 % scene-clustered interval excluding 0 and the same sign in both seeds; no more than 1 % worse at zoom 1; no development family worse by > 3 %; H2 mechanism (|Delta| reduced >= 25 %).
| Design | Runs x steps x batch | GPU-h (3090 optimistic / central) | (A100 optimistic / central) | fits 30 GPU-h? |
|---|---|---|---|---|
| E-test as proposed | 8 x 5,000 x 16 | 53 / 142 | 12 / 32 | only A100, optimistic (central marginal) |
| E-lite | 6 x 3,000 x 16 (B1, B1x, E 0.1; 2 seeds) | 23 / 65 | 5 / 15 | A100 yes; 3090 only optimistic |
| E-short | 8 x 2,000 x 16 | 21 / 57 | 5 / 13 | A100 yes; 3090 only optimistic |
Shorter runs lose power and may be too short for the zero-initialised or lightly-coupled objective to act (E014: encoder adaptation needed); the choice between "more budget" and "shorter runs" is the owner's, **after** Stage 0-1. The numbers are scenario brackets (COMPUTE_BUDGET.md section 3-5), not measurements.
**Data prerequisite for Stage 2:** the six-dataset mixture is **not ready**: only Hypersim and TartanAir are validated on real files; ARKitScenes, Taskonomy and Argoverse 2 need licence acceptance by the owner and IRS needs a manual download (DATASET_READINESS.md). A two-dataset (Hypersim + TartanAir, weights 0.5/0.5) pipeline-level pilot is technically ready but has no real-sensor label types (B, C), so it cannot test the objective's effect on real-camera data.
**Evaluation data prerequisite:** SUN RGB-D (non-NYU), TUM, nuScenes val keyframes are not downloaded (~25 GB, nuScenes registration); they are unseen *dataset families* for MoGe-2 only (INDEPENDENCE_AUDIT.md).
**Independence caveat for interpretation:** the pilot's training data are inside MoGe-2's own training mixture, so a held-in improvement is not adaptation evidence (INDEPENDENCE_AUDIT.md section 4).

## 3. Later stages (unchanged in intent, budgets re-expressed with the scenario model; none authorised)
| Stage | Purpose | GPU-h (A100 opt/central; 3090 central) |
|---|---|---|
| 4 Extended: ViT-L last-4, 20k x 16, candidate vs B1, 2 seeds | confirm the effect at ViT-L | 11 / 34 ; 151 |
| 5 Replication / ablations / scale: 3rd seed, ablations, MetricAnything-style 10k x 256 batch, ViT-L | paper-grade | 91 / 274 ; 1,204 per candidate-vs-B1 x 2 seeds, before ablations |

---
# Session 2 design (kept for history; superseded where it conflicts with the above)


**Nothing here is authorised or has been run.** GPU numbers are estimates; Stage 1 exists to replace them with measurements. Throughput assumptions: frozen-encoder ViT-B training 15–40 images/s per A100-class GPU; partially unfrozen ViT-L 4–10 images/s (MoGe losses and per-sample alignment are expensive; MoGe-2's own run implies ≈ 0.6–2.2 images/s/GPU for full ViT-L training, COMPUTE_BUDGET.md §2).

## Candidates entering the pilot
| ID | Change | Why it needs a GPU (local limits) | Screening configuration |
|---|---|---|---|
| P1 layer-separated fusion | DPT-style separate injection of ViT layers into MoGe-2 neck levels (`variant=lsf`), zero-init | decoder must learn to use the new inputs on diverse data | encoder frozen (mechanism is decoder-side), ViT-B |
| P2 normal-guided refinement | differentiable plane-propagation of normal-head geometry into the point map (`variant=ngr`) | learned weights/gates need diverse labelled data | encoder frozen, ViT-B |
| E zoom consistency (objective) | label-free loss (`research.zoom_consistency`) | E014: needs encoder adaptation; small data cannot show accuracy | last 4 blocks unfrozen, ViT-B |
Controls in every comparison: **B1** identical fine-tuning of the unmodified model; **P1-ctrl** = `lsf_ctrl` (identical parameters fed the already-available summed map); for P2 a parameter-matched control is unnecessary (≈ 0.03 M parameters) but a *gate-fixed-at-zero* control isolates the refinement from extra capacity; for E the equal-compute control **B1x** (extra supervised view). Which candidates actually enter is decided by E021/E022/E020 (FINAL_RECOMMENDATION.md).

## Stages
| Stage | Purpose | Work | Minimum viable compute | Data | Exit criterion |
|---|---|---|---|---|---|
| **0** Loader, trainer, hardware validation | prove the stack on the GPU host | install deps (accelerate, pipeline, h5py, OpenEXR, pyarrow); run upstream `train_moge12.py` and the research_reset port on the same fixture batch (identical loss); convert 50 real samples per pilot dataset and check planes/intrinsics; B0 evaluation parity with E001 on the 191-image cohort | **1–3 GPU-h** (1 GPU) | ≈ 5 GB samples | parity < 1e-5 loss; median per-image |ΔAbsRel| < 0.002 vs MacBook |
| **1** Throughput and memory | replace every estimate | images/s and peak memory for {ViT-S, ViT-B, ViT-L} × {frozen, last-4, full} × {1,200, 2,400 tokens} × bf16/checkpointing, baseline and each variant (100 steps each) | **1–2 GPU-h** | as Stage 0 | measured table; Stage 2 budget re-planned |
| **2** Short paired runs | first accuracy signal at realistic data diversity | ViT-B, 6-dataset subset (Hypersim, TartanAir, IRS → A; ARKitScenes, Taskonomy → B; Argoverse2 → C; ≈ 30 k frames, published weights renormalised); 5 k steps × batch 16; arms B1, P1, P1-ctrl, P2, P2-gate0 (+ B1-last4, E-last4, B1x-last4 if E020 passes) × 2 seeds | **4–15 GPU-h** for 10 frozen-encoder runs; +6–20 GPU-h for the 6 last-4 runs | ≈ 40–60 GB | training curves stable; no arm worse than B1 on the held-in dev split by > 2 % |
| **3** Intermediate evaluation | predeclared development evaluation | all Stage-2 checkpoints on SUN RGB-D non-NYU + TUM (V6 train/dev buckets) + nuScenes val keyframes, U and K, zoom factors {1, 1.5, 2}; paired per image, scene-clustered bootstrap | **1–2 GPU-h** | ≈ 25 GB | **Gate S3:** candidate beats B1 **and** its control by ≥ 2 % composite raw AbsRel (or ≥ 3 % shape AbsRel for P1/P2) with the 95 % interval excluding 0 and the same sign in both seeds; no dev family worse by > 3 % |
| **4** Extended training | only for candidates passing S3 | ViT-L, last-4 blocks + decoder, 20 k steps × batch 16, candidate vs B1 × 2 seeds; then the same on FoundationGeo for transfer | **40–80 GPU-h** | full 24-dataset subset (≈ 160 GB) | S3 criteria reproduced on ViT-L |
| **5** Replication, ablations, scale | paper-grade evidence | third seed, component ablations, full-mixture fine-tuning (MetricAnything-style 10 k steps at large batch), fresh pre-registered final cohort | **300–1,500 GPU-h** | full mixture | separate approval |

**First decision point after ≈ 7–22 GPU-h** (Stages 0–3, frozen-encoder arms only), at an assumed $1.2–2.5/A100-h ≈ **$10–55**, instead of committing 105–420 GPU-h to an unvalidated design.

## Cost-reduction levers and what they preserve
| Lever | Saves | Preserves the mechanism? |
|---|---|---|
| ViT-B instead of ViT-L for screening | ≈ 3× | yes for P1/P2 (decoder-side; layer structure exists at any size); MoGe-2's own ablations use ViT-B |
| Frozen encoder (cached features impossible with augmentation, but no encoder backward) | ≈ 2× | yes for P1/P2; **no** for E (needs encoder adaptation, E014) |
| Last-4-blocks unfreezing instead of full | ≈ 1.5× | partially for E (E014 shows the inconsistency moves when blocks adapt) |
| 6-dataset subset | data volume ≈ 4× smaller | covers all label types and depth conventions; not the published mixture |
| ViT-S (35 M) | ≈ 6× vs ViT-L | uncertain: capacity-limited representations may mask P1; use only for Stage 1 timing |
| Progressive unfreezing (decoder → last blocks) | avoids early encoder damage (E014: encoder lr 1e-5 without warm-up broke the model in 3 steps) | yes |

## Risks specific to the staged design
- A 5 k-step frozen-encoder run may be too short for a new decoder pathway to be used; Stage 2 logs the norm of each zero-initialised projection to detect "never switched on".
- Dev families are all V6-exposed and two are small; Stage 3 is a screening gate, not a claim.
- The 6-dataset subset changes the data distribution relative to the base checkpoint's training; both arms share it, but absolute numbers will not match MoGe-2's.
