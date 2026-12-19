# Staged GPU pilot (replaces the single 105–420 A100-h pilot of session 1)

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
