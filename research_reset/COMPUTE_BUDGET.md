# Compute budget

**No GPU throughput was measured in this session.** Every GPU number below is an estimate with stated assumptions; measured numbers are marked [MEASURED] and are MacBook-only.

## 1. Anchors
| Anchor | Value | Source |
|---|---|---|
| MoGe-2 ViT-L full training | 120k iterations, 32 A100, 120 h ≈ **3,840 A100-h** | MoGe-2 paper [P] |
| MoGe-2 ablations | ViT-B, 100k iterations (cost not given) | MoGe-2 [P] |
| FoundationGeo full | 55k + 20k iterations on 32 H20 | FoundationGeo [P] |
| FoundationGeo controlled ablations | ViT-L, 5 % stratified subsets, 40k iterations, 8 H20 | FoundationGeo [P] |
| MetricAnything fine-tune from MoGe-2 | 10k steps on 80 H200 | MetricAnything [P] |
| MoGe-2 inference | 326 M params; 1200 tokens 29 ms FP16 / 82 ms FP32 on A100 | MoGe-2 Table B.3 [P] |
| Project history | V4-A1 0.276 GPU-h; V5 follow-up decoder 80.4 GPU-h (RTX 3090 / Lambda) | project records [V] |
| MacBook (this session) | ViT-B frozen-encoder decoder training ≈ 0.28 s per view-pass at 1200 tokens (MPS fp32); ViT-L inference 0.80 s at 1800 tokens | [MEASURED] |

## 2. Throughput assumption for the GPU pilot
The MoGe recipe is loss-heavy (per-sample ROE alignment, multi-scale local losses) and data-loading heavy, so FLOP-based estimates overstate throughput. If MoGe-2 used a global batch B over 120k iterations in 3,840 A100-h, its throughput was 120k·B / 13.8 M s: 0.6 img/s/GPU (B = 64) … 2.2 img/s/GPU (B = 256). The batch size was not read in this session. **Assumed training throughput per A100-class GPU (bf16, ViT-L, ~1,800 tokens): 2–8 images/s; ViT-B: 5–20 images/s.** The first pilot job must measure this in its first 200 steps and re-plan.

## 3. Pilot cost estimate (controlled GPU pilot, TRAINING_PLAN.md)
| Stage | Arms × seeds | Iterations × batch | Images seen per run | GPU-h per run (range) | Total GPU-h |
|---|---|---|---|---|---|
| P-0 throughput + parity smoke | 1 | 200 × 32 | 6.4 k | 0.1–0.4 | ≤ 1 |
| P-1 ViT-B screen (B1, B2, E, E+A, A) | 5 × 2 | 10k × 32 | 320 k | 4.4–18 | **44–180** |
| P-2 ViT-L confirmation (B1 vs best) | 2 × 2 | 10k × 32 | 320 k | 11–44 | **44–178** |
| P-3 transfer to FoundationGeo (B1 vs best) | 2 × 1 | 5k × 32 | 160 k | 6–22 | 12–44 |
| Evaluation (all checkpoints, ~10 benchmarks + dev families) | — | — | ~30 k images × 25 ckpts | — | 5–15 |
| **Pilot total** | | | | | **≈ 105–420 A100-h** |

Cost at an assumed $1.2–2.5 per A100-hour (market range, not quoted): **≈ $130–1,050**. H100-class GPUs would cut hours by roughly 2× at a higher hourly price.

## 4. Large-scale training (only after the pilot gate; not requested now)
| Scenario | Basis | GPU-h |
|---|---|---|
| Full MoGe-2 ViT-L recipe, modification vs identically trained baseline, 1 seed each | 2 × 3,840 A100-h (paper anchor) | ≈ 7,700 |
| Fine-tuning regime (MetricAnything-style: ~10k steps at large batch on the full mixture), 2 arms × 2 seeds | 4 × (10k × 256 images / 2–8 img/s) | ≈ 350–1,400 |

The fine-tuning regime is the realistic target for this project; full retraining is not proposed.

## 5. Storage and data transfer
| Item | Estimate |
|---|---|
| Pilot training subset (≈ 117 k frames, 24 datasets, MoGe-2 weights) | ≈ 160 GB on disk; peak download 2–4× for archive-packaged datasets |
| Development families (SUN RGB-D non-NYU, TUM, nuScenes val keyframes) | ≈ 25 GB |
| Standard benchmarks (NYU, KITTI, ETH3D, iBims-1, DIODE, DDAD, HAMMER, Sintel, Spring, GSO) | ≈ 30–60 GB (some may already exist on Lambda) |
| Checkpoints (ViT-L full model 1.3 GB fp32; modules ≤ 10 MB) | ≤ 50 GB for the pilot |
| MacBook | none (the 30 GB campaign cap rules out pilot data on the laptop) |

## 6. Inference overhead (to be filled with E011 measurements)
See `experiments/E011_overhead/overhead.json` and LOCAL_EXPERIMENT_REPORT.md §5.

![compute estimate](figures/fig_compute_estimate.png) — ESTIMATES, not measurements.


---
**Session 2 (2026-12-19):** the single-pilot cost plan is superseded by STAGED_PILOT.md (first decision point after ≈ 15–35 GPU-h, Stages 0–3). The arms and gates here still define the zoom-consistency test; the upstream-recipe trainer now exists (`training/trainer.py`, TRAINING_PIPELINE_REPORT.md). E020 results: E020_AUDIT_REPORT.md.
