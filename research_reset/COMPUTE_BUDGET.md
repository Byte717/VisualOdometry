# Compute budget (session 4 update, 2026-12-20)

**What changed.** The session-3 proposal of a <= 5 GPU-hour engineering validation (Stages 0-1) is replaced by an automated **startup check of 10-20 minutes** (`deploy/preflight.sh`, `training/preflight.py`), after the environment, data and weights are staged on persistent storage *without a GPU*. At $1.99 per GPU-hour (Lambda A100 PCIe 40 GB list price read 2026-12-19; availability not checked) the check costs **about $0.35-0.70** instead of up to $9.95; on the owner's own RTX cards it costs electricity. The check measures the **complete optimiser step** (real data pipeline, bf16, checkpointing, accumulation) for B1, B1x and E, and the runner turns those numbers into a plan (tier, hours, dollars) before any training.

**Still unmeasured on any GPU:** step times, memory, loader throughput. The tables below are the session-3 *scenario brackets* (assumed utilisation; MacBook measurements are upper bounds on time) re-expressed for the E1 tiers; they are replaced by the preflight measurement on the first GPU host.

## S4.1 Projected cost of experiment E1 (GPU-hours; evaluations add ~5-8 %)
Tiers (`configs/experiment_E1.json`): **full** = 4 arms x 2 seeds x 5,000 steps (8 runs; the session-2 "E-test"), **lite** = B1, B1x, E(0.1) x 2 seeds x 3,000 steps (6 runs), **short** = 4 arms x 2 seeds x 2,000 steps (8 runs); global batch 16, ViT-B, last 4 blocks + decoder trainable. B1x costs 2x B1 per step; E costs 1 + (model share) per step; the share depends on the unmeasured loss/data overhead (scenario multiplier m).
| Hardware / scenario | full | lite | short |
|---|---|---|---|
| A100 40 GB, optimistic | 12.1 h ($24) | 5.3 h ($11) | 4.8 h ($10) |
| A100 40 GB, **central** | **32.4 h ($64)** | **14.9 h ($30)** | **12.9 h ($26)** |
| A100 40 GB, pessimistic | 160 h ($318) | 75 h ($150) | 64 h ($127) |
| RTX 3090, central (own hardware) | 142 h | 65 h | 57 h |
| RTX 4080, central (own hardware) | 104 h | 48 h | 42 h |
(A100 dollars at $1.99/h; 3090/4080 hours are wall-clock on the owner's card; optimistic/pessimistic for those cards: 3090 full 53-701 h, lite 23-331 h; 4080 full 39-512 h, lite 17-242 h.) Example: `--max-usd 60 --usd-per-hour 1.99` = a 30 h cap, 27 h after the 10 % reserve: the central estimate fits `lite` (14.9 h) but not `full` (32.4 h); the runner makes this choice automatically from the measured step times (the optimistic estimate would fit `full`). Evaluation: 24 dev frames x 5 datasets x 3 zooms x 2 regimes = 720 forward passes per evaluation, 6 evaluations per run (full tier) - about 1-3 minutes each on an A100 [estimate].

## S4.2 Fixed costs and storage
| Item | Amount |
|---|---|
| Startup check | 10-20 min GPU (CPU quick mode on the laptop: 5 min, all logic paths except CUDA) |
| Environment + weights on a fresh host | ~10 min and ~3 GB (torch CUDA wheels ~2.5 GB) + 419 MB weights; avoided by reusing the persistent volume |
| Data staging (CPU instance, no GPU) | ~47 GB download, ~15 GB prepared (peak ~20 GB), wall-clock unmeasured (6 parallel shards) |
| Persistent volume to provision | >= 50 GB: corpus 15 GB + 8 final models 3.4 GB + rolling checkpoints 1.9 GB + weights/venv 4 GB + exports |
| Checkpoints | 0.94 GB per ViT-B training checkpoint (model + AdamW + EMA), 0.42 GB final model per arm |

## S4.3 Do not read the numbers as promises
The central scenario assumes the upstream loss and data path cost twice the model compute (m = 3). On the laptop the loss alone cost 3-5 x the model compute (CPU), so the pessimistic column is not unreasonable. If the preflight measures a complete B1 step far above ~2 s per 16 images on an A100-class GPU the plan will select `short` or refuse; **the owner decides the cap with the measurement in hand, which is why the check precedes the approval.**

---
# Session 3 update (kept)


**Read this first.** No GPU was available to this session, so **no GPU throughput or GPU memory was measured**. What exists: exact FLOP counts, a measured MacBook (M5, MPS + CPU loss) profile, a measured upstream-loader rate, and a scenario model whose assumptions are labelled. The scenario column is a bracket, not a measurement; Stage 0-1 (<= 5 GPU-h, `scripts/s3_gpu_stage0.sh`) exists to replace it. Data: `experiments/S3_cost_model/cost_model.json`, `experiments/S3_engineering/*.json`; model: `scripts/s3_cost_model.py`.

## 1. Hardware status and what is proposed
| Item | Status |
|---|---|
| This machine | Apple M5, 32 GB unified memory, torch 2.8.0 MPS/CPU; no CUDA |
| Owner's RTX 4080 / RTX 3090 | **not reachable from this machine; no GPU host is configured (`~/.ssh/config` has no hosts); no remote connection was attempted.** Historical 3090 runs were on Lambda. |
| Preferred path | run Stage 0-1 on the owner's RTX 3090 (24 GB) or RTX 4080 (16 GB), with one detached command (`bash research_reset/scripts/s3_gpu_stage0.sh start`; monitor: `... status`). A 16 GB card may need `gc=1` and batch <= 4; the harness records which cells fit. |
| Cloud (only if the owner has no usable card) - **proposal, NOT provisioned, NOT authorised** | **1x NVIDIA A100 PCIe 40 GB**, Ubuntu + CUDA stack, >= 8 vCPU per GPU for the loader (measured 1.9 samples/s per loader worker on M5 performance cores), >= 100 GB disk. Lambda on-demand list price read on 2026-12-19: **$1.99 per GPU-hour** (availability and tax not checked). Stage 0-1 hard cap 5 h = **<= $9.95 + tax**. The launcher wraps the run in a wall-clock guard (default 18,000 s). |
| Data on the GPU host | the launcher re-fetches the 42 MB of Hypersim/TartanAir samples by range request; the four gated datasets need owner action (DATASET_READINESS.md) |
| Weights | no new weights: ViT-B (419 MB) is copied from `DepthModelMax_Research/models/v4_a1/pretrained/model.pt`; ViT-L (1.3 GB) only if the ViT-L cells are wanted |

## 2. Measured on the MacBook (not comparable with GPU numbers)
**Exact forward FLOPs per image, MoGe-2** (torch FlopCounterMode, matmul + conv; independent of image area in the tested range 512x512 - 768x1024): ViT-B 498 / 976 / 1,464 GFLOP at 1,200 / 2,400 / 3,600 tokens; ViT-L 1,080 / 2,116 / 3,173 GFLOP. The decoder (neck + heads) is 0.24-0.36 TFLOP for ViT-B, i.e. **47 % of the ViT-B forward at 1,200 tokens**, and upstream keeps it in fp32.

**Training step on MPS, ViT-B, batch 2, real data, published area range 250k-1M px, upstream loss run on the CPU** (MPS crashes in the loss, see TRAINING_PIPELINE_REPORT S3.3):
| Mode, tokens | step (s) | model forward | loss (CPU) | backward | loss share |
|---|---|---|---|---|---|
| frozen encoder 1200 tok | 8.6 | 0.58 | 6.23 | 1.67 | 72 % |
| frozen encoder 2400 tok | 9.8 | 1.14 | 6.06 | 2.28 | 62 % |
| last4 1200 tok | 7.9 | 0.55 | 5.56 | 1.64 | 70 % |
| last4 2400 tok | 11.7 | 1.23 | 7.14 | 2.92 | 61 % |
| full 1200 tok | 8.8 | 0.64 | 5.93 | 2.05 | 67 % |
| full 2400 tok, no checkpointing | 71.9 | - | - | - | memory exhausted (30.4 GB driver-allocated of 32 GB): swapping; **with gradient checkpointing 10.8 s and 10.1 GB** |

Model-only forward+backward (surrogate loss, batch 2, 704x704): frozen encoder 1.1 s / 2.3 s, last-4 1.3 s / 2.8 s, full 1.6 s (1,200 tokens) (the 2,400-token full run was noisy under memory pressure: 4.3 s and 13.8 s in two measurements). So **the upstream supervised loss costs 3-5x the model compute on this machine**, and the equal-compute control B1x costs 2x per step while the label-free zoom term costs only the model compute (measured step ratio 1.075 on CPU).
**Inference** (MPS fp32, 1,800 tokens): 2.8 images/s at batch 1 and 4; 1.6 GB / 4.7 GB driver-allocated.
**Upstream threaded data loader** (CPU, M5, 8 workers, published area range): **15.4 samples/s**, about 1.9 samples/s per worker (single Python thread: 3.7 samples/s). A GPU that trains faster than this needs more CPU workers than this laptop has.
**Checkpoint sizes:** ViT-B training checkpoint (model + AdamW + EMA) 938 MB; model alone 419 MB; ViT-L model 1.32 GB.

## 3. Scenario model (assumptions, not measurements)
Per-image time = m x [ encoder FLOPs x (1 + backward factor) / (bf16 peak x u_enc) + 3 x decoder FLOPs / (TF32 peak x u_dec) ], encoder in bf16, decoder fp32/TF32 as upstream's `enable_mixed_precision`; backward factor 0 (frozen), 2/3 (last 4 of 12 blocks; 1/3 for ViT-L), 2 (full); tokens uniform in [1,200, 3,600]. Vendor dense peaks [recalled, not measured]: RTX 3090 71 / 35.6 TFLOP/s, RTX 4080 97.5 / 48.7, A100 312 / 156 (bf16 / TF32). The multiplier m = (model + loss + data + optimiser) / model covers the upstream loss and everything else.
| Scenario | u_enc | u_dec | m | basis for m |
|---|---|---|---|---|
| optimistic | 0.45 | 0.30 | 1.5 | loss on GPU costs half the model compute |
| central | 0.30 | 0.20 | 3.0 | loss costs twice the model compute |
| pessimistic | 0.15 | 0.10 | 8.0 | the MacBook's measured total/model ratio is 4.1-7.8 (loss on the CPU) |
**Cross-checks (weak, different pipelines):** MoGe-2 trained ViT-L for 120k iterations on 32 A100 in 120 h = 3,840 A100-h (batch size not given in the paper text read) which implies 115 A100-seconds per iteration across the cluster; historical RTX 3090 V5 runs processed 1.31 M / 78.5 h = **4.7 images/s** (follow-up, ViT-L decoder training) and 0.48 M / 25.1 h = 5.3 images/s (original V5) with that project's own losses [V], between this model's central and optimistic ViT-L values (2.4 / 7.1 images/s on a 3090). **Correction:** V5_RECONNAISSANCE.md line 792 ("2.38 s per step at batch 8 on 3090") appears to be a mis-transcription of the **2.38 GiB peak inference VRAM** in the table at line 500; it was not used.
Assumed supervised B1 images/s:
| Supervised B1 images/s (assumed) | 3090 opt | 3090 cen | 3090 pes | 4080 opt | 4080 cen | 4080 pes | A100 opt | A100 cen | A100 pes |
|---|---|---|---|---|---|---|---|---|---|
| vitb_frozen | 5.97 | 1.99 | 0.37 | 8.18 | 2.73 | 0.51 | 26.19 | 8.73 | 1.64 |
| vitb_last4 | 5.32 | 1.77 | 0.33 | 7.29 | 2.43 | 0.46 | 23.34 | 7.78 | 1.46 |
| vitb_full | 4.37 | 1.46 | 0.27 | 5.99 | 2.00 | 0.37 | 19.17 | 6.39 | 1.20 |
| vitl_last4 | 7.08 | 2.36 | 0.44 | 9.73 | 3.24 | 0.61 | 31.13 | 10.38 | 1.95 |

## 4. Cost of the planned experiments (GPU-hours; scenario bracket)
| Experiment | 3090 opt | 3090 cen | 3090 pes | 4080 opt | 4080 cen | 4080 pes | A100 opt | A100 cen | A100 pes |
|---|---|---|---|---|---|---|---|---|---|
| baseline_finetune_B1_ViT-B_last4_5k_x16 | 4.2 | 12.5 | 66.8 | 3.0 | 9.1 | 48.8 | 1.0 | 2.9 | 15.2 |
| baseline_finetune_B1_ViT-B_last4_10k_x32 (P1 recipe) | 16.7 | 50.1 | 267 | 12.2 | 36.6 | 195 | 3.8 | 11.4 | 60.9 |
| E-test (8 runs: B1, B1x, E w=0.1, E w=1.0, 2 seeds), ViT-B last4, 5k x16 | 52.9 | 142 | 701 | 38.6 | 104 | 512 | 12.1 | 32.4 | 160 |
| param-matched architecture test (candidate, matched control, B1) x 2 seeds, ViT-B last4+new modules, 10k x32 | 100 | 301 | 1,603 | 73.2 | 220 | 1,171 | 22.8 | 68.5 | 366 |
| intermediate: ViT-L last4, 20k x16, candidate vs B1 x 2 seeds | 50.2 | 151 | 803 | 36.6 | 110 | 585 | 11.4 | 34.3 | 183 |
| larger: ViT-L last4, 10k x256 (MetricAnything-style batch), candidate vs B1 x 2 seeds | 402 | 1,204 | 6,424 | 292 | 877 | 4,679 | 91.4 | 274 | 1,462 |
$ for the A100 reference column at $1.99/h: multiply by 1.99 (e.g. E-test as proposed: $24 / $64 / $318). RTX 3090/4080 rows are the owner's own hardware (marginal cost: electricity). The 8-run test and the B1x/E arms assume the cost ratios of section 2 (B1x = 2x, E = model compute + 1x). The "parameter-matched" row assumes each run costs like B1 (new modules are < 2 % of parameters, E011). Evaluation includes only forward passes; it excludes the standard-benchmark gate set (ten benchmarks, ~8 GPU-h extra at central on a 3090 [assumption]).
Not in the table: data staging (section 6), checkpoint writes (0.9 GB per ViT-B checkpoint, seconds) and run restarts.

## 5. Does the proposed E-test (8 runs x 5,000 steps x batch 16) fit?
The Stage 2-3 budget set in session 2 was <= 30 GPU-h. ✗ = exceeds it.
| Variant (ViT-B, last-4 blocks + decoder) | 3090 opt | 3090 cen | 3090 pes | 4080 opt | 4080 cen | 4080 pes | A100 opt | A100 cen | A100 pes |
|---|---|---|---|---|---|---|---|---|---|
| E-test as proposed (8 runs x 5k x 16) | 52.9 ✗ | 141.9 ✗ | 701.4 ✗ | 38.6 ✗ | 103.7 ✗ | 512.2 ✗ | 12.1 | 32.4 ✗ | 159.9 ✗ |
| E-lite (B1, B1x, E w=0.1; 2 seeds = 6 runs; 3k x 16) | 23.4 | 65.1 ✗ | 330.7 ✗ | 17.1 | 47.6 ✗ | 241.5 ✗ | 5.3 | 14.9 | 75.4 ✗ |
| E-short (8 runs x 2k x 16) | 21.2 | 56.8 ✗ | 280.6 ✗ | 15.4 | 41.5 ✗ | 204.9 ✗ | 4.8 | 12.9 | 64.0 ✗ |
| max steps/run of the 8-run test within 30 GPU-h (batch 16) | 2,836 | 1,056 | 213 | 3,884 | 1,447 | 292 | 12,439 | 4,634 | 937 |
**Answer: no, not on the owner's RTX cards.** The 8x5k test needs 39-53 GPU-h on a 4080/3090 even under the *optimistic* scenario (104-142 h central); on an A100 it fits only if the optimistic scenario holds (12 h) and is marginal under the central one (32 h = $64). Session 2's "12-30 GPU-h" corresponds to the optimistic-to-central A100 column. Options (owner decision, after the Stage-0 measurement): (a) raise the Stage 2-3 budget to 100-150 GPU-h on the 3090/4080 (central), or keep 30 h on an A100 only if Stage 0 measures >= ~8 supervised B1 images/s for last-4 ViT-B (the 8-run test is ~0.9 M B1-equivalent image passes; 0.9 M / 108,000 s = 8.4 images/s at m = 3); (b) run **E-lite** (6 runs: B1, B1x, E(w=0.1), 2 seeds, 3k steps x 16): 15 GPU-h on an A100 (central), 65 h on a 3090; (c) E-short (8 runs x 2k steps). Shorter runs reduce power; the preregistered thresholds are unchanged (STAGED_PILOT.md). The per-step cost is dominated by uncertainty in m, which Stage 0 resolves.

## 6. Storage
| Item | Measured / estimated |
|---|---|
| Converted MoGe-format frame (measured) | Hypersim 0.62 MB (1024x768 JPEG + 16-bit log-depth PNG + meta), TartanAir 0.32 MB (640x480) |
| Network bytes per frame with member-level range access (measured) | Hypersim 0.32 MB (JPEG + float16 depth; normals not needed), TartanAir 2.15 MB (PNG + npy) |
| Six-dataset subset, 30,000 frames | ~10-30 GB converted (0.3-1 MB/frame; **ARKit/Taskonomy/AV2/IRS frame sizes unmeasured**); download volume unknown for the four gated datasets (archive-packaged datasets can cost 2-4x) |
| Dev families (SUN RGB-D non-NYU, TUM, nuScenes val) | ~25 GB (estimate, unchanged) |
| Checkpoints | E-test 8 runs x (0.94 rolling + 0.84 model/EMA) ~ 14 GB; ViT-L runs ~3 GB per training checkpoint [estimated x3.2] |
| Session-3 MacBook usage | peak scratch ~4.3 GB (see manifests/storage_ledger_s3.json); retained < 20 MB |

---
# History: sessions 1-2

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
