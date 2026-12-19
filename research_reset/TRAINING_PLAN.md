# Training plan (prepared; NOT executed; requires explicit approval)

Direction this plan is prepared for: **camera-consistent metric scale** — the inherited MoGe-2 recipe plus the label-free zoom-consistency objective (candidate E), evaluated against an identically fine-tuned baseline. **The plan is conditional:** it is executed only if the zero-training audit E020 passes its pre-registered gate and the owner approves compute and data (FINAL_RECOMMENDATION.md: conclusion A, NOT READY). Rationale: ARCHITECTURE_DECISION.md. Machine-readable draft: `configs/pilot_P1.json`. Upstream recipe: `configs/upstream_moge2_train_v2.json` (exact copy, sha256 recorded).

## 1. Model
| Item | Choice | Source |
|---|---|---|
| Pilot checkpoint | MoGe-2 ViT-B normal (104.7 M params) | MoGe-2 uses ViT-B for its own ablations |
| Confirmation checkpoint | MoGe-2 ViT-L normal (330.9 M) @ b135031b | base model |
| Transfer checkpoint | FoundationGeo-1.1 (re-download) | strongest MoGe-family model |
| Architecture change | none for E (objective only); GLX (≈ 1.9 M params on ViT-L) only if re-justified | — |
| Trainable | all parameters (encoder at 0.1× head rate), as in the upstream recipe | upstream config |
| Frozen | none (an encoder-frozen variant is a cheaper fallback if memory forces it; it must then be used in *every* arm) | — |

## 2. Data
24-dataset MoGe-2 mixture, stratified subset ≈ 117 k frames (≈ 1.3 %), upstream per-dataset weights, label types A/B/C and per-dataset FOV ranges unchanged (DATASET_MANIFEST.json). Development families and evaluation: EXPERIMENTAL_PROTOCOL.md.

## 3. Optimisation (fine-tuning a converged checkpoint)
| Setting | Value | Source / reason |
|---|---|---|
| Optimiser | AdamW, groups: backbone / head (+ new modules with head rate) | upstream |
| Peak learning rates | backbone 2.5e-6, head 2.5e-5 | MetricAnything's published MoGe-2 fine-tuning recipe |
| Warm-up / schedule | 1,000 steps linear, then cosine to 0 | MetricAnything (warm-up); cosine replaces StepLR because the run is 10× shorter than upstream |
| Iterations | 10,000 (ViT-B and ViT-L) | ≈ 2.7 epochs of the subset at batch 32 |
| Global batch | 32 (8 per device × 4 GPUs, or gradient accumulation) | upstream `batch_size_forward` = 8 |
| Resolution | upstream area 0.25–1 MP, aspect 0.5–2, tokens 1,200–3,600; no low-resolution phase | upstream |
| Precision | bf16 encoder, fp32 neck/heads (`enable_mixed_precision`) | upstream |
| Gradient clipping | global norm 1.0 | standard; upstream value not read |
| EMA | on (upstream default) | upstream |
| Gradient checkpointing | on | upstream default |
| Losses | upstream A/B/C loss sets unchanged + 0.1 · L_zc (arm E) | weight matched to the upstream metric-scale weight; not tuned |
| Seeds | 0 and 1 for every arm (3 if G1 is borderline) | campaign rules |

## 4. Zoom-consistency hook (implemented, tested on CPU)
`research_reset/models/losses.py`: `sample_zoom`, `make_zoomed`, `zoom_consistency_loss`, `paired_step`. Integration into `train_moge12.py` after the supervised forward pass:
```
d_o, v_o = metric_depth(output)                    # existing forward on the batch (detached solver shift)
k, off = sample_zoom(B, (1.25, 2.0), generator, device)
out_z = model(make_zoomed(images, k, off), num_tokens)
d_z, v_z = metric_depth(out_z)
loss = loss + 0.1 * zoom_consistency_loss(d_o, v_o, d_z, v_z, k, off, mode='asym')['loss']
```
`metric_depth` = exp(log s)·(z + t) with t from `recover_focal_shift` under `torch.no_grad()`. Cost: one extra forward + backward of the zoomed view (≈ +60–90 % step time; hence the equal-compute control B1x).

## 5. Stages
| Stage | What | Gate to continue |
|---|---|---|
| S0 | Reproduce pretrained B0 on dev + benchmarks with the GPU evaluation code; parity vs MacBook E001 on the 191-image cohort (median per-image |ΔAbsRel| < 0.002) | parity |
| S0b | 200-step throughput/memory smoke for B1 and E; measure images/s; re-plan budget | throughput known |
| S1 | ViT-B: B1, B1x, E, E-sym, E-scaleonly × 2 seeds | G1 |
| S2 | ViT-L: B1 vs E × 2 seeds | G2 |
| S3 | FoundationGeo transfer: B1 vs E × 1 seed | consistency with S2 |
| S4 | Cross-domain evaluation on dev families, zoom factors, standard benchmarks; locked/fresh final cohort once | report |
| S5 | Larger-scale fine-tuning on the full mixture (only after G2 and a new approval) | — |

## 6. Engineering
- **Checkpointing:** permanent every 2,000 steps, rolling every 500 (upstream options); each checkpoint stores model, EMA, optimiser, scheduler, RNG states, step, data-sampler state and config hash.
- **Resume:** upstream `--checkpoint latest`; the hook keeps its RNG generator state inside the checkpoint.
- **Validation:** every 2,000 steps on a fixed 512-image dev subset (k = 1 and 1.5), full dev evaluation at the end.
- **Tracking:** upstream TensorBoard/MLflow logging plus JSONL metrics streamed and flushed every 100 steps; exit status recorded; partial results kept.
- **Detached execution (AGENTS.md §9):** one detached launcher per stage that runs data checks → parity → training; a separate read-only monitor shows phase, step, loss, last validation, failures.
- **Device helpers:** no unconditional `torch.cuda` calls on MacBook-shared code paths.

## 7. What is not yet prepared
- The upstream data pipeline for the 24 datasets (download/conversion scripts) — must be prepared on the GPU machine; the inherited `dataloader.py` expects MoGe's converted format (`depth_completed.png` etc.).
- The nuScenes/SUN/TUM development loaders for the research_reset interface.
- Measured GPU throughput (COMPUTE_BUDGET.md gives ranges only).


---
**Session 2 (2026-12-19):** the single-pilot cost plan is superseded by STAGED_PILOT.md (first decision point after ≈ 15–35 GPU-h, Stages 0–3). The arms and gates here still define the zoom-consistency test; the upstream-recipe trainer now exists (`training/trainer.py`, TRAINING_PIPELINE_REPORT.md). E020 results: E020_AUDIT_REPORT.md.
