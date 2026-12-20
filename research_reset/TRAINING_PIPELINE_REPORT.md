# Training pipeline report (session 4 addendum first, session-3 report below)

**Session 4 changes to the trainer (all CPU-tested, bit-parity with upstream re-verified afterwards: `experiments/S4_parity/`):** (1) the process flags `train_moge12.py` sets at import (cuDNN fused attention off - an upstream workaround for NaN gradients on H100 -, `cudnn.benchmark=False`, dynamo off) are now applied (`cuda_setup`); the port had missed them. (2) Construction order now follows upstream (model -> EMA copy -> gradient checkpointing -> bf16 autocast). (3) The upstream *threaded* loader is the default on CUDA (the synchronous driver managed 3.7 samples/s). (4) New arm option `second_view` = equal-compute control B1x (a second supervised, independently augmented view of the SAME instances; both loaders' states are checkpointed so the views stay aligned after resume). (5) Experiment runner, startup check, gate analysis, resource monitor, dev evaluation (see GPU_READINESS.md). Not changed: the loss, optimiser, scheduler, EMA, accumulation and clipping code paths.

---
# Training pipeline report (updated session 3, 2026-12-19)

**Question 1: does the actual training pipeline work?** On the MacBook (CPU, MPS), with real converted Hypersim and TartanAir files: **yes, and it is step-for-step identical to the unmodified upstream `train_moge12.py`** in the configuration tested. What is *not* established: anything that needs CUDA (bf16 mixed precision, multi-GPU/DDP, GPU throughput and memory), the four gated datasets, and MoGe-2's refined real-data labels. No GPU was available (no GPU host is configured on this machine; no remote connection was attempted).

## S3.1 Environment (isolated; shared environment untouched)
| Item | Result |
|---|---|
| Virtual environment | `DepthModelMax_Research/.scratch/research_reset_s3_20261219/venv` (Python 3.9.6) with a `.pth` that reads the shared environment's torch 2.8.0 / numpy 2.0.2 / pyarrow 21.0.0 **read-only**; nothing was installed into or changed in the shared environment (verified at closeout: no file under the shared environment was modified on 2026-12-19, and accelerate / h5py / OpenEXR / pipeline are absent from it). |
| accelerate | 1.10.1, `--no-deps` wheel (374,909 B) - **works**: the unmodified `train_moge12.py` ran on CPU through `Accelerator` |
| MoGe `pipeline` package | EasternJournalist/pipeline @ 1c51139 (MIT), installed from source - **works** on Python 3.9; the real threaded loader produced the same batches as the synchronous port (identical per-batch image checksums) and ran at 15.4 samples/s on 8 workers |
| h5py 3.14.0 | **works** (Hypersim HDF5 read) |
| OpenEXR 3.5.2 | imports; **no EXR file was read** (IRS is blocked) - functional validation still open |
| pyarrow 21.0.0 | imports (from the shared env); no Argoverse 2 feather file was read (blocked) |
| Python 3.9 compat | unchanged shims; `compat.install()` now uses the genuine `pipeline` package when importable and falls back to the stub otherwise (`compat.REAL_PIPELINE`) |

## S3.2 Validation results
All numbers: `experiments/S3_parity/parity_results.json`, `experiments/S3_engineering/{cpu,mps}_results.json`, `experiments/S3_real_data/results.json`, logs in `logs/`. Device column: C = CPU single thread fp32, M = MPS fp32. **CUDA: none of these ran on CUDA.**

| Check | Device | Result | Criterion |
|---|---|---|---|
| Original-checkpoint inference parity (trainer-built model, strict load, 12 images of the 191-image cohort, 1800 tokens, U, raw AbsRel vs recorded E001) | C | median \|dAbsRel\| 8.4e-7, max 3.0e-6 | < 0.002 (pre-set) |
| same | M | **0.0 exactly** (same device as E001) | |
| **Upstream script vs port, real data** (2 optimiser steps, batch 2 x accumulation 2, gradient checkpointing on, ViT-B, published loss/optimiser; two scheduler settings) | C | data-batch checksums equal (4/4 micro-batches); micro-batch losses **bit-identical**; all 160 (published schedule) / 334 (unit-lr) updated tensors, EMA, AdamW first/second moments (668 tensors) and scheduler step **max abs diff 0.0** | exact |
| Real-data loading (12 batches x 4, published area range 250k-1M px) | C | 0 incomplete batches, 0 non-finite tensors, 12 distinct batch shapes; single thread 3.7 samples/s; upstream threaded loader 15.4 samples/s (8 workers, M5) | |
| Forward/backward finite; selective freezing | C, M | frozen backbone: 0/174 backbone tensors changed, 160 others changed; train-all: 334 changed | exact |
| Gradient accumulation = larger batch (fixed batch of 4 vs 2+2, deterministic loss subset) | C | relative gradient difference **5.6e-7**, loss equal | < 1e-4 |
| Optimiser update, EMA (first update copies, then 0.999 recursion) | C, M | EMA formula error 0.0; first-step EMA = model | exact |
| Checkpoint save/restore, **resume equivalence** (4 steps straight vs 2 + save + new Trainer + resume + 2; config-mismatch refusal) | C | parameters and EMA **bitwise identical**; checkpoint 938 MB (model + AdamW + EMA); different config refused | bitwise |
| same | M | resume-vs-straight 8.7e-5; straight-vs-straight (same device, run twice) 4.6e-4 -> resume is within the device's own non-determinism | <= 2x floor |
| Mixed precision | C (patched wrapper) | upstream `enable_mixed_precision` logic with `device_type` patched to CPU bf16: loss differs 0.11 % from fp32, finite grads | finite, < 5 % |
| same | CUDA | **NOT RUN** (upstream hard-codes `device_type='cuda'`) | open |
| Zoom-consistency hook on real batches | C | finite, gradients reach the model; step cost 1.075x (loss-dominated on CPU; see COMPUTE_BUDGET.md) | |
| Short sanity training, real-data pipeline, ViT-B head + last-4 blocks, published losses, fine-tuning lrs, 40 steps, batch 2 | M | all losses finite; mean training loss 0.0937 (first 10 steps) -> 0.0641 (last 10); fixed-batch loss 0.0552 -> 0.0481 | engineering only |
| Fixed-batch note | | in-sample on 12 real frames from 5 scenes; **no generalisation or accuracy claim** | |

Test suite: `python -B -m pytest -p no:cacheprovider research_reset/tests`: **62 passed, 1 skipped** in the shared environment; **63 passed** in the session-3 venv (includes the MPS regression test and the real-sample tests).

## S3.3 Defects found by this session's validation (all fixed, each with a regression test)
1. **RNG stream mismatch with upstream (first-step loss differed by 0.25 %).** The upstream losses draw random local patches from the torch and Python global generators, and upstream calls `set_seed(seed + initial_step)` after model construction. The port seeded before construction. Fixed with `Trainer.reseed()`; after the fix, losses are bit-identical. (`test_rng_is_realigned_with_upstream_after_construction`)
2. **Resume crashed on any non-CPU device** (`TypeError: RNG state must be a torch.ByteTensor`): `torch.load(map_location=<device>)` moved the saved RNG state to the device. Would have broken the first GPU resume. Fixed (load on CPU; tensors move through `load_state_dict`). (`test_resume_works_on_a_non_cpu_device`, runs on MPS)
3. **MPS segfault in the upstream local loss** (`torch.multinomial`, `moge/train/losses.py:209`) on torch 2.8.0 / macOS: reproducible `SIGSEGV` in MPSGraph (crash report `Python-2026-12-19-181803.ips`). Upstream code left unchanged; the port runs the loss on the CPU when the model is on MPS (`research.loss_device`, default `cpu` for MPS). Not a CUDA issue as far as known.
(Not a pipeline defect: a mistaken test threshold - an absolute 1e-4 parameter bound on MPS, where Adam amplifies kernel non-determinism - was replaced by a measured determinism-floor criterion.)

## S3.4 Is the implementation faithful to the published methodology?
**Identical to upstream (verified bitwise on real data, CPU):** batch construction (sampling with published weights, aspect/area sampling, perspective warp, depth/normal/mask handling), per-instance loss dispatch and weights, loss/accum scaling, gradient clipping, optimiser groups and schedule, AdamW state, EMA, scheduler stepping, gradient checkpointing, accumulation. **Differences, stated:**
| Difference | Effect |
|---|---|
| single process; no DDP; port checkpoint format differs from upstream's shard files | multi-GPU untested; weights are plain `state_dict`s |
| bf16 mixed precision / CUDA | untested on CUDA |
| MoGe-2's refined real-data labels (`depth_completed.png`) | availability unverified; B/C label types would use raw sensor/scan depth (documented deviation) |
| Hypersim: preview JPEG RGB instead of tone-mapped HDR; tilt-shift cameras handled exactly | upstream treatment unknown |
| TartanAir sky -> +inf at >= 10,000 m | assumption (published preprocessing undocumented) |
| fine-tuning learning rates, 1k warm-up, `low_resolution_training_steps = 0` in `configs/pilot_P1.json` | follow MetricAnything's MoGe-2 fine-tuning recipe, not the from-scratch MoGe-2 recipe |
| tested for 2 optimiser steps (parity) and 40 steps (sanity) only | long-run drift unobserved |

**Not claimed:** reproduction of MoGe-2's training; any accuracy result.

## S3.5 Measured performance and cost
See COMPUTE_BUDGET.md (MPS numbers, loss share, loader throughput, scenario brackets). Headline: on the MacBook, with the loss on the CPU, one ViT-B step at batch 2 takes 7.9-9.8 s of which **60-72 % is the upstream loss**; the model forward+backward alone takes 1.1-2.8 s. GPU step times are **unmeasured**.

---

# Session 2 report (history; statements about "not tested" are superseded by S3.2 where marked there)


Reference implementation: **MoGe-2**, pinned source `DepthModelMax_Research/campaigns/v5_macos_20261216/third_party/moge_pinned` (identified in V5 records as microsoft/MoGe @ 74fbce05; the pinned copy contains maintenance edits such as `_SourceBatchGroup` and reject-and-resample warps whose upstream status was **not verified** this session) and the published training config `configs/upstream_moge2_train_v2.json` (sha256 e913609f…).

## 1. Principle
Upstream code is **imported and executed unmodified** wherever possible. Only orchestration (threading, Accelerate, logging) is re-implemented, because `accelerate` and MoGe's `pipeline` package are not installed and the shared environment is not modified.

## 2. Components
| Component | Implementation | Upstream code executed? | Validation |
|---|---|---|---|
| Python 3.9 compatibility | `training/compat.py`: import hook compiling pinned `moge`/`utils3d_moge` with PEP 563 annotations; `typing.ParamSpec/Concatenate/Unpack`, `types.EllipsisType/NoneType` shims; stub `pipeline` module | — (no third-party file edited) | all upstream training modules import |
| Data format writer | `training/moge_format.py` (image.jpg, log-encoded 16-bit `depth.png` via upstream `write_depth`, `meta.json` with normalised intrinsics and provenance) | `moge.utils.io.write_depth/write_image` | fixture round trip through the upstream loader |
| Dataset sampling with published weights | upstream `TrainDataLoaderPipeline._sample_batch` (dataset ~ weights, frame uniform, per-batch aspect/area) | **yes** | `test_training_data.py` |
| Camera-aware transforms | upstream `_process_instance`: perspective warp = virtual rotation + FoV change + crop, depth interpolated in disparity space and re-projected to the new camera's planar z, normals rotated, horizontal flip, colour augmentation | **yes** | plane fixture: camera-to-plane distance preserved within 3 %, planarity within 1 %, GT normals agree with geometry (|cos| > 0.99), for planar **and** range-converted inputs |
| Valid / sky masks, metric vs relative | upstream (`depth_mask_fin`, `depth_mask_inf`, `is_metric` from `depth_unit`) | **yes** | fixture test (sky rows → inf mask; metric and relative datasets both seen) |
| Scene-aware splits and evaluation isolation | `moge_format.write_split_indices`: hashed scene buckets → `.index.{train,dev,held}.txt`, explicit exclusion list (V6-locked ARKit visits / AV2 logs); selected through the upstream per-dataset `index` key | upstream reads the index | test: no scene in two splits, excluded scenes in none |
| Raw dataset conversion | `training/adapters.py`: PNG16 units/invalid codes, disparity→depth, LiDAR→planar z-buffer projection, range→planar; `SPECS` for all 24 datasets | — | `test_adapters.py`; spec table equals the published weights, label types and metric flags exactly |
| Losses | upstream `affine_invariant_global_loss`, `affine_invariant_local_loss`, `normal_loss`, `edge_loss`, `normal_map_loss`, `mask_bce_loss`, `metric_scale_loss` with the config's per-label-type sets and weights | **yes** | finite losses on fixtures with real ViT-B weights |
| Loss dispatch, metric-scale target, token schedule | `training/trainer.py::compute_loss`, `Trainer.train_step`: line-by-line port of `train_moge12.py` (global loss → detached `gt_metric_scale`; metric loss only if `is_metric`; `num_tokens` schedule incl. low-resolution phase) | port | identity checks below |
| Optimiser / LR schedule | upstream `build_optimizer`, `build_lr_scheduler` (param groups by glob; SequentialLR) | **yes** | new modules land in the head group (test) |
| Clipping, non-finite skip, EMA | clip 1.0; skip step if grad norm non-finite; `AveragedModel` decay 0.999 | port | tests |
| Mixed precision | upstream `enable_mixed_precision` (bf16 encoder, fp32 neck/heads) on CUDA; fp32 on CPU/MPS | **yes** (CUDA only) | **not tested** (no CUDA locally) |
| Gradient accumulation | loss / N per micro-batch (Accelerate semantics) | port | test |
| Selective freezing | glob patterns on parameter names | — | test: frozen backbone unchanged, neck updated |
| Gradient checkpointing | upstream `enable_gradient_checkpointing` | **yes** | not exercised locally |
| Checkpoint / resume | atomic save of model, optimiser, scheduler, EMA, data RNG, Python/NumPy/Torch RNG, config hash; resume refuses a different config | — | **bitwise-identical** parameters and EMA after 2+save+resume+2 vs 4 straight steps (single-threaded CPU) |
| Baseline vs modified | `research.variant`: `baseline` (MoGeModel) or any `ModifiedMoGe` variant with the same output contract | — | modified-variant loss equals baseline loss at initialisation (|Δ| < 1e-6) |
| Research hooks | zoom-consistency loss (`models/losses.py`), off by default | — | test |

Tests: `test_training_data.py` (4), `test_trainer.py` (4), `test_adapters.py` (5) — all pass. Bitwise resume requires deterministic kernels: with default multithreading, CPU backward produced gradient norms differing in the 7th digit (identical loss); the test therefore runs single-threaded.

## 3. Reproduced exactly vs not
| Exact (same code, same random streams) | Approximate or untested |
|---|---|
| Per-sample data processing, augmentation, masks, normals, metric flags | Data **throughput** and prefetch (no worker threads) |
| Dataset/frame sampling order for a seed (upstream FIFO pipeline preserves order) | DDP / multi-GPU sharding (`seed + process_index`), Accelerate |
| Losses, weights, optimiser groups, LR schedule | bf16 numerics (CUDA only) |
| Token-count schedule | Visualisation, MLflow/TensorBoard, `DebugDumper` |
| Clip, EMA, non-finite skip | Upstream checkpoint file format (ours differs; weights are compatible `state_dict`s) |

**Not reproduced and not claimable:** MoGe-2's training itself. No real dataset is available locally; the 24-dataset conversion is specified and its primitives tested, but every dataset still needs a real-sample check (DATASET_READINESS.md). MoGe-2's real-data refinement produces the `depth_completed.png` labels the published config reads; whether these labels or the refinement tool are released was **not verified** this session. Without them, real-data labels differ from the published training labels.

## 4. FoundationGeo training code
The FoundationGeo repository (cloned this session, MIT) contains `foundationgeo/train/{dataloader,losses,utils}.py` and `configs/train/{BaseModel,FoundationGeo}.json`, contrary to V6's "not verified". It follows the MoGe structure (two-stage relative → metric). It was not integrated; the trainer above is MoGe-2-specific but the same port pattern applies.

## 5. Remaining work before a GPU job (Stage 0 of STAGED_PILOT.md)
1. Run `train_moge12.py` itself (with Accelerate) and this port on the same fixture batch on the GPU machine; confirm identical losses for one step.
2. Convert real samples of each pilot dataset; visually and numerically verify depth/intrinsics (plane / known-object checks).
3. bf16 + gradient checkpointing memory/throughput measurement.
