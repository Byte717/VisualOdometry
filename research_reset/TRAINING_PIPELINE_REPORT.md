# Training pipeline implementation report (session 2)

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
