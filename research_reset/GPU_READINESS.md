# GPU readiness (session 4, 2026-12-20)

**Verdict: NOT fully ready to rent a GPU for research training; ready for the next step, which is data staging on CPU.** The training pipeline, deployment package and startup check are built and integration-tested on CPU (and MPS in session 3), but (i) nothing has run on CUDA, (ii) IRS is unvalidated, (iii) the pilot corpus has not been downloaded (only planned, ~47 GB), and (iv) the Dockerfile is unbuilt. Items (iii) and (iv) can be done *before* any GPU is paid for; (i) is what the 10-20 minute startup check settles. Nothing in this document claims CUDA compatibility has been verified.

## 1. What is verified, where, and how
| Component | Verified on | Evidence | Not verified |
|---|---|---|---|
| Training loop = upstream `train_moge12.py` | CPU, real prepared data (Hypersim + TartanAir from the new tool) | `experiments/S4_parity/`: losses, parameters, EMA, AdamW state, scheduler bit-identical (accum 2, grad checkpointing); re-run after the session-4 trainer changes | CUDA numerics; DDP |
| Upstream construction order (model -> EMA -> checkpointing -> autocast), CUDA process flags (`cudnn.benchmark=False`, cuDNN SDP off, dynamo off) | CPU unit tests | `tests/test_trainer.py` | effect of the flags on GPU |
| Threaded upstream loader as the default on CUDA; B1x second view; resume of both loaders | CPU | batches identical to the synchronous driver; B1x views are the same instances with different augmentation, also after resume | loader throughput on the GPU host's CPUs (measured by the startup check) |
| Experiment runner: plan, spending cap (cumulative), SIGTERM checkpoint, resume, futility/divergence stops, B0 eval, gate analysis | CPU smoke runs (`configs/experiment_cpu_smoke.json`, tiny steps) | graceful stop mid-arm -> resumed at step 2; budget stop; rerun refuses at the cap; futility abort exercised; gate analysis unit-tested on synthetic rows | any scientific result (the smoke produces none) |
| Startup check (`training/preflight.py`) | CPU quick mode on the sample corpus, 5 min | all checks pass; reports complete-step time per arm | every CUDA branch (bf16, OOM probing, VRAM, driver) |
| Dependency set | Linux x86_64 / CPython 3.10 **resolution only** (pip dry-run with `--platform`, binary wheels only) | `deploy/requirements-lock.txt`; torch/torchvision 2.8.0/0.23.0 wheels for cu126 and cu128 exist (HTTP HEAD) | installation and import on Linux; nvidia-* runtime pins (come with the torch wheel) |
| `pipeline`, `moge`, `utils3d_moge` sources | macOS arm64 / Python 3.9 | vendored trees are byte-identical to microsoft/MoGe @ 74fbce05 and utils3d-moge @ 62f09d58 (checked against fresh fetches, `third_party/THIRD_PARTY.json`); `pipeline` @ 1c511390 is the commit MoGe pins | Python 3.10 import of the vendored `moge` (should be simpler than 3.9: the PEP 563 shim is not needed) |
| Weights | local files | ViT-B / ViT-L sha256 equal the Hugging Face LFS oids of `microsoft/moge-2-vitb/vitl-normal` (`deploy/checksums.txt`); weights licence is **CC BY-NC-SA 4.0 (non-commercial)** | |
| Shell scripts | bash syntax (`bash -n`) on macOS | | execution on Linux (no Linux host or container runtime was available) |

## 2. CUDA-specific failure points investigated (read from upstream source; each has a handling and a runtime check)
| Failure point | Upstream behaviour | Our handling | Runtime check on the GPU host |
|---|---|---|---|
| bf16 mixed precision | `MoGeModel.enable_mixed_precision` hard-codes `device_type='cuda'` (v2.py:155) and wraps encoder / neck / heads with forward hooks holding a shared context stack; neck and heads stay fp32 | `Trainer` refuses `mixed_bf16` off CUDA; the wrapper is applied AFTER the EMA deep copy (upstream order), so the EMA copy carries no hooks; the wrapper logic was exercised on CPU with `device_type` patched | bf16 vs fp32 loss on the same batch must agree within 5 %, finite grads |
| Gradient checkpointing | class swap to a non-reentrant `torch.utils.checkpoint` wrapper | bitwise parity with upstream on CPU with checkpointing on; interaction with autocast relies on torch restoring the autocast state on recompute (documented torch behaviour, untested here) | the startup check probes (batch, checkpointing) combinations and measures the chosen one end to end |
| cuDNN fused attention NaN on H100 (sm90) | `torch.backends.cuda.enable_cudnn_sdp(False)` at import of `train_moge12.py` | the port did not import that module and therefore missed it: now `cuda_setup()` (also `cudnn.benchmark=False`, dynamo disabled) | non-finite gradients are counted; 10 consecutive abort the arm |
| Optimizer / scheduler / EMA / RNG restore | upstream restores via shards; EMA from loaded weights when absent | own checkpoint: model, AdamW state, scheduler, EMA, RNG, data state, config hash; refuses a different config; loaded on CPU (**a defect found in session 3**: device-mapped load broke the RNG state) | resume equivalence on the GPU (tolerance: device non-determinism) |
| Device placement | batch tensors moved with `.to(device)`; per-sample `bool(is_metric[i])` forces a host sync | unchanged (faithful); EMA lives on the GPU (+0.42 GB for ViT-B) | peak memory measured per arm |
| Upstream loss | `torch.multinomial` / `randint` / Python `random` for local patches (segfaults in MPSGraph, not known to fail on CUDA); RNG streams differ between CPU and CUDA, so loss values are not bit-comparable across devices | loss on the compute device on CUDA; `loss_device=cpu` only for MPS | parity vs CPU references uses inference outputs (fixtures), not training losses |
| Data loader vs GPU | upstream threaded pipeline (4 load + 8 process threads, `MOGE_NUM_*`) | default `data_mode=threaded` on CUDA (the synchronous loader delivered 3.7 samples/s on this laptop and would starve any GPU) | complete-step time includes real loading; `resources.jsonl` records GPU utilisation: low utilisation with high step time = loader-bound (raise `MOGE_NUM_PROCESS_WORKERS`) |
| Memory | upstream default batch 8 per GPU with checkpointing on | batch/checkpointing chosen by OOM probing; configurations above 92 % of VRAM are rejected | |
| Driver / wheel mismatch | | `CUDA_TAG=cu126` default (minor-version compatibility, driver >= 525); `cu128` selectable; `torch.cuda.is_available()` is the first CUDA check | |
| TF32 | PyTorch default: matmul TF32 off, cuDNN conv TF32 on | unchanged (not forced) | |
| Evaluation precision | `infer(use_fp16=True)` autocasts fp16 | dev evaluation runs with the training precision path (bf16 encoder hooks) and `use_fp16=False`; B0 is evaluated through the same path (fixed in this session: it was fp32, a B0-vs-arm confound) | |

## 3. Readiness criteria (task section 7)
| Criterion | Status |
|---|---|
| All selected dataset adapters validated on real samples | **No: 5 of 6** (IRS pending the owner's manual archive; excluded from the default mixture until then) |
| Dataset acquisition automated | Yes (`prep/cli.py`, `deploy/prepare_data.sh`); sample mode run end to end; pilot mode planned, not executed (47 GB) |
| Training corpus manifest ready | Format and generator ready (`corpus_manifest.json`, `data_config.json` with provenance and hashes); the pilot manifest does not exist until the pilot acquisition is run |
| Linux environment reproducible | Pins and scripts exist; **not installed on Linux, Dockerfile unbuilt** |
| CPU-compatible integration tests pass | Yes (see CURRENT_STATE.md for counts) |
| All required weights identified and available | Yes: ViT-B (419 MB) checksum-verified, downloadable from the official repo by `setup_environment.sh`; ViT-L not needed for E1 |
| Training configuration finalised | Yes: `configs/experiment_E1.json` (learning rates 2.5e-5 head / 2.5e-6 backbone from the session-2 P1 draft; warm-up min(200, 10 % of steps) then cosine; global batch 16; tier-dependent steps) |
| Experiment has appropriate controls | Yes: B0, B1, B1x, E (two weights), 2 seeds, identical data/eval/seeds; futility and divergence stops |
| GPU startup check automated | Yes (CPU-tested only) |
| Training can begin right after the check and owner approval | Yes by construction: `train.sh start --max-usd N --usd-per-hour R` refuses without a passed, non-quick preflight and an explicit cap |
| Preregistered unseen-family dev sets staged | **No** (SUN RGB-D non-NYU, TUM, nuScenes): E1 uses scene-held-out dev frames of the training families, a screening gate only |

## 4. Failure policy on the GPU host
The startup check stops at its first blocking failure, writes `preflight_report.json` with the blocker, keeps `preflight.log`, and `preflight.sh` tells the operator to stop the instance. The runner never retries blindly: a fatal exception writes `FATAL.txt`, leaves the checkpoints, and ends. Checkpoints and results live on the persistent volume (`RR_HOME`); `export_results.sh` packages logs, evaluations and (optionally) weights.
