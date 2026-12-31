# X38 student trainer: first CUDA smoke (Y2, 2026-12-28)

This is not a training result. It checks the CUDA path of `train_student.py` on the 40-photo smoke shard (labels from 7 teachers), using the P2(a) recipe: MoGe-2 ViT-B trained on its own U labels.

- **Hardware:** every memory and speed number below belongs to one GPU type. Do not compare them across GPU types. The RTX 4060, the RTX 4500 Ada and the iLab RTX A4500 are all different cards, and none of these numbers were measured on an A4500.
- **Raw logs and `summary.json`:**
  - `$VO/ng_runs/y2_smoke_ilab3_2133870/`
  - `$VO/ng_runs/y2_smoke_python_local/` (desktop run 3)
  - `…_python_run1_oom/` and `…_python_run2_quota/` (the two failed desktop runs)
- **Driver:** `train_smoke.sh` (new). Each phase goes through `train.sbatch` and torchrun, the same way a campaign does.

## Setup

**Code**
- Deployed to `$VO/code/ra_y2`: a copy of `$VO/code/ra` plus my nextgen files. Base: commit 154a16d7. On top: this round's uncommitted changes (listed at the end).
- sha256 prefixes:

  | File | sha256 |
  |---|---|
  | `train_student.py` | `3ed9cd0b` (final) |
  | `augment.py` | `01e55681` |
  | `targets.py` | `96c48e49` |
  | `configs/base.json` | `b7bd53fd` |
  | `configs/p2a_selfdistill_vitb.json` | `6e665a7f` |
  | `moge.model.v2` | `d70c1be8` |
  | `moge.train.losses` | `2867fa9b` |

- `run_info.json` records the digest of each run. Earlier code versions:
  - ilab3 DDP run: `7cb73232`. It differs from the final version only in the save de-duplication. That run stopped at step 81, which is not a checkpoint step, so the change did not apply.
  - Desktop runs 1 and 2: `72c7014d` and `7cb73232`.

**Environment**
- `$VO/env`: Python 3.12.3, torch 2.11.0+cu128.
- `HF_HOME=$VO/weights/hf`, `HF_HUB_OFFLINE=1`.

**Initial weights**
- moge-2-vitb-normal snapshot `a32d7d4f…/model.pt`. Its sha256 `16b8110e…` matches `init_sha256`.
- Loads strictly: 104,743,592 parameters, with points, normal, mask and scale heads.

**Data**
- Pool: 40 photos, none dropped.
- ilab3: read in place from `/freespace/local/$USER/ng_smoke`.
- Desktop: read over NFS from a copy in `/common/users/$USER/tmp_y2`. That copy is now deleted.

**Exclusions: test mode**
- The real dev manifest was used: `$VO/ng_dev/manifest.json` (sha256 `0c64d07b…`, 18 family names, 305 sites).
- The smoke photos have no family or scene fields, so the manifest excludes nothing here.
- The smoke shard has no `excluded_after_shard.txt`, so I set `exclude_keys: []` explicitly.
- So the campaign's exclusion lists were loaded but not actually exercised.

**Settings that differ from `p2a_selfdistill_vitb.json`**

| Setting | Smoke | p2a config |
|---|---|---|
| Steps | 200 (ilab3) / 120 (desktop) | 2000 |
| Warm-up steps | 20 | 200 |
| Effective batch | 8 | 32 |
| Probe | 8 photos every 50 steps | as configured |
| Checkpoint | every 50 steps | as configured |

**CPU pre-checks**
- `test_train.py` on the cluster CPU (py3.12, torch 2.11): 26 passed, 1 skipped. The skipped test is the loss-parity test, which needs `research_reset`; that is not deployed on the cluster.
- A tiny-model run on the real smoke shard (CPU) exited 0.

## 1. ilab3, Slurm job 2133870: 2 × NVIDIA RTX 4500 Ada Generation (23,034 MiB each), bf16

The job ran 20:45–21:04 (18 min 44 s) and completed with exit 0. It started much earlier than Slurm's estimate of 2026-12-29 11:07.

### DDP: 2 GPUs × batch 4 × 1 micro-step = 8 views per step, 200 steps

**Replicas agree**
- `ddp_check` compares each rank's float64 sum and sum of squares over all weights.
- The ranks were bit-identical at steps 50, 81 (the stop), 100, 150 and 200.

**Resume**
- At step 80, TERM went to the shell running `train.sbatch` (this is what Slurm's `--signal=B:TERM` does). The shell wrote STOP.
- The trainer recorded `stopped` at step 81 and saved. torchrun reported exit 1 for the trainer's 3; `train.sbatch` documents this, and the `stopped` event marks it as a planned stop.
- The same command resumed at step 81 (`world_was` 2) and ran to 200. It exported the EMA and exited 0.

**Same views as 1 GPU × 2 micro-steps**
- Compared with the uninterrupted 1-GPU run below at the same batch and effective batch, over all 200 steps:
  - tokens, views, fallbacks and sample counts were equal at every step;
  - the label-stretch mean differed by at most 2e-16 (relative).
- At step 1, the loss differed by 1.6e-5 (relative) and the gradient norm was 7.3854 (1 GPU) vs 7.3812 (DDP).
- Later, bf16/CUDA nondeterminism grows: the median loss difference was 1.0% over steps 1–20 and 4.0% over steps 181–200.

**Speed, memory and data loading**
- Throughput: median 1.67 s per step, which is 4.79 views/s (2.39 per GPU). That is 1.92× the 1-GPU run.
- Views varied from 152k to 449k pixels and 1,203 to 3,588 tokens.
- Peak memory: 12.23 GiB per GPU.
- Data-loader waits: 0.03% of step time, longest 22 ms. Each rank had 6 workers. Slurm does not pin cores here (`ConstrainCores=no`).

**Loss: mean of the first 20 steps → mean of the last 20**

| Term | First 20 | Last 20 |
|---|---|---|
| Total | 0.0375 | 0.0162 |
| focal | 0.068 | 0.014 |
| metric_scale | 0.0069 | 0.0009 |
| global | 0.0166 | 0.0063 |
| normal_map | 0.111 | 0.070 |
| mask | 0.0037 | 0.0008 |

No step was skipped and no value was non-finite.

### 1 GPU × batch 4 × 2 micro-steps = 8 views per step, 200 steps, uninterrupted
- This ran beside the batch-size test on the other GPU, so the two shared CPU and PCIe.
- Median 3.20 s per step = 2.50 views/s.
- Peak memory 12.24 GiB.
- Data waits 0.03% of step time, longest 16 ms.
- Total loss 0.0376 → 0.0161.

### Largest batch per GPU, worst-case view (449,232 px, 3,600 tokens, 3 steps each)

| Batch per GPU | Peak allocated (GiB) | Seconds per step | Views/s |
|---|---|---|---|
| 2 | 6.48 | 1.10 | 1.82 |
| 4 | 11.85 | 2.25 | 1.78 |
| 6 | 16.97 | 3.36 | 1.79 |
| 8 | 21.31 | 4.44 | 1.80 |
| 10 | out of memory | | |

- **Largest that fits on the RTX 4500 Ada:** 8. At that size only about 1 GiB of the card is left.
- **Speed does not depend on batch size** (1.78–1.82 views/s), so the GPU is already compute-bound at batch 2. The default batch of 4 costs no speed; a larger batch only reduces the number of micro-steps.
- **RTX A4500 (20 GB): not measured.** If the same allocations hold, batch 6 (17.0 GiB) should fit and batch 8 should not.

## 2. Desktop `python`: NVIDIA GeForce RTX 4060 (8 GB, 7.6 GiB usable), bf16, 1 GPU

Each run started only when `who` showed 0 users and the GPU used 15 MiB. Runs went under `nice 10`; host `python`, 20:32–21:03.

**Speed and memory here are not representative of the cluster cards.**

| Run | Result |
|---|---|
| 1 (code `72c7014d`) | Batch probe at the worst-case view: batch 1 = 4.79 GiB, 0.97 s/step; batch 2 = 6.48 GiB, 1.92 s/step; batch 3 out of memory. **The largest batch on 8 GB is 2.** Training at batch 2 × 4 micro-steps then ran out of memory at step 14 (bug 1 below). A second attempt from scratch drew identical views (pixels, tokens, label stretch) at all 13 steps; losses differed by up to 2.6% from bf16 nondeterminism. |
| 2 (code `7cb73232`, bug 1 fixed) | Ran to the TERM at step 50, then failed while saving (bug 2 below). |
| 3 (code `3ed9cd0b`) | **Clean:** batch 2 × 4 micro-steps, 120 steps (24 passes over the 40 photos). |

Details of run 3:
- **Resume:** TERM at step 50 → `stopped` at 50, with exactly one checkpoint (`00000050.pt`) → the same command resumed at 50 and ran to 120 → EMA exported, exit 0.
- **Loss, per 20-step block:** 0.0380, 0.0334, 0.0280, 0.0242, 0.0217, 0.0196.
  - focal 0.071 → 0.022
  - metric_scale 0.0076 → 0.0012
  - mask 0.0040 → 0.0007
- **Speed:** median 5.26 s per step = 1.52 views/s.
- **Memory:** peak 6.61 GiB.
- **Data waits:** 0.01% of step time, longest 1.3 ms. Data was read over NFS on a 24-core machine.

## 3. P2(a) observations from the probe

The probe uses 8 in-pool photos at 300k px and 2,500 tokens. Same pattern on both machines.

**Mask band share** (pixels with mask |logit| < 3) for the real ViT-B at step 0, which is the teacher:
- 0.40%, against 19% for the test stub.
- It rises to about 1.6% by step 200.
- This is only a preliminary answer to the lead's "TO MEASURE" item: 8 smoke photos at probe settings. The P2(a) run will log the real figure.

**Drift from the initial model** (RMS change of log depth):

| Step | ilab3 DDP, model | ilab3 DDP, EMA | Desktop, model |
|---|---|---|---|
| 50 | 0.062 | 0.055 | 0.075 |
| 100 | 0.092 | 0.077 | 0.060 |
| 150 | 0.076 | 0.073 | — |
| 200 / 120 (desktop) | 0.067 | 0.066 | 0.068 |

**Error against its own labels** (mean |Δ log depth|):
- Step 0: 0.044. This is the teacher against its own 512-px labels.
- Step 200: 0.042 for the model, 0.041 for the EMA.

**FOV drift:** 2–3% (absolute log) at step 200.

**What this means:** the model moved away from itself by about 6–9% in log depth while coming only slightly closer to its labels. These conditions are much harsher than the real recipe: peak learning rate after 20 steps, and 40 passes over just 40 photos. So this is not a P2(a) verdict. It does say the ±2% gate needs watching, using `probe/*/drift_rms_log`.

## 4. Defects found and fixed (each has a test)

1. **CUDA allocator fragmentation caused an out-of-memory error.**
   - The desktop ran out of memory at step 14 at batch 2: 5.76 GiB allocated plus 1.57 GiB reserved but unused. Batch 2 does fit the largest view (6.48 GiB).
   - Cause: view sizes change every step, and the default allocator fragments.
   - Fix: `main()` and `train.sbatch` turn on expandable segments unless `PYTORCH_CUDA_ALLOC_CONF` is already set. On torch 2.11 I checked that setting it after `import torch` still takes effect. The probe now hands its cached memory back with `empty_cache`.
   - The setting is recorded in `run_info.cuda_alloc_conf`, and the DDP test asserts the default.
2. **A stop right after a checkpoint saved the same step a second time.**
   - That briefly held two 1.7 GB copies. On the desktop this went over the 2 GB per-user quota on `/tmp`; `torch.save` failed with an iostream error, so there was no planned stop.
   - Fix: `save()` skips a step that is already saved and deletes a partial `.tmp` file on failure.
   - Test: `test_resume_continues_exactly` now stops through STOP at a checkpoint step. It checks exit 3, exactly one checkpoint, and that the resumed run equals the uninterrupted one.
3. **Added: DDP replica check.** The `ddp_check` event fires at every checkpoint and at the end. The gloo DDP test asserts it.

**Environment notes (not trainer bugs)**
- On desktops, `/tmp` has a 2 GB per-user quota, which is smaller than one ViT-B checkpoint (model + EMA + AdamW ≈ 1.7 GB).
- `python` has a local `/freespace/local` with 277 GB free, and the smoke used that.

## 5. GPU use and a cap breach

**Total ≈ 1.07 GPU-h, within the 1.5 GPU-h cap:**
- desktop `python`: 4.1 + 10.3 + 11.9 min ≈ 0.44 GPU-h;
- ilab3: 2 × 18.7 min ≈ 0.62 GPU-h.

**Breach of the 2-GPU limit:** Slurm estimated the ilab3 job would start the next morning, but it started at 20:45. Desktop runs 2 and 3 were already going, so about 16 minutes ran on 3 GPUs at once, over the cap of 2. I did not re-check the queue before starting desktop run 3. That was my error.

**Cleanup**
- Deleted the `/common` staging copy, the desktop scratch, the ilab3 workspace and 8 torchelastic temporary directories.
- Kept: the small logs under `$VO/ng_runs/y2_smoke_*` (737 KB) and the code copy `$VO/code/ra_y2`.

## Changes this round (uncommitted)

**`train_student.py`**
- `_replicas_agree` / the `ddp_check` event.
- Expandable-segments default in `main()`.
- `cuda_alloc_conf` recorded in `run_info`.
- `empty_cache` after the probe.
- `save()` skips a step that is already saved and cleans up the `.tmp` file.

**`train.sbatch`**
- New overrides: `CODE`, `OUT`, `NG_TMP`.
- `PYTORCH_CUDA_ALLOC_CONF` default.

**`train_smoke.sh`:** new.

**`test_train.py`**
- The DDP test asserts the replica check and the allocator default.
- The resume test stops through STOP at a checkpoint step.
- 27 passed on the Mac (torch 2.13). On the cluster CPU: 26 passed, 1 skipped.
