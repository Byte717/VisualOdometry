# query_teacher: crash fix, 1-GPU option, accuracy plan, evaluation plan

Status of everything below: written and statically checked on a Mac
(`py_compile`, `pyflakes`, imports, the standard-library tests
`test_schedule` and `test_cli`). **Nothing here has run on a GPU yet.** The
workstation commands at the end have not been executed.

## 1. The NCCL timeout at step 27,525

**Probable root cause.** Each rank computed its own schedule from its own
smoke-test step times:

```python
s2 = int(usable * stage2_frac / timings[2]['step_s'])   # timings measured on THIS rank
```

Step times differ by milliseconds between the two GPUs, so `stage2_steps`
differed by a few steps (for example 0.7071 s vs 0.7069 s gives 22,482 vs
22,489 steps; see `test_schedule.test_per_rank_timings_used_to_give_different_schedules`).
The rank with the shorter stage 2 reached `end_of_stage` first. It then
started validation, whose first collective is the scalar stop-flag
all-reduce. The other rank started the next training step and waited in the
DDP gradient all-reduce. This matches the log exactly: rank 1 waited on a
scalar ALLREDUCE, rank 0 on a gradient ALLREDUCE, near the 2 → 3
transition. Neither could proceed, and NCCL's 30-minute watchdog killed the
job.

The same flaw existed for the time budget (`elapsed() > budget_s`) and the
checkpoint interval (`time.time() - last_ckpt`), which also used each rank's
own clock. A resumed run happened to be safe for the schedule (every rank
loaded rank 0's saved schedule), but not for those two clocks.

**What changed (`train.py`, `schedule.py`).** The timeout is unchanged at
30 min, and is now a flag (`--nccl-timeout-min`).

| Decision | Before | Now |
|---|---|---|
| stage lengths, validation interval | per rank, from local timings | `plan_schedule` on rank 0 from the **slowest** rank's times (all-reduce MAX), then `broadcast_object`, then an equality check |
| stop request | all-reduce MAX | the same, folded into the one per-step agreement |
| time budget | each rank's clock | rank 0's clock, shared in the per-step agreement |
| checkpoint due | each rank's clock | rank 0's clock, shared in the per-step agreement |
| validate now / stage ends now | derived from per-rank schedules | derived from the shared schedule and **verified equal** every step |
| "new best" (writes `best_infer.pt` + barrier) | each rank compared its own copy | rank 0 decides, broadcast |
| resume checkpoint file | each rank picked `latest.pt` or `latest.prev.pt` | rank 0 picks, broadcast |
| smoke-test non-finite check | one rank raised, the other hung | agreed (all-reduce MAX) |

After every optimizer step there is exactly **one** all-reduce
(`agree(...)`). It carries:

* the stop flag (true if any rank has it);
* rank 0's budget and checkpoint decisions;
* `(x, -x)` pairs for step, stage, stage length, validate-now and
  stage-ends-now, so a MAX reduction yields both the maximum and the minimum
  of each.

If the ranks ever disagree, every rank raises `RankDesync` with the values
immediately, instead of entering different collectives and waiting 30 minutes.
The same check runs at every stage start. DDP now uses
`broadcast_buffers=False`: the only buffers are constants, so the per-forward
broadcast had nothing to synchronize. Validation calls the bare module under
DDP, so it issues no DDP collectives.

**Diagnostics.** Multi-GPU jobs launched by `scripts/max` set NCCL's flight
recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE=2000`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`).
A future timeout therefore dumps the last collectives of every rank to
`RUN/logs/nccl_trace_rank_*`, and `status` lists those files.

**Tests.**
* `tests/test_distributed.py` is workstation-only, enabled with
  `MAX_RUN_DIST_TESTS=1`, and `./scripts/max validate` sets it. It runs two
  processes with a 60 s gloo timeout:
  * different timings give one schedule;
  * a different stage length raises `RankDesync` on both ranks at step 1 (the
    original bug);
  * clocks that disagree still stop and save at the same step.
* An end-to-end torchrun test on a tiny synthetic NYU cache also runs 2
  processes through the stage 2 → 3 transition, with validation at the stage
  end and a checkpoint every step.

## 2. One GPU instead of two

**Resuming the 2-GPU `latest.pt` (step 25,296) on 1 GPU is supported.** It is
not bit-identical to an uninterrupted 2-GPU run (see below).

* **Model and optimizer.** DDP state is not sharded, so the model, AdamW
  moments and step counts load unchanged. The legacy group layout is rebuilt
  exactly (`legacy_layout`), and a different layout (e.g. `--llrd`) is mapped
  by parameter name.
* **Global batch.** It is kept at 16 images per optimizer step. The per-GPU
  batch stays 4, and `accum` goes from 2 to 4 automatically
  (`resume_batch_plan`). If that is impossible the trainer refuses, unless
  `--allow-batch-change` is given, because the step-indexed LR schedule and
  stage lengths would silently change meaning.
* **LR schedule and progress.** These are functions of `step_in_stage` and
  the saved stage lengths, so they continue exactly. Step, stage, best score
  and history are restored.
* **Data stream.**
  * The saved epoch length is reused; recomputing it for 1 GPU would change
    every draw when it is odd.
  * The per-rank offset is converted to the same global position
    (`offset × 2`).
  * With the global batch kept, each later optimizer step sees **the same set
    of 16 images** it would have seen on 2 GPUs (`test_schedule`,
    `test_v2.ResumeOnFewerGpusTests`); only the grouping into micro-batches
    changes.
  * Not reproducible: the per-GPU colour augmentation, the random query draws,
    and the end-of-epoch `drop_last` remainder.
  * This checkpoint stored only rank 0's RNG; the old code restored it on
    *both* ranks, giving them identical random draws. On resume every rank is
    now re-seeded from (seed, rank, step). New checkpoints store every rank's
    RNG (`rng_ranks`).
* **Time budget.**
  * The saved elapsed time and the saved 40 h budget are kept.
  * On 1 GPU the remaining steps take roughly twice as long, so the run will
    likely hit the budget before the cosine schedule ends. `resume` prints a
    rough estimate, and the trainer warns with the `--hours` value that would
    let the schedule finish.
  * Training then stops with a resumable checkpoint (nothing is lost), and
    `./scripts/max resume --run query_teacher --hours H` continues it with a
    new **total** budget.
  * The schedule is not rescaled silently.
* **Resume points.** Every resume hard-links the checkpoint it starts from
  (plus `best_infer.pt`) into
  `checkpoints/resume_points/step0025296/`. This takes no extra space, because
  checkpoints are only ever replaced by rename.

**Benchmark (on the workstation, GPUs idle, after pushing this code):**

```bash
./scripts/max bench --gpus 1 --gpus 2 --like query_teacher --steps 40
```

This runs the real trainer in `--bench` mode for each GPU count:
* the same model and batch options as query_teacher, at the same global batch
  (16);
* real data loading;
* 40 lr = 0 steps each in stage-2 and stage-3 mode;
* the slowest rank's time;
* no checkpoint written, and query_teacher's directory not touched.

It prints img/s, s/step and peak GiB per stage mode, plus `hours_to_finish`
for query_teacher's remaining steps, and writes
`runs/bench/<time>-summary.json`.

Decision rule:
* Stage 3 is about 88% of the remaining steps, so compare stage-3 img/s.
* Prefer **2 GPUs** if it gives clearly more stage-3 img/s (≥ 1.3× one GPU).
  The fix removes the known desync, and the new tests exercise the transition.
* If the gain is small (data loading, PCIe without NVLink), resume on 1 GPU
  and use the second GPU for an independent experiment:

  ```bash
  CUDA_VISIBLE_DEVICES=1 ./scripts/max train --run NAME --gpus 1 ...
  ```

  That experiment could be the canonical-focal or `--scale-aug` run below.

Do not assume one GPU is faster: on two 3090s, DDP gradient all-reduce of
about 330M parameters (stage 3) over PCIe costs something, and only the
benchmark can say how much.

## 3. Accuracy

Current internal validation (held-out training-side scenes, **not** official
test scores): NYU AbsRel 0.127 / δ1 0.865, DIODE indoor 0.173 / 0.654, DIODE
outdoor 0.489 / 0.517.

### Implemented (no parameter-shape changes; the existing checkpoint stays compatible)

1. **Diagnostics in every validation** (`validate`). These split each error
   into metric-scale and shape components, and fit versus refiner. They are
   logged per split; checkpoint selection still uses refined AbsRel only.

   | Metric | What it shows |
   |---|---|
   | `scale_bias` | exp(mean log(median pred / median GT)) − 1: global over- or under-estimation |
   | `scale_spread` | std of that per-image log ratio |
   | `aligned_abs_rel` | AbsRel after per-image median scaling: a shape-only **diagnostic** |
   | `fit_abs_rel`, `fit_d1`, `fit_scale_bias` | the curve-fit depth before the refiner |
   | `refiner_gain` | fit AbsRel − refined AbsRel |
   | `ratio_mse` | similarity-map error, as before |

2. **Focal-length bookkeeping** (`data/dataset.py: NATIVE_FOCAL`,
   `focal_px`). Every item carries its focal length at the cached scale, and
   training logs it per dataset. Computed from the cache shapes:

   | Dataset | Focal length at the training scale |
   |---|---|
   | NYU | 415 px |
   | DIODE | 443 px |
   | Hypersim | 443 px |
   | vKITTI2 | 738 px |

   The model receives no intrinsics. Two consequences follow:
   * The only two **outdoor** sources disagree by 1.66× in apparent object
     size at equal depth.
   * NYU and the other indoor data disagree by 6.8%. That alone is the size of
     the gap between NYU AbsRel 0.06 and 0.127 if the model learns an average
     camera.

   `scale_bias` per split now tests this directly.

3. **`--canonical-focal F`** (opt-in, **new runs only**, fixed for a run on
   resume). It trains on depth transformed to a canonical camera,
   z_c = z · F / f (Metric3D-style). `predict(..., focal=…)` and evaluation
   convert back with each split's focal length; `predict` refuses to guess
   when it is missing. This needs intrinsics at inference, which a
   visual-odometry camera has.

4. **`--scale-aug A`** (opt-in). A metric-consistent random zoom: the image is
   zoomed by s and depth divided by s. This adds scale diversity to the
   795-image NYU set without breaking metric scale. Zoom-out is limited by the
   384 px caches (s ≥ 0.875).

5. **Stage-3 stability options** (opt-in; defaults reproduce the current run).
   Today, at the 2 → 3 boundary the new layers' LR warm-restarts to the full
   2e-4 peak at the same moment all 24 ViT-L blocks unfreeze.
   * `--stage3-lr-scale` lowers the new-layer peak in stage 3.
   * `--stage3-warmup` lengthens the warmup.
   * `--llrd` adds layer-wise LR decay for the backbone (the optimizer state
     is remapped by name).

   These are sticky: once given, they are kept on later resumes.

6. **Evaluation with published depth caps** (`evaluate.py`). The same
   predictions are reported under:
   * the native ranges;
   * the ZoeDepth / Depth Anything metric zero-shot caps: NYU and DIODE indoor
     1e-3–10 m, DIODE outdoor 1e-3–80 m, NYU Eigen crop.

   Per-split scale bias is reported too.

### Untested hypotheses and the experiments that test them (in priority order)

1. **NYU training data is the main limit for NYU.** Methods at AbsRel
   0.045–0.06 fine-tune on the NYU Eigen *training* split, tens of thousands
   of raw frames. This run has the 795 labelled images, drawn about 25% of the
   time: about 670 views per image over 133k × 16 images, so overfitting is
   likely. Options:
   * preparing the raw/sync NYU training split (data work, not done here; it
     needs a large download);
   * meanwhile lowering the NYU weight or using `--scale-aug 0.15`.

   Check: NYU train loss vs NYU val AbsRel over time in `metrics.jsonl` /
   `validation.jsonl`.
2. **The DIODE outdoor error is mostly metric scale.** If `scale_bias` on
   `diode_outdoor` is large while `aligned_abs_rel` is moderate, the problem
   is scale (the camera conflict with vKITTI2, little real outdoor data), not
   structure. Experiments, each a new run so the result is attributable:
   * `--datasets nyu:1,diode:1.5,hypersim:1` (drop vKITTI2);
   * `--canonical-focal 443`.
3. **The query decoder is not the bottleneck unless the diagnostics say so.**
   * If `fit_abs_rel ≈ abs_rel` and `ratio_mse` is low, the fit is fine and the
     error is upstream (scale or data).
   * If `ratio_mse` is low but `fit_abs_rel` is high, check the query count
     with `./scripts/max eval --run query_teacher -- --query-counts 8,16,32,64`.
   * If `refiner_gain ≤ 0`, the refiner is not helping.
   * Raising `--query-channels` / `--query-blocks` changes shapes, so it would
     be a new run initialized with `--init-from query_teacher`.
4. **Boundaries.** Depth is predicted at the 384 px input scale, and its
   log-depth is upsampled bilinearly to the evaluation resolution.
   `edge_abs_rel` / `edge_f1` at native resolution (already in `evaluate.py`)
   measure the cost. A full-resolution guided upsampler would add parameters:
   a new run behind a flag, not done.
5. **Stage-3 stability.** Optional resume flags (see below). Compare against
   the default by watching `grad_norm` and validation in the first ~5k stage-3
   steps.

Fair ablations are unchanged: `./scripts/max ablate query mixture direct
query_aux ...` runs every head with equal steps, data, crop, batch and
initialization.

## 4. Evaluation plan (official held-out splits, run once, at the end)

* **Splits**:
  * NYU Depth V2 test (654 images, native 480×640, Eigen crop);
  * DIODE val indoor (325 images) and val outdoor (446 images), native
    768×1024.

  All three are marked `official_eval` and refused by the training loader.
  Never used for checkpoint selection, hyperparameters, or early stopping.
* **Model**: `best_infer.pt`, chosen only by internal validation.
* **Predictions**:
  * raw metric depth, no per-image or per-dataset scale or shift alignment
    against test GT;
  * input resized to the 384 px training scale, prediction upsampled to
    native resolution;
  * the aligned AbsRel column is labelled as a diagnostic, not a result.
* **Metrics**:
  * AbsRel, SqRel, RMSE, log RMSE, SILog, δ1–δ3;
  * edge metrics;
  * latency and VRAM;
  * the curve-fit vs refined decode;
  * both depth-cap protocols (native, and the ZoeDepth / Depth Anything
    metric caps);
  * per-split scale bias.
* **Comparability**: published numbers are only compared under the matching
  protocol. Note any remaining differences (resolution, crop, training data:
  795 vs ~24k NYU frames).
* **Baselines on the same splits**:
  * `teacher_v2` (direct head);
  * the query-head ablation runs;
  * optionally Depth Anything V2 metric via `--baseline da2-metric`.

## 5. Two independent experiments, one per GPU

| | Experiment A: original | Experiment B: experimental |
|---|---|---|
| run | `query_teacher` | `query_teacher_v2` |
| physical GPU | 0 | 1 |
| start | resume `latest.pt` (step 25,296): model, AdamW state, step, schedule, best, history | step 0, weights copied from `teacher_v2/checkpoints/best_infer.pt` (new optimizer) |
| settings | the run's own, from its checkpoint and launch record (sticky) | `--preset improved` (below) |
| global batch | 16: batch 4 x accum 4 on 1 GPU (was 4 x 2 x 2 GPUs) | 16: batch 4 x accum 4 |
| time budget | the saved 40 h (elapsed kept); `--hours H` sets a new total | its own 40 h, schedule measured on 1 GPU |

No NCCL between them. Each run has its own supervisor (detached; survives closing SSH), process, run
directory, checkpoints, logs, sampler state, RNG, schedule, and budget; `stop`, a crash, or a resume of
one never touches the other.

**`--preset improved`.** It sets:
* `--scale-aug 0.15 --scale-aug-prob 0.5`: metric-consistent zoom, for NYU's 795 images.
* `--stage3-lr-scale 0.5 --stage3-warmup 2000 --llrd 0.9`: conservative stage-3 fine-tuning.
* `--global-batch 16`: the same number of images per optimizer step as A.

`--canonical-focal` is deliberately not enabled. The focal lengths are a per-dataset table: Hypersim varies
per scene, and the inference camera's focal length is not yet plumbed through the VO pipeline. A canonical
model would then silently produce wrongly scaled depth.

Both runs use seed 17, so their validation sets (scene holdouts) are identical, and the dashboard comparison
is like-for-like in data. The stage and step can still differ, and the dashboard flags it.

**GPU isolation.**
* `--gpu-id N` sets the following variables for that run's processes only (never for the shell or other
  runs):
  * `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA numbers GPUs like nvidia-smi;
  * `CUDA_VISIBLE_DEVICES=N`, so physical GPU N becomes `cuda:0` inside the trainer;
  * `MAX_GPU_IDS=N` and `MAX_GPU_UUIDS=<nvidia-smi UUID>`.
* The identity is verified twice:
  * the preflight probe (run with the same variables) compares the visible device's UUID;
  * the trainer compares it again before any work, and refuses on a mismatch.
* Free VRAM is measured only on the selected GPU, so the other run's memory never counts.
* For a resume, the requirement is the larger of the backbone default and the run's measured stage-3 peak
  plus 1.5 GiB. It is capped just below the card size, so stage 3 fits, not only stage 2.
* Claims and duplicates:
  * GPUs used by any live run (from `run_state.json` pids) are refused.
  * Launches serialize on `$MAX_HOME/.gpu-assign.lock` until the new run's claim is written.
  * Without `--gpu-id`, nothing is guessed while another run is active.
  * The existing per-run lock still prevents a duplicate launch of the same run.
* The assignment is recorded in:
  * `launches/*.json`, `run_state.json`;
  * `status.json` (`gpu`), `config.json`;
  * `logs/resumes.jsonl`, the log ("using physical GPU 1 as cuda:0 ... verified");
  * `latest.json`, `latest.pt`, `best_infer.*`.
* `./scripts/max status` shows it too.

**Concurrency safety.**

| Concern | How it is handled |
|---|---|
| dataset caches | read-only memory maps; `./scripts/max data` refuses to run while any run is live |
| output paths | each run writes only inside its own directory; temporary files are per-directory (and per-PID for checkpoints) |
| sampler / RNG | sampler and RNG state are per process; the checkpoint writes in one run cannot affect the other |
| `teacher_v2` | only read (`--init-from`) |
| CPU | 1-GPU runs on a 2-GPU machine get `--workers max(2, min(6, (cores - 2) // 4))` unless given; OpenCV uses one thread per DataLoader worker; `OMP_NUM_THREADS=4` per run |

Throughput is not guaranteed to add up: the runs share CPU cores, page cache, and PCIe. The dashboard shows
combined img/s next to the run's last 2-GPU DDP img/s (and the last `bench` result), and labels the stage,
because stage 3 is slower than stage 2.

**Dashboard: `./scripts/max watch`.**
* Standard-library curses; refreshes every 2 s (`--interval`).
* Two side-by-side panels, A in blue and B in purple; stacked when the terminal is narrow.
* Status colours: green healthy, yellow warnings, red failures.
* Each panel shows:
  * status, stage, and the physical GPU (and whether it was verified);
  * step / planned steps, a progress bar, and the loss with a sparkline and trend;
  * img/s, the time trained, and the remaining time (labelled as an estimate), plus the budget;
  * the best validation score, and NYU / DIODE indoor / DIODE outdoor AbsRel and δ1 (a dash until validated);
  * the last checkpoint, and recent warnings and errors.
* Below the panels:
  * a comparison that names the better run, with caveats when the stage, step, or validation sets differ;
  * per-GPU utilisation, VRAM, temperature and power, plus CPU, load and RAM.
* Strictly read-only: it reads JSON and log tails, takes no locks, and never loads checkpoints, writes
  files, or signals processes. `q`, Esc, or Ctrl+C only close the view.
* The terminal is restored on exit, errors, SIGTERM and SIGHUP.
* `--ascii` drops box and block characters; `--once` prints one plain frame. Without a usable terminal,
  plain frames are printed instead.

## Workstation commands (not executed)

```bash
git pull                                              # in the repository checkout on the workstation
export MAX_VENV="$HOME/vo_max/venv-cu128"             # the default; shown for clarity
./scripts/max setup --check                           # verify torch 2.9.1+cu128 etc.; installs nothing

# GPU checks while both GPUs are idle (unit, 2-process, GPU-isolation, and query-decoder validation):
./scripts/max validate --gpu-id 0

# A: resume the original on physical GPU 0 (one GPU, global batch 16 via accumulation)
./scripts/max resume --run query_teacher --gpus 1 --gpu-id 0
# B: new experiment on physical GPU 1 from teacher_v2 with the improved settings
./scripts/max train --run query_teacher_v2 --gpus 1 --gpu-id 1 --init-from teacher_v2 --preset improved

./scripts/max watch                                   # live dashboard; q quits, training keeps running
./scripts/max status --run query_teacher
./scripts/max status --run query_teacher_v2
./scripts/max stop --run query_teacher                # stops only A (checkpoints first)
./scripts/max stop --run query_teacher_v2             # stops only B
```

Earlier alternatives, still supported:
* `./scripts/max bench --gpus 1 --gpus 2` (GPUs idle) measures 1- vs 2-GPU throughput.
* `./scripts/max resume --run query_teacher` resumes on both GPUs with DDP.
* `--hours H` on resume sets a new total budget.
