# DepthModelMax V4: autonomous metric-depth research system (GPSD)

Single RGB image in, dense **metric depth in meters** out. Unknown camera intrinsics by default; known intrinsics optional.
No visual odometry, SLAM, video or multi-frame inference. No ground truth at inference. V2 and V3 are untouched.

**GPSD (Geometry-Preserving Selective Distillation) is a research hypothesis, not a result.** The system is built to
test it honestly: a pretrained MoGe-2 student plus zero-initialised correction heads, distilled from a MoGe-3 teacher
cache, against the unmodified student and against matched controls. A failed hypothesis produces a truthful report and a
valid baseline artifact. Nothing in this directory claims an improvement; only Lambda measurements can.

Read `IMPLEMENTATION_AUDIT.md` for what was found in the existing code and what V4 changed because of it.

## Workflow

```bash
./scripts/train_v4.sh setup            # once: official packages at pinned commits (MoGe, DA3, UniDepth, Metric3D); never touches torch
./scripts/train_v4.sh prepare --models all --dry-run   # what would be downloaded (cap: 150 GB, configurable); drop --dry-run to fetch
./scripts/train_v4.sh audit            # caches, units, calibration, split manifest, leakage proof (nothing starts if leakage is found)
./scripts/train_v4.sh preflight        # ~15-30 min of real GPU checks; no campaign without a passing preflight
./scripts/train_v4.sh run              # detached supervisor; survives SSH loss; a second `run` never starts a second campaign
./scripts/train_v4.sh status | stop | report | export
./scripts/train_v4.sh benchmark        # optional: pretrained baselines only, reproducible (also run by the campaign)
```

Everything lives under `~/vo_max/runs/_v4/`: `report.md` (the one human-readable report), `campaign.json` (machine-readable
state), `events.jsonl`, `configs/` (frozen candidate configs), `jobs/<kind>_<name>/` (logs, `metrics.jsonl`, `result.json`,
checkpoints), `teacher_cache/`, `selection.json`, `exports/`.

## What the campaign does

1. **Pretrained benchmark** (six registry candidates, `registry.py`): exact checkpoint, SHA-256, licence, conventions, one
   forward pass; evaluated on development validation under `common` and `native` protocols and under unknown/known camera.
   A candidate that cannot be loaded is excluded with the reason, never substituted. Canonical-depth models (Depth
   Anything 3 metric, Metric3D v2) are converted to meters with the documented formula, written to every result, and are never
   given a guessed focal length: they are evaluated with known intrinsics only.
2. **Teacher cache**: MoGe-3 ViT-L on the *training* images only (depth, mask, normals, estimated intrinsics, camera policy), once.
   `teacher.assert_training_rows` refuses official caches and dev rows.
3. **Staged elimination** (all decisions on development validation; `plan.py`):
   A1 calibration screening -> A2/A3 distillation -> controlled fine-tuning of the best -> A3c/A4/A5/A6 from the best parent
   (matched steps, data, trainable groups, parent) -> A7 ViT-S compaction. Early rejection needs >= 3 validations after step 0 *and*
   >= 40% of the plan *and* no improving trend; promotion needs a minimum margin over the baseline, no domain regression beyond
   the limit, and a paired scene-level bootstrap for near-ties.
4. **Selection** is frozen to `selection.json` (digest) before the one-shot held-out evaluation (official NYU test, DIODE val
   indoor/outdoor) of the winners, `A0` and the strongest pretrained model. Accuracy and efficiency winners are chosen separately
   (Pareto front over score, latency, VRAM, FLOPs, parameters).
5. **Export** of both winners (weights, config, inference code, camera/unit/preprocessing specs, provenance, metrics) with a
   clean-process (`python -I`) inference check that asserts no teacher code was loaded.
6. **Terminates cleanly** with a valid result even if every learned candidate loses (the best eligible pretrained model, or A0,
   is exported and the hypothesis is reported as unsupported).

## Candidates (immutable configs, `config.py`)

| id | what | trainable |
|---|---|---|
| A0 | original MoGe-2 ViT-B normal | nothing |
| A1 | + zero-init global log-scale correction | calibration head |
| A2 | distillation (teacher + GT), no new modules | neck, heads |
| A3 | A2 + global calibration | neck, heads, calibration |
| A3c | matched control: parent continued, no local branch ("always off") | calibration |
| A4 | + always-on bounded local residual | calibration, local |
| A5 | **full GPSD**: gated residual with correction-risk supervision | calibration, local+gate |
| A6 | A5 without the risk loss | calibration, local+gate |
| A7 | recipe of the best candidate on MoGe-2 ViT-S (derived at run time, then frozen) | as recipe |

`log_depth_final = log_depth_base + delta_global + gate * delta_local`; every correction output layer is zero-initialised so a
fresh model equals the unmodified student exactly. The risk target (training only) is "applying the proposed residual lowers the
window-smoothed log error by more than a margin", weighted by the size of the proposal so the gate cannot collapse to the trivial
all-zero solution at initialisation. Loss terms (all independently switchable, normalised, masked, finite-checked, unit tested):
GT log-depth, teacher consistency, scale-invariant structure, edge-aware gradients, surface normals, metric calibration,
risk calibration, residual regularisation.

## Evaluation protocol (`evaluation.py`)

Ground truth is never resampled. Predictions are resized to the GT grid; pixels a model marks invalid but GT marks valid are
filled with the image's median prediction. Per-image AbsRel/RMSE/delta1, then mean over images per dataset; selection score =
geometric mean of AbsRel over NYU, DIODE indoor, DIODE outdoor (lower is better, missing domain = infinity). Median-aligned
metrics, per-image log-scale bias, edge and normal errors, near/mid/far bands, per-scene results are diagnostics. Latency
(batch 1, synchronised, after warm-up), peak VRAM, parameters and measured FLOPs are reported separately from accuracy.
These are internal reproductions of the standard protocols, not leaderboard numbers.

## Resources and safety

* Exclusive flock per GPU for the life of every worker (`gpu.py`); the scheduler never starts a second job on a GPU, avoids GPUs
  used by V2/V3 runs, kills with SIGTERM then SIGKILL (no orphans), retries OOM with grad checkpointing then a smaller micro-batch.
* Global wall-clock deadline (default 20 h) with a reserved final window; budgets for downloads (150 GB), checkpoints (120 GB) and the
  teacher cache (60 GB); data-integrity failures abort the campaign, everything else is recorded and the campaign continues.
* Atomic JSON/report writes; resumable checkpoints (model, optimizer, step, RNG, sampler position, config digest + parent); a
  checkpoint written by a different config digest is refused.

## Tests

Lightweight (Mac-safe; pure Python, numpy and tiny CPU tensors):

```bash
python -m unittest discover -s depthModelMax/v4/tests -t .
```

Everything that needs CUDA, the official packages or real data (checkpoint loading, one-image inference per model, zero-init
identity against the official `infer`, VRAM/runtime, teacher-cache smoke, SIGTERM + resume, report/GPU-lock checks) is covered by
`cli preflight` on the workstation.
