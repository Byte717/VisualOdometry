# DepthModelMax V4: autonomous metric-depth research system (GPSD)

Single RGB image in, dense **metric depth in meters** out. Unknown camera intrinsics by default; known intrinsics optional.
No visual odometry, SLAM, video or multi-frame inference. No ground truth at inference. V2 and V3 are untouched.

**GPSD (Geometry-Preserving Selective Distillation) is a research hypothesis, not a result.** The system is built to
test it honestly: a pretrained MoGe-2 student plus zero-initialised correction heads, distilled from a MoGe-3 teacher
cache, against the unmodified student and against matched controls. A failed hypothesis produces a truthful report and a
valid baseline artifact. Nothing in this directory claims an improvement; only Lambda measurements can.

**Repair status: campaign launch is blocked until scoped Lambda preflight passes.** The initial scope enables MoGe-3 ViT-L
and MoGe-2 ViT-B only. DA3, Metric3D, UniDepthV2 and MoGe-2 ViT-S are EXCLUDED, including the A0S/A7 candidates.
Preflight checks enabled model source and checkpoint identity before acquiring a GPU, then requires official-inference parity
and all global checks. The checks have not been validated on Lambda. Do not use `--skip-preflight`; it is rejected. Old teacher shards and old resume checkpoints
are not compatible with the new identity/checksum requirements; they are preserved and must not be silently reused.

Read `IMPLEMENTATION_AUDIT.md` for what was found in the existing code and what V4 changed because of it.

## Workflow

```bash
./scripts/train_v4.sh                 # detached startup; runs preflight if needed, then starts on success
./scripts/monitor_v4.sh               # live dashboard; q / Esc / Ctrl-C only close the monitor
./scripts/train_v4.sh setup            # verify the existing environment and pinned MoGe source; installs nothing
./scripts/train_v4.sh prepare --datasets '' --models all --dry-run   # plan only the two enabled checkpoints
./scripts/train_v4.sh prepare --datasets '' --models all   # fetch only missing enabled checkpoints, never datasets
./scripts/train_v4.sh preflight --gpu 1  # full scoped preflight; requires both GPUs free for the ownership check
./scripts/train_v4.sh run              # separate detached campaign; permitted only after the matching preflight passes
./scripts/train_v4.sh status | stop | report | export
./scripts/train_v4.sh benchmark        # optional: pretrained baselines only, reproducible (also run by the campaign)
```

Setup does not install or download anything. A missing dependency or nonmatching MoGe source must be resolved in the
existing environment before preflight; an existing checkpoint with a wrong size or SHA-256 is preserved and reported,
not automatically replaced. The preflight includes bounded forward/backward and checkpoint-resume smoke steps; it never
starts the autonomous campaign. Do not run the two-GPU check while another user's GPU workload is active.

The default training command detaches before preflight, so startup and training continue after SSH logout. It reuses
verified checkpoints and downloads only missing required MoGe checkpoints within the download budget. Startup and direct
preflight also prepare missing NYU, DIODE, Hypersim and Virtual KITTI 2 dataset caches, preserving incomplete existing
caches for inspection. Dataset downloads can be large and require network access and free storage. It also installs
missing pinned MoGe, utils3d-moge and FlexGEMM source packages with `--no-deps` into the existing environment; existing
packages and PyTorch are not replaced. Missing runtime dependencies are installed with existing versions constrained;
startup probes the MoGe imports and retries preflight when it discovers a supported missing dependency. Existing MoGe
source must pass the pinned provenance check. Repeating it
does not start a second startup or supervisor. The monitor displays startup errors and recent output; use
`./scripts/monitor_v4.sh --once` for one snapshot, or `--ascii` for ASCII-only output.

Everything lives under `~/vo_max/runs/_v4/`: `report.md` (the one human-readable report), `campaign.json` (machine-readable
state), `events.jsonl`, `configs/` (frozen candidate configs), `jobs/<kind>_<name>/` (logs, `metrics.jsonl`, `result.json`,
checkpoints), `teacher_cache/`, `selection.json`, `exports/`.

## What the campaign does

1. **Pretrained benchmark** (the two enabled MoGe models, `registry.py`): exact checkpoint, SHA-256, licence, conventions, one
   forward pass; evaluated on development validation under `common` and `native` protocols and under unknown/known camera.
   A candidate that cannot be loaded is excluded with the reason, never substituted. Optional comparison models are EXCLUDED.
2. **Teacher cache**: MoGe-3 ViT-L on the *training* images only (depth, mask, normals, estimated intrinsics, camera policy), once.
   `teacher.assert_training_rows` refuses official caches and dev rows.
3. **Staged elimination** (all decisions on development validation; `plan.py`):
   A1 calibration screening -> A2/A3 distillation -> controlled fine-tuning of the best -> A3c/A4/A5/A6 from the best parent
   (matched steps, data and parent; the control has no local trainable group). A7 ViT-S compaction is EXCLUDED in this scope. Early rejection needs >= 3 validations after step 0 *and*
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
window-smoothed log error by more than a margin", weighted by the size of the proposal. Gate collapse remains possible and must
be measured. Loss terms (independently switchable, masked and finite-checked):
GT log-depth, teacher consistency, scale-invariant structure, edge-aware gradients, surface normals, metric calibration,
risk calibration, residual regularisation.

## Evaluation protocol (`evaluation.py`)

Ground truth is never resampled. Evaluable images are fixed from ground truth before inference. Every scored pixel requires a
finite positive unmasked prediction; any incomplete image disqualifies the candidate. The original model mask is reported separately,
including where it marks a scored pixel invalid. Per-image AbsRel/RMSE/delta1, then mean over images per dataset; selection score =
geometric mean of AbsRel over NYU, DIODE indoor, DIODE outdoor (lower is better, missing domain = infinity). Median-aligned
metrics, per-image log-scale bias, edge and normal errors, near/mid/far bands, per-scene results are diagnostics. Latency
(batch 1, synchronised, after warm-up), peak VRAM, parameters and measured FLOPs are reported separately from accuracy.
These are internal reproductions of the standard protocols, not leaderboard numbers.

## Resources and safety

* GPU flocks, persisted launch intents and Linux process receipts are designed to avoid duplicate workers. Process-group recovery
  and simultaneous GPU ownership still require real Linux/GPU validation.
* Global wall-clock deadline (default 20 h) with a reserved final window; budgets for downloads (150 GB), checkpoints (120 GB) and the
  teacher cache (60 GB); data-integrity failures abort the campaign, everything else is recorded and the campaign continues.
* Atomic JSON/report writes; resumable checkpoints (model, optimizer, step, RNG, sampler position, config digest + parent); a
  checkpoint written by a different config digest is refused.

## Tests

Mac-safe during this repair (standard library only, after activating the required environment):

```bash
python -B -m unittest depthModelMax.v4.tests.test_integrity_stdlib
```

Tensor tests and all CUDA, official-package, dataset, process-group and clean-export checks remain to be executed on Lambda.
The preflight checks numerical parity for enabled MoGe models, but those checks have not yet executed on Lambda and cannot
certify a campaign until they pass there.

## A1 image inference and frontier evaluation

See [FRONTIER.md](FRONTIER.md) for the A1 single-image command, depth encoding, benchmark protocol, baseline adapter status, and pending target-host verification. These tools do not launch training or downloads.
