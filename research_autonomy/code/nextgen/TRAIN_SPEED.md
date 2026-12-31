# Trainer speed and the P2(a) fixed point (Y2, X38, 2026-12-28)

All numbers below were measured on the iLab desktop `python` (RTX 4060 8 GB, torch 2.11.0+cu128): 0 users (`who`), GPU idle (15 MiB) before
each run, one job, `nice -n 10`, smoke shard read over /common NFS. Profiling view: 300k px (433 x 693), 2400 tokens (the mean of the
training range), B = 2, `configs/p2a_selfdistill_vitb.json` (stored-label targets unless noted). Tool: `profile_step.py` (CUDA-synchronised
parts; `--trace` for kernels, `--compare N` for loss values). RTX 4500 Ada (ilab3): the options bench and the P2(a) run with the
real LR schedule, job 2134498, are at the end.

## Profile of one micro-step (2 views), baseline code (commit 90b701a0)

| part | s |
|---|---|
| network backward (incl. checkpoint recompute) | 0.656 |
| network forward: encoder 0.060, neck 0.055, points / normal / mask head 0.056 each | 0.285 |
| loss forward | 0.366 |
|   global term (MoGe `align_points_scale_z_shift` 0.173) | 0.175 |
|   patch_4 + patch_16 (`align_points_scale_xyz_shift` 0.105, `compute_anchor_sampling_weight` 0.071) | 0.185 |
|   focal, edge, normal map, mask, metric scale | <= 0.004 each |
| loss backward to the outputs | 0.015 |
| optimizer / EMA / clip | 0.034 / 0.006 / 0.006 |
| data wait / host-to-device | 0.0002 / 0.002 |
| **train_step()** | **1.367 (1.46 views/s), 4.86 GiB** |

Trace per step: 96 cudaStreamSynchronize, 688 aten::item. Top kernels: cuDNN convolution backward / forward (fp32 3x3 convs of the neck and
heads at 8x and 16x the token grid), NCHW-to-NHWC conversions, sort / searchsorted (alignment), replication padding.

## Changes (kept) and their effect

| change | step s | views/s | objective |
|---|---|---|---|
| baseline | 1.367 | 1.46 | - |
| `loss.solver: fast` (fastloss.py) + one host sync for all loss logs | 1.178 | 1.70 (+16%) | real batches (4 x 2 views): total within 5.5e-6, every term within 5.8e-4 (rel.) of MoGe's exact solvers |
| fused AdamW on CUDA (`optim.fused`, default on CUDA) | optimizer 0.017 vs 0.035 s per optimizer step (B = 2, 2026-12-29) | | same update (one kernel); per view negligible at E = 32 (one optimizer step per 8 micro-steps of 4) |

`fastloss.py`: global term: MoGe's exact 1-D solve for 256 evenly spread anchors plus 3 refinement rounds inside MoGe's anchored family (each
round can only lower the truncated-L1 alignment error F); local 24 x 24 patches: 32 anchors plus 3 rounds of the 32 smallest-residual
anchors; 12 x 12 patches keep MoGe's solver (no saving). F matched MoGe's minimum on every test map and patch (480 patches; 32 anchors with
1 round missed by up to 1.4% on 17 of them). Anchor weights: MoGe's estimator from the same random draws, in row blocks (identical values).
The gradient path is MoGe's (scale and shift rebuilt from the chosen points). Test: `test_fast_solvers_match_moge`.

## Bug (fixed 2026-12-29): tied candidates made the P2(a) online arm 11x slower
MoGe's exact 1-D solve (`moge.utils.alignment.align`, inside every alignment of the loss) evaluates the truncated-L1 error F with a full
residual sum at each local minimum among its candidates a_i = y_i / x_i. At the online fixed point the prediction equals the target, so
all candidates are equal and every one is a local minimum: n sums of length n per row, O(n^2), with identical results. Desktop, B = 2,
300k px / 2400 tokens, online teacher: 15.9 s per step (0.126 views/s), of which the loss forward 14.2 s (global term 8.6, patch_4 4.3,
patch_16 1.7); with `loss.solver: exact` (MoGe's own) 82.3 s. This explains the interrupted desktop run's 29-33 s per step (E = 4, 2
micro-steps). Fix (`fastloss.align`, used by the fast solvers and, inside `solvers('fast')`, by MoGe's own solvers): each run of equal
candidates is evaluated once; a and F are MoGe's exactly (with and without ties), the index may name another member of the tie (MoGe's own
choice there is unspecified). Test `test_align_evaluates_tied_candidates_once`. After: online 1.451 s per step (1.38 views/s; teacher
forward + targets 0.287 s, loss forward 0.156 s); stored labels 1.175 s (1.70 views/s), as before. The first options bench (desktop,
05:02-05:48) ran every option with the online teacher in this regime (all ~0.13 views/s) and is void
(`$VO/ng_runs/y2_bench_python_0502_INVALID_tied_align`). `loss.solver: exact` keeps MoGe's code unchanged and is unusable for P2(a).

## Measured and rejected (or left optional)

| option | effect on the 4060 | why not default |
|---|---|---|
| `heads_precision: bf16` (neck + heads in bf16) | 1.102 s/step (+7% over fast) | objective changes: total loss 1.7% median / 4% max, edge term 93% median |
| `grad_checkpointing: false` | network only, B=1: 2.21 -> 2.58 views/s (+17%) | 4.9 vs 1.9 GiB per view; OOM at B=2 on 8 GB. Option for 24 GB, memory to be confirmed on the RTX 4500 Ada |
| `grad_checkpointing: encoder` / `heads` | +9% / +6% (B=1) | OOM at B=2 on 8 GB (encoder) |
| torch.compile of neck and heads (dynamic shapes) | 0.474 vs 0.453 s with checkpointing; recompile limit without | no gain: the time is in cuDNN convolutions |
| channels_last | slower (2.4 vs 2.8 views/s with bf16 heads) | |
| cudnn.benchmark | no change | |

Network ceiling: with a zero-cost loss and no checkpointing the ViT-B forward + backward reaches 2.58 views/s on the 4060 at this view
(fp32 neck and heads, as MoGe-2 trains them). The heads run 3x3 convolutions on 64 channels at 8x and 32 channels at 16x the token grid
(~0.6 Mpx at 2400 tokens) and are memory-bandwidth-bound. The earlier smoke round measured 2.50 views/s on the RTX 4500 Ada against 1.52
on this 4060, a ratio of about 1.6 (different views; not a controlled comparison). **10 views/s per GPU at the default view is therefore
not reachable on an RTX 4500 Ada without changing the objective** (bf16 heads, fewer tokens or smaller views). Projection, not measured:
about 2.7 views/s with the kept changes, about 3.2 without checkpointing.

## P2(a): decomposition of the step-0 gap (`p2a_gap.py`, 40 smoke photos, 960 x 600)

Teacher = MoGe-2 ViT-B. Labels recomputed from the photos with label.py's settings reproduce the stored labels to float16 precision (max
|d| 0.0078; valid masks agree on >= 99.9994% of pixels). Mean |d log depth| on the probe view (300k px, 2500 tokens); in brackets the part
that is a per-image log-scale offset (|median of the difference|):

| step | 40 photos | 8 probe photos |
|---|---|---|
| total: teacher on the view vs its warped stored label | 0.047 (0.037) | 0.044 (0.036) |
| float16 storage | 0.0002 (0.0000) | 0.0002 |
| 512 px label resampling | 0.0013 (0.0000) | 0.0013 |
| input resolution: photo (576k px) vs view (300k px), both 3600 tokens | 0.033 (0.031) | 0.027 (0.026) |
| token count: 3600 vs 2500 on the view | 0.045 (0.037) | 0.049 (0.045) |
| bf16 encoder (the training forward) vs fp32 | 0.004 (0.003) | 0.003 |

The parts overlap and partly cancel (they are not additive). Other views, teacher vs warped stored label: smallest training view (150k
px, 1200 tokens) 0.075; largest (450k px, 3600 tokens) 0.039; centred half-area crop 0.113 (0.105 offset); rotated 'warp' half-area crop
0.139 (0.135 offset). The gap is the teacher's own dependence on tokens, resolution and crop, mostly as a log-scale offset; storage
contributes almost nothing.

## P2(a) choice: online targets (`target.online_teacher`)

A frozen copy of the initial model runs on each training view through the student's own forward (same crop, flip, jitter, tokens,
bf16 encoder); `online_targets` turns its outputs into the targets (its own point map in model units, its metric scale as the scale target,
its mask, normals and focal). At step 0 the student's outputs equal the targets bit for bit, so every alignment returns scale 1 and shift 0
exactly and the objective is at its minimum.
Measured on the real ViT-B on the 4060 (bf16 encoder, checkpointing, 3 steps of 4 views): every loss term 0 (edge at its clamped floor
1.4e-7, normal map 6e-15), grad norm 1e-16 to 9e-16, probe drift 0.0. Stub (`test_online_teacher_is_an_exact_fixed_point`): without
weight decay AdamW does not move at all (drift exactly 0; stored self-labels 2.1e-4 after 20 steps); with weight decay 0.01 the first
decay step moves the weights, and AdamW turns the tiny restoring gradient into steps of about lr per weight, so the weights jitter around
the teacher at the scale of lr (online 2.6e-4 vs stored 2.5e-4 after 20 steps at lr 1e-4). In float32 the decay factor 1 - lr * 0.01
rounds to 1 while lr < ~6e-6, i.e. early in the warm-up.
Evaluating the student at the labelling setting instead would not remove the training signal (targets differ from the student's own view
predictions by 0.04-0.14), so it would not be a fixed point.

### Weight decay toward the initial weights (lead R3 (1); all arms)
`optim.decay_to: init` (default, base.json): before each AdamW update theta <- theta - lr wd (theta - theta0), on the groups AdamW would
decay (matrices; not norms, biases or embeddings), theta0 = the weights the run starts from, kept on the device (fp32, 0.4 GB for the
ViT-B; `optim.init_dtype: bf16` halves it). `decay_to: zero` restores AdamW's decay toward 0. At theta = theta0 the step is exactly 0, so
P2(a) with online targets now has an exact fixed point under the full recipe. Test (`test_p2a_online_fixed_point_holds_with_decay_to_init`,
real MoGe-2 architecture at tiny width, real trainer, loss, optimizer and schedule, online targets, 50 steps, CPU): decay to init: max
relative weight change 1.5e-8 (bf16 noise is 2^-8 = 3.9e-3), gradient norm ~3e-16 throughout; decay to 0: the gradient norm goes
2e-16 -> 4e-4 -> 1.5 within two steps and the median weight moves by 1.05e-2 after 50 steps. The decay reads lr from the optimizer's current groups (Optimizer.load_state_dict replaces the group dicts on resume; a stale lr broke test_resume_continues_exactly).

### P2(a) arms (lead R3 (2))
- P2(a), `configs/p2a_selfdistill_vitb.json`: online frozen teacher on the exact training view. Primary no-harm control, gated (dev size
  error of the EMA within +-2% of the untouched ViT-B).
- P2(a'), `configs/p2a_stored_vitb.json`: the stored-label self-distillation. Secondary control: its drift is reported, not gated (it
  measures the label-pipeline effect every stored-label arm shares).

## Throughput options for P2/P3 (lead R3 (3)): measured on the RTX 4500 Ada (ilab3, job 2134498, 2026-12-29)
Code: repo 7c334d38 plus the tie fix above (fastloss.py `1bedfedf`). `bench_options.sh` with batches "4 2" and
`configs/p2a_stored_vitb.json` (stored labels, as in P2(a') and every P3 arm; option `online` adds P2(a)'s teacher). Per option:
1. Peak memory at the worst view (450k px at the option's top token count, 2 steps), for the largest batch per GPU that fits.
2. Then 24 steps (after 2 warm-up steps) over the config's own view distribution. The view sizes are the same for every option: mean
   254k px; mean tokens 2,269, or 1,790 when capped at 2,500.

views/s = views / summed step time. GPU-h = training steps only, on one GPU, for P2 (2,000 x 32 = 64k views) and P3 (4,000 x 32 = 128k
views). All runs use the bf16 encoder, fp32 neck and heads, fast solvers and fused AdamW. Every run had 0 allocator retries and a data wait
of about 0.01 s per step. Memory = torch peak allocated (the card has 22.5 GiB).

| option | sets | B | views/s | vs base | worst-view GiB | P2 GPU-h | P3 GPU-h | objective / recipe |
|---|---|---|---|---|---|---|---|---|
| base | as configured | 4 | 2.89 | - | 12.3 | 6.1 | 12.3 | MoGe's |
| tok2500 (a) | tokens [1200, 2500] | 4 | 3.56 | +23% | 9.0 | 5.0 | 10.0 | changed: no training view above 2,500 tokens |
| freeze4 (b) | freeze_blocks 4 | 4 | 3.06 | +6% | 11.8 | 5.8 | 11.6 | changed: 74.9 of 104.7 M parameters trained |
| freeze6 (b) | freeze_blocks 6 | 4 | 3.13 | +8% | 11.6 | 5.7 | 11.4 | changed: 60.7 M trained |
| nockpt (c) | grad_checkpointing false | 2 (4: OOM) | 3.28 | +14% | 16.5 | 5.4 | 10.8 | identical (no recompute) |
| ckpt_encoder (c') | checkpoint the encoder only | 2 (4: OOM) | 3.09 | +7% | 14.1 | 5.8 | 11.5 | identical |
| combo4 | (a) + (b) k=4 + (c) | 4 | 4.01 | +39% | 19.3 | 4.4 | 8.9 | changed by (a) and (b) |
| combo6 | (a) + (b) k=6 + (c) | 4 | 4.04 | +40% | 18.6 | 4.4 | 8.8 | changed by (a) and (b) |
| online | target.online_teacher (P2(a)) | 4 | 2.38 | -18% | 12.7 | 7.5 | - | P2(a) only |

The "4: OOM" batches failed at the worst view, so (c) and (c') are compared at B = 2 against base at B = 4 (base at B = 2 not measured).
Not measured: (a) + (c) without (b); online with (c); batches above 4 with checkpointing;
two-GPU DDP speed (DDP adds one gradient-bucket copy, ~0.4 GB). A real run is slower than these training-step projections: the P2(a) run
below gave 2.22 views/s against 2.38 here (-7%: probe every 10 steps, logging, epoch boundaries).

**Recommendation.** Use (c) for P2 and P3: `grad_checkpointing: false` with `batch_per_gpu: 2` (E stays 32). It gives +14%, leaves the
objective unchanged and peaks at 16.5 GiB. Per arm that is 5.4 GPU-h for P2 and 10.8 for P3, against 6.1 and 12.3 for base; P2(a) costs
about 7.5 GPU-h at base, and its cost with (c) is not measured.
- Not (a). It is the largest single gain (+23%), but it removes 2,500-3,600 tokens from training. evaluate.py's top level runs MoGe-2 at
  its maximum, 3,600 tokens, and the teacher's scale moves ~0.045 ln over that range (note below). Use (a) only if the evaluation is
  also capped at 2,500.
- Not (b). It gains 6-8% but changes the trained parameter set, and LLRD already damps those blocks.
- If the budget forces more, combo6 gives +40% (P3 8.8 GPU-h per arm), but it carries the token mismatch of (a).

**Adopted** (lead, 2026-12-29): `configs/base.json` now has `grad_checkpointing: false` and `batch_per_gpu: 2`; tokens stay at 1,200-3,600; no frozen blocks.

`optim.freeze_blocks` (test `test_freeze_bottom_blocks_has_no_backward`): the patch embedding, cls / register / mask tokens, position
embedding and blocks 0..k-1 are frozen and out of the optimizer; autograd records nothing before block k (their outputs do not require
grad); their outputs still feed the neck as intermediate layers (ViT-B uses blocks 5 and 11, so k = 6 freezes the first feature level's
encoder path). LLRD already gives block i lr_encoder x 0.85^(11-i) (block 0: 0.17, block 5: 0.38 x lr_encoder).

## Research note (lead R3 (4)): MoGe-2 ViT-B's metric scale depends on the token count
On the 40 smoke photos (960 x 600, view 300k px, fp32), the same view at 3600 vs 2500 tokens changes MoGe-2 ViT-B's metric log depth by
mean |d| 0.045, of which 0.037 is a per-image log-scale offset (8 probe photos: 0.049 / 0.045); input resolution at fixed tokens (photo
576k px vs view 300k px) adds 0.033 (0.031 offset); half-area crops 0.11-0.14 (mostly offset). This is a test-time sensitivity of the
teacher: the predicted scale of the same scene moves ~0.045 in ln (about 4.5%) with the token count alone. A student could be trained to
remove it (consistency of the metric scale across tokens, resolution and crops; relates to IDEAS_R1 #2). Not yet measured against truth:
which setting is right needs truth-bearing photos (planned; not part of this round).

## P2(a) on the RTX 4500 Ada with the real LR schedule (job 2134498, 2026-12-29)
Setup: `configs/p2a_selfdistill_vitb.json` (online teacher, decay toward init, fast solvers), B = 4, E = 32, warm-up 200 of 2,000 steps,
40 smoke photos, probe on 16 photos every 10 steps (2,500 tokens). The time budget stopped it after 165 steps (5,280 views). At the stop
the lr was at 82.5% of its peak (head 4.1e-5, top encoder block 8.3e-6).

Results:
- Every loss term was 0 except the edge term at its floor (max 1.8e-7).
- Gradient norm <= 3.1e-16.
- 0 stored-target substitutions and 0 skipped steps.
- Probe drift: log-depth RMS and fov drift of the model and of the EMA were exactly 0.0 at all 17 probes.
- Peak memory 13.1 GB. Median 14.3 s per 32-view step (2.22 views/s, including the teacher and the probe).

Not covered: the rest of the 2,000 steps (including the peak-LR plateau) and the dev gate itself.

## Pending
- Lead decision on the P2/P3 option (recommendation above). Before P3, if (a) is wanted: measure the token-count sensitivity on
  truth-bearing photos.
- The interrupted desktop run of 2026-12-29 left no process or file (checked 05:00). Its 29-33 s per step was the tied-candidate bug.
- Scratch cleaned: `/common/users/$USER/tmp_y2` and `/freespace/local/$USER/y2_*` on the desktop and on ilab3. The raw profile
  outputs of 2026-12-28 are kept in `$VO/ng_runs/y2_prof_python_20261228`. Run outputs: `$VO/ng_runs/y2_ilab3_2134498` (bench/, drift
  metrics).
