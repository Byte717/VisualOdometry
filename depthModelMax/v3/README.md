# DepthModelMax V3: Scale-Geometry Token Transformer (SGTT)

```bash
./scripts/train_v3.sh      # on the Lambda workstation: checks, tests, benchmark, plan, start; then it exits
./scripts/monitor_v3.sh    # live read-only dashboard (q quits; training keeps running; you can log out)
```

Scope: DepthModelMax is a **single-image metric monocular depth** research project. Nothing in V3 is built for visual
odometry, SLAM, tracking, optical flow, pose or temporal consistency.

Status: the three experiments have been run on the Lambda workstation. The single source of truth for what happened is
**`$MAX_HOME/runs/_v3/report.md`** (section 6); the size / speed numbers in sections 12 and 15 below are the original
pre-run estimates and are superseded by that report. The MacBook only edits code and runs static checks and pure-Python
tests; `train_v3.sh` runs the heavy tests, the full-size GPU checks and the benchmark on Lambda before anything trains.
Section 17 documents two optional, default-OFF experiments added afterwards (DirectDepth refiner edge gate, normal-
consistency loss); the three baseline experiments are unchanged.

V2 (`depthModelMax/v2/`), the original `depthModelMax/` and `depthModel/`, `scripts/max`, and every V2 checkpoint and
result are unchanged. V3 reads V2's dataset caches and pinhole helpers but never writes into V2 run directories.
No third-party depth network is used. The visual foundation is the cached DINOv2-L (`timm`, offline).

---

## 1. Why V3

V2 predicted learned distance-response maps S(q, x) and recovered depth with a differentiable ratio-curve fit. The three
2026-11 variants (RayQuery, SpatialQuery, GeoSpatialQuery) gave modest gains. Ray conditioning did not fix metric scale,
focal sensitivity stayed low, DIODE outdoor stayed near AbsRel 0.5, and fine-tuning sometimes hurt validation.

V3 drops the ratio representation. It predicts metric log-depth directly and gives scale and geometry their own
constrained branches.

### What the audit of V2 / the caches found (and what V3 does about it)

| Finding | Consequence | V3 |
|---|---|---|
| The focal length at the training scale is 415 px (NYU), 443 px (DIODE, Hypersim) and 738 px (vKITTI2): one value per dataset. V2 used no zoom augmentation. | Focal length is confounded with dataset and domain. A camera-aware model cannot learn the f-dependence from 4 values, which explains the low focal sensitivity. | Zoom augmentation s in [0.875, 1.35] with p = 0.5 gives continuous focal diversity. It is a physical camera zoom for **all three** models: K scales, ground-truth Z-depth is unchanged. DirectDepth gets the same augmented RGB and the same depth labels, only without the intrinsics. A canonical relabel (depth / s, focal kept) exists only as the explicit ablation `canonical_zoom_relabel` (`train.py --zoom-mode canonical`). |
| The NYU cache has the 795 labelled frames only. They are 25% of draws, so about 100 repeats each in 20 h. | Overfitting / data-diversity risk. This is a plausible cause of the stage-3 validation degradation. | Zoom + colour + flip augmentation, EMA weights for selection, gradual unfreezing, and a **training-probe** subset evaluated at every validation (train/val gap). More NYU data (raw frames) needs a download, which is **not** done without permission. |
| NYU has no scene names. V2 holds out 25-frame recording blocks, so frames next to a held-out block (same room) stay in training. | Mild leakage into NYU internal validation (V2 numbers may be slightly optimistic). | The **same validation images** are kept for comparability. NYU training frames within 5 recording indices of a held-out frame are dropped (guard band; the count is in `config.json` and the audit). |
| Official splits (NYU test, DIODE val, Hypersim test) are marked `official_eval`. | Correct in V2. | Re-checked in `data.build` (refuses them). They are used only by `evaluate.py` after training. |
| Hypersim depth is converted with a nominal camera (tilt-shift scenes approximate). | Small intrinsics error for camera-aware models. | Kept, and flagged `nominal` in the audit. |
| Depth units: NYU mm→m, DIODE m, vKITTI2 cm→m (sky masked), Hypersim ray distance → planar Z. | No unit bug found in V2. | The audit samples every cache and flags implausible magnitudes. Depth is always optical-axis Z (`geometry.py`). |

---

## 2. Architecture

```
RGB (B,3,H,W) ──> DINOv2-L (24 blocks; taps 5, 12, 18, 24 + class token)
   ──> reassemble at strides 3.5 / 7 / 14 / 28 ──> top-down fusion 28→14
   ──> context transformer (2 self-attention layers over the stride-14 level, sin-cos positions; camera-free)
   ──> fusion 14→7→3.5 ──> stride-2 features f2 (+ stride-2 RGB skip)                      [shared by A, B, C]

A  relative / direct decoder:  u(x) = 2 conv layers on f2 (stride 2)
B  ScaleTransformer:           g (global log-scale), s(x) (local log-scale), f_hat (image-only focal)
C  SurfaceTransformer:         M = 24 plane tokens -> plane depth hypotheses, assignment pi_k(x), gate w(x)
D  Refiner:                    convex x2 upsampling + bounded edge-aware residual at full resolution
E  UncertaintyHead (optional): Laplace scale b(x)

DirectDepth     log z = R( log 4 + u(x) )
ScaleDepth      log z = R( r(x) + g + s(x) ),               r = u - mean_x u
GeometryFormer  log z = R( (1-w) [r + g + s] + w log z_S )
```

The scalar depth / scale / gate outputs use float32 layers even under bf16 autocast (`layers.F32Linear/F32Conv2d`).
bf16 keeps about 3 significant digits, which would quantise log-depth by up to about 0.8%.

### A. Relative-depth decoder

The decoder is DPT-style multiscale fusion of four DINOv2 depths, plus a global self-attention stage over the fused
stride-14 level. DINOv2's last layer already reasons globally over its own tokens. The added layers reason over the
fused multi-depth features before the top-down path refines them, at negligible cost (768 tokens x 256 channels).
For the factorised models the head output is centred, r(x) = u(x) − mean_x u(x). The mean is taken over the
unpadded image area: an image-only statistic, never a GT mask.

### B. Camera-aware metric-scale transformer

`log z(x) = r(x) + g + s(x)`

* **Scale tokens.** 8 learned queries cross-attend to the stride-14 tokens, whose keys carry per-pixel **camera-ray
  features**: the slopes ((u−cx)/fx, (v−cy)/fy) as Fourier features, plus the unit ray. The queries then self-attend
  with a **camera token** and the DINOv2 class token (3 layers, width 256). The camera token embeds log f, the
  principal-point offset and the field of view.
* **Global scale g.** g = g_bias + MLP(tokens) + β·log(f / 500 px), with β learned (init 1). Every monocular depth
  cue is angular, and angle = pixels / f. At fixed pixels, depth therefore scales with f (Metric3D's canonical-camera
  argument). β = 1 is that prior, and the data may correct it.
* **Local correction s(x).** Stride-14 positions (their own features and ray embedding, with a residual connection)
  cross-attend to the scale tokens, followed by a tanh-bounded output
  (|s| ≤ 0.5 before centring, ≤ 1 after), centred over the image, then bilinearly upsampled. s is low-frequency by
  construction (no detail below 14 px), so it cannot become a second dense-depth head.
* **Identifiability.** r and s are both zero-mean over the unpadded image (the mask comes from the padding that
  `predict` adds, never from ground truth), so **mean_x log z = g exactly** at stride 2. The refinement residual is
  centred too, so the full-resolution mean differs from g only by the convex-upsampling interpolation error. The branches cannot trade a global offset. Supervision (§4): g regresses the robust (median) GT offset
  of the current shape through a detached target, so r and s cannot absorb that term (its gradient flows only
  through g's own computation). r alone must explain the
  shape (SILog on r). s is L2-regularised.
* **Unknown intrinsics.** The model has a learned UNKNOWN-camera token plus an image-only focal estimate f̂ (class
  token + pooled features; supervised when K is known). Without K, f̂ (detached) gives the rays and the focal prior,
  and the camera token is replaced by the unknown token. Training drops the camera for 10% of samples, so this path
  is trained. `predict(rgb)` without K reports `camera_known = False`. No calibration is invented, and none is fitted
  to labels.
* **Intrinsics stay exact.** Resize, crop, flip and zoom update K exactly (pixel-centre convention, V2 `camera.py`,
  tested by projection). Resizing never changes depth.

### C. Learned 3D surface tokens (GeometryFormer)

24 surface queries cross-attend to the stride-14 and stride-7 tokens (ray features in the keys) and self-attend
together with the scale tokens. Each token k predicts:

* a unit normal n_k,
* an offset o_k **relative to g** (plane {X : n_k·X = exp(g + o_k)}),
* an existence logit c_k,
* an assignment embedding e_k.

At every stride-2 pixel with ray r(x) (Z component 1, so X = Z·r):

```
log z_k(x) = g + o_k − log(n_k · r(x))       valid iff n_k·r(x) > 0.02 (not grazing / behind) and 0.05 m ≤ z ≤ 300 m
pi_k(x)    = softmax over VALID k of <phi(x), e_k>/sqrt(d) + log sigmoid(c_k)       (exactly 0 on invalid planes)
log z_S(x) = sum_k pi_k(x) log z_k(x)        (only where some plane is valid; log z_k clamped before mixing)
w(x)       = sigmoid(gate(f2, max pi, entropy, |log z_S − log z_direct|)) · [some plane valid]
log z_F(x) = (1 − w) log z_direct + w log z_S
```

Pixels are never forced onto planes. w → 0 handles curved objects, vegetation, people, occlusion borders and pixels no
plane fits. With M planes × 6 numbers per image, the structured hypothesis is piecewise planar by construction, so it
cannot learn a dense shortcut. Geometry runs in float32 without autocast. Invalid intersections can never produce
negative, infinite or NaN depth (tested).

**Collapse safeguards:**

* *Every pixel picks one meaningless surface:* the truncated expected plane-fit loss (§4) plus Switch-style
  load balancing.
* *Identical tokens:* distinct random queries (std 0.5), normals initialised near the optical axis with
  token-specific deviations, and a weak parameter repulsion.
* *Gate always ignores geometry:* the gate starts at w ≈ 0.27, and it is supervised toward whichever hypothesis is
  better per pixel.
* *Unrestricted shortcut:* the plane parameterisation itself.

Diagnostics: token utilisation (usage entropy, active tokens), gate mean / fraction, valid-intersection fraction,
normal diversity, flip-stability of the assigned normals, and structured vs freeform error (overall and on gated
pixels).

### D. High-resolution refinement

Stride-2 log-depth goes through a x2 **convex upsampling** (RAFT: each fine pixel is a convex combination of its 3x3
coarse neighbourhood, chosen from f2). It picks one side of an edge and cannot overshoot. Then a **bounded residual**
(|ρ| ≤ 0.3, zero-initialised) from RGB, full-resolution RGB features and upsampled decoder features, with dilated
convolutions. It is centred for the factorised models.

Texture copy is discouraged twice:

1. Structurally: the residual is bounded and sees the coarse depth.
2. By the loss: multi-scale gradient matching penalises depth gradients where the GT has none.

No image-gradient smoothness prior is used, because that prior *creates* depth edges at texture edges.

### E. Uncertainty (optional, off in the three experiments)

`--uncertainty` adds a per-pixel Laplace scale b(x). It is trained with |d|/b + log b on the **detached** residual d,
so it cannot down-weight hard pixels in the depth losses. Validation reports 50% / 90% interval coverage and a
sparsification gain (1 = oracle, 0 = random).

---

## 3. The three controlled experiments

| Run id | Architecture | Branches | Question |
|---|---|---|---|
| `v3_direct_depth` | DirectDepth | pyramid + direct log-depth + refinement | Is direct prediction better than V2's ratio-response approach? (strong control) |
| `v3_scale_depth` | ScaleDepth | + relative r, camera-aware global g, constrained local s | Does separating shape and physical scale improve cross-dataset metric depth? |
| `v3_geometry_former` | GeometryFormer | + 24 surface tokens, assignment, plane hypotheses, gated fusion | Does coherent surface geometry improve dense depth and 3-D structure? |

Only `scale_branch` / `surface_branch` differ (`tests/test_config.py`). The augmentation and the metric-depth
targets are identical for all three, including the camera zoom (K changes, Z unchanged). DirectDepth simply never
receives K.

Everything else is identical:

* DINOv2-L initialisation;
* data, sampling weights (nyu 1, diode 1.5, hypersim 1, vkitti2 0.5, domain-balanced), seed 17, crop 336x448 and the
  same validation images as V2;
* global batch 16, optimizer, LR schedule and step plan;
* loss framework (terms that do not exist for an architecture are skipped);
* selection metric.

All branch options (local scale, focal prior, token count, ...) are `ModelConfig` fields and can be set from
`train.py --model '{...}'` for later ablations.

---

## 4. Losses (`losses.py`, weights in `config.LossConfig`)

All depth terms are mean log-depth errors (dimensionless, similar magnitude). The model is **always** optimised toward
raw metric depth.

| Term | Weight | Applies to | Why |
|---|---|---|---|
| metric \|log z − log z*\| | 1.0 | all | raw metric depth |
| SILog (λ 0.85) | 0.5 | all | shape, scale-invariant |
| multi-scale gradient matching | 0.5 | all | flat / sloping surfaces, no fake bumps |
| edge band (2 px around GT discontinuities) | 0.25 | all | boundaries are ~3% of pixels |
| coarse (stride-2, pre-refinement) | 0.25 | all | keeps the refiner a residual |
| scale: \|g − sg(median(log z* − (r+s)))\| | 0.5 | B, C | explicit global-scale supervision; detached target, so r and s cannot absorb it |
| rel: SILog(r) | 0.5 | B, C | r alone is a complete shape model |
| local: mean s² | 0.1 | B, C | s stays a correction |
| camera: \|log f̂ − log f\| | 0.1 | B, C | unknown-camera fallback |
| surface: Σ_k π_k min(\|log z_k − log z*\|, 0.25) | 0.5 | C | robust plane fitting. Expected (not blended) error, so soft blends earn nothing; non-planar pixels stop pulling planes |
| gate: BCE(w, σ((e_direct − e_surface)/0.05)) | 0.1 | C | learn where geometry is better; prevents gate collapse |
| balance: 1 − H(usage)/log M | 0.02 | C | MoE load balancing |
| repel: mean exp(−‖p_k − p_l‖²/0.05) | 0.01 | C | no duplicate tokens |
| uncertainty (optional) | 0.1 | E | Laplace NLL on the detached residual |

Global-scale error (g_err, scale_err, scale_bias) is tracked separately from relative error (aligned AbsRel,
rel_aligned AbsRel). Loss-weight ablations: `train.py --loss '{"surface": 0.25}'`. The weights were not ablated in
this round. They are set from magnitude reasoning, so an ablation is listed as future work.

---

## 5. Optimisation (identical for the three)

* **Stage 2 (first 20% of the step plan).** DINOv2 is frozen and runs without autograd. New layers use LR 2e-4,
  warmup 300, cosine.
* **Stage 3.** Gradual unfreezing: the top 8 blocks, then the top 16 after 20% of the stage, then all 24 after 40%.
  DINOv2 peak LR is 1e-5 at the top block with layer-wise decay 0.85 per block, and no weight decay on pretrained
  weights. The decoder LR is halved, with a fresh 1000-step warmup. Cosine to 2%. Clipping at 1.0.
* **AdamW** (fused on CUDA), bf16 autocast, TF32. **EMA** of the weights (0.999) is what is validated and selected.
  This is Polyak averaging, and it reduces checkpoint-to-checkpoint variance, which was the V2 stage-3 problem.
* **Everything resumable:** model, EMA, optimizer, sampler position (epoch, offset), RNG, elapsed time, best score,
  completed time marks.

---

## 6. Evaluation

* **Internal validation** (selection) runs every `val_every` steps (identical steps for all runs), at the stage change,
  at 2 / 4 / 6 / 8 training hours (time-matched), and at the end. The metrics are AbsRel, δ1, RMSE per set (NYU,
  DIODE indoor, DIODE outdoor, Hypersim, vKITTI2), plus:
  * AbsRel by depth band, scale bias and spread, global scale error, median-aligned AbsRel (diagnostic only);
  * boundary AbsRel and F1, normal error of the predicted vs GT point cloud, flip consistency;
  * the scale and geometry diagnostics of §2;
  * the training-probe gap.

  The selection score is the geometric mean of AbsRel over the sets, as in the V2 experiments. "Core" = NYU + DIODE
  indoor + outdoor.
* **Official held-out splits** (`evaluate.py`, after training, never used for selection): NYU test (654, Eigen crop),
  DIODE val indoor / outdoor. They use the native ranges and also the ZoeDepth / Depth-Anything caps (10 / 10 / 80 m),
  each split's documented intrinsics, and report latency and peak memory. These are labelled *internal reproductions
  of the standard protocol*, not leaderboard results.
* **Report** (`_v3/report.md`, ONE file; machine-readable twin `report.json`). It is generated from the structured
  files the pipeline already writes (nothing is recomputed from tensors) and rewritten **atomically** at meaningful
  events: every preflight stage and any preflight failure, every validation, every checkpoint save, every error, run
  start / stop / finish, scheduler job changes, and a 20-minute scheduler heartbeat. A crash leaves the previous
  complete report; a section that fails to render is replaced by its own traceback. Every statement is labelled
  `[measured]`, `[calculated]`, `[unavailable]` (never guessed) or `[hypothesis]`. Sections: A overall status
  (PASS / WARN / FAIL), B environment and preflight (full test tracebacks, exact failed command), C dataset audit
  (raw / prepared availability, splits, leakage warnings, effective sampling), D architecture, E training health
  (every loss term, gradient norms, clipping, probe gap, checkpoints, validation milestones), F accuracy (internal
  validation and official held-out in SEPARATE tables), G architecture-specific diagnostics, H comparisons (step-matched,
  time-matched, official, V2 as non-identical protocol, top-3 bottlenecks, hypotheses, next experiments), I failure
  investigation (command, complete traceback, capped log excerpt, hypothesis, resume safety, recovery command).
  Regenerate it from the saved data at any time, with no GPU and no training:
  `python -m depthModelMax.v3.report` (`--runs DIR` for another runs directory). Raw logs and JSON files are kept.

Long-term targets (not promised in 20 h): NYU AbsRel < 0.08 meaningful, < 0.06 competitive, ~0.045 ambitious, plus a
large DIODE-outdoor gain.

---

## 7. GPU efficiency (two RTX 3090s)

VRAM allocation is not compute utilisation. V2 already ran near 100% utilisation, so the benchmark measures images per
second instead of filling memory. It runs on both GPUs in parallel and is bounded to 24 minutes. Per architecture:

1. **Full-size correctness at stage 3.** Every block trainable, real DINOv2-L weights. Checks: finite forward,
   positive depth, finite loss and gradients, every branch receives gradient, camera dependence, unknown-camera path,
   padded `predict`.
2. **Configuration search** at the real crop and global batch 16, as full optimizer steps with the EMA copy included:
   micro-batch 4 / 8 / 16 × activation checkpointing on / off. Larger sizes are skipped after an OOM. Selection:
   fastest with peak *reserved* ≤ card − 2.5 GiB.
3. For the winner: channels-last (kept if ≥ 3% faster), stage-2 timing, validation latency, and regional
   `torch.compile` of the ViT blocks in a child process with a timeout (kept only if ≥ 8% faster and compile < 5 min).
4. DataLoader workers: the smallest count that delivers ≥ 1.5× the fastest stage's img/s, with CPUs split between
   the two runs.
5. **GPU sharing probe.** This runs only if two low-memory copies fit with 3 GiB spare: two concurrent copies vs one.
   Sharing is used only if aggregate ≥ 1.10×, the slower copy gets ≥ 70% of the faster, and the card stays < 83 °C.
   Otherwise: one run per GPU (expected).

Always on: bf16 autocast, TF32, PyTorch SDPA (flash / memory-efficient kernels via timm and V3's attention), fused
AdamW, pinned memory, persistent workers, `expandable_segments`. No NCCL (one process per GPU). Power limits and clocks
are never changed. Temperatures, SM clocks and thermal-slowdown flags are logged every minute, with warnings at
≥ 83 °C.

---

## 8. The 20-hour schedule

* **Budget.** 20 h wall-clock for the whole experiment phase on both GPUs. It is an absolute deadline committed after
  the preflight (preflight ≈ 30–45 min, bounded, reported separately). The last 45 min are reserved for the
  official-split evaluations. A crash or restart never gives time back, and nothing extends the deadline without
  `train_v3.sh --authorize-extra-hours H`.
* **Plan (`budget.plan`).** All three architectures get the **same step plan S**: same images, LR curve and
  validation steps. Candidate layouts put two architectures sequentially on one GPU and one on the other. The plan
  uses the largest S for which every GPU sequence (steps + validations + start-up, measured timings, 5% margin) fits.
  This pairs the two fastest models. Ties start the riskiest model (GeometryFormer) and the control (DirectDepth) at
  hour 0.
  * With hypothetical timings (2.0 / 2.1 / 2.4 s per fine-tuning step) the result is: GPU 0 DirectDepth then
    ScaleDepth, GPU 1 GeometryFormer then about 8 h of spare time.
  * This is the user's suggested starting policy, adjusted from measured throughput.
  * Each run does its frozen stage and its fine-tuning stage inside its own plan.
* **Extension.** One extension uses the spare time on a GPU. The rule (`budget.choose_extension`): among the finished
  runs, a run still improving at the end of its plan, else the best one. It continues in a **new** run directory
  (`<run>_ext`) from the parent's `final.pt`, with all blocks trainable, a warm restart to 30% of the stage-3 peak and
  cosine decay to the deadline. The parent is never written. This measures how optimisation-limited that
  architecture is.
* **Time- and step-matched records.** Validation at identical steps, forced validations and bf16 EMA snapshots at
  2 / 4 / 6 / 8 training hours (`snapshots/time_*.pt`) and at 25 / 50 / 75 / 100% of the step plan
  (`snapshots/step_*.pt`).
* **Pilot gate.** A fresh run fails fast if its mean loss over steps 251–300 is > 5% above steps 1–50. A smoke step
  on real data must be finite before training starts.
* **Stop.** Each trainer stops cleanly (checkpoint, status `stopped`, reason `budget: ...`) at its own run budget or
  at the training deadline. The scheduler also writes `STOP` at the deadline. Finished runs end with a final
  validation and `final.pt`.

---

## 9. One-command launcher and scheduler

`./scripts/train_v3.sh`:

1. refuses macOS / non-Linux;
2. locates the repo, uses `$MAX_VENV` (default `~/vo_max/venv-cu128`), offline Hugging Face;
3. probes torch / CUDA and maps nvidia-smi index ↔ torch device ↔ UUID (`CUDA_DEVICE_ORDER=PCI_BUS_ID`);
4. requires both GPUs free. A GPU used by a V2 run (the `scripts/max` claims), a V3 run or a foreign process makes
   it stop and tell you the exact graceful command (e.g. `./scripts/max stop --run geospatial_query`). It never stops
   or kills anything;
5. checks the dataset caches and audits them, and loads the cached DINOv2-L offline;
6. checks disk space, and refuses existing V3 run directories without state;
7. runs the unit tests on the CPU, then the CUDA tests on each isolated GPU;
8. runs the benchmark (§7);
9. plans (§8), then writes `state.json` atomically;
10. starts the detached scheduler (own session, survives SSH logout);
11. waits for the first runs and prints the summary; exits.

**Re-running** is safe and idempotent (`tests/test_launch.py`):

* while running, it only prints the summary;
* if the scheduler died, it restarts it. The scheduler resumes failed or interrupted runs from their checkpoints under
  the original deadline, and nothing is re-planned or reset;
* a finished experiment is never restarted;
* concurrent invocations are serialised by a lock;
* existing checkpoints are never overwritten.

The trainer refuses to start a new run over `latest.pt`.

**Scheduler** (`scheduler.py`, pure `decide()` unit-tested):

* one run per GPU (or two only in proven sharing mode);
* GPU isolation by `CUDA_VISIBLE_DEVICES` with UUID verification in the trainer;
* `run_state.json` in the V2 claim format, so `./scripts/max` sees V3's GPUs as busy and vice versa;
* liveness by PID **and** command line (recycled PIDs never look alive);
* a failed run is resumed from its checkpoint up to 2 more times;
* an OOM halves the micro-batch at the same global batch and enables checkpointing;
* a pilot failure is not retried (it would repeat);
* a user `STOP` is left alone;
* official-split evaluations run on free GPUs with a 25-min limit.

State lives in `$MAX_HOME/runs/_v3/`: `state.json`, `queue.log`, `supervisor.json`, `report.md/json` and
`preflight-*/`. The preflight directory holds the probe, data audit, unit-test logs, benchmark JSON and plan.

---

## 10. Monitor

`./scripts/monitor_v3.sh`: curses, 2-s refresh, colours, readable over SSH, adapts to the terminal width (3 / 2 / 1
columns). `--once` prints one plain frame; `--ascii` avoids Unicode.

* **Per-run panels** (DirectDepth blue, ScaleDepth purple, GeometryFormer green; extensions in the parent's colour):
  status (running / validating / queued / finished / stopped / failed / stalled), physical GPU, branches, stage and
  unfrozen blocks, step progress bar, loss with trend and sparkline, img/s, micro-batch × accumulation, peak memory,
  elapsed, budget left, time to next validation, best checkpoint, latest NYU / DIODE-in / DIODE-out metrics, scale
  and geometry diagnostics, NYU val/train gap, recent warnings.
* **Global panel:** each GPU's utilisation, memory used / free, temperature, power and SM clock; CPU, load and RAM;
  the job queue; budget left and deadline; combined img/s; thermal warnings; scheduler liveness; recent events.
* **Comparison** at the latest common validation step. Unmatched steps are labelled as such.

The dashboard is read-only (`tests/test_monitor.py` snapshots the whole state tree before and after rendering). q /
Esc / Ctrl+C quit without touching training.

---

## 11. Initialisation

* DINOv2-L comes from the cached timm `lvd142m` weights. They are identical for the three models.
* All new modules are freshly initialised with the same seed.
* Zero-initialised outputs make each model start as a constant 4 m prediction (DirectDepth), or as 4 m × the focal
  prior (factorised models):
  * the depth head's last layer, s(x), the refiner residual, the convex-upsampling mask (uniform) and g_head start at
    zero;
  * plane offsets start at exp(g);
  * gate logits start at −1;
  * normals start near the optical axis.
* V2 checkpoints are **not** used: the V2 teacher was a direct-depth model trained on the same data, and copying it
  into one architecture only would break the controlled comparison.
* `model.init_from_checkpoint` copies same-name, same-shape tensors from any V3 checkpoint (tested) for later
  cross-architecture warm starts.

---

## 12. Size and memory (estimates; the preflight prints exact counts and measured peaks)

Parameter counts below were calculated by hand from layer shapes:

| | DirectDepth | ScaleDepth | GeometryFormer |
|---|---|---|---|
| DINOv2-L | 304.4 M | 304.4 M | 304.4 M |
| pyramid + context transformer | 25.5 M | 25.5 M | 25.5 M |
| heads + refiner | 0.2 M | 0.2 M | 0.2 M |
| scale transformer | – | 4.5 M | 4.5 M |
| surface transformer | – | – | 3.5 M |
| **total (new)** | **≈ 330 M (≈ 26 M)** | **≈ 335 M (≈ 30 M)** | **≈ 338 M (≈ 34 M)** |

Stage-3 static memory comes to about 6.8 GB: fp32 weights 1.35 GB, gradients ≤ 1.35, AdamW 2.7, EMA 1.35. Activations
at 336x448 in bf16 are estimated at about 1.0–1.3 GB per image without activation checkpointing and about
0.4–0.6 GB with it. Micro-batch 8 without checkpointing is therefore estimated at about 15–18 GB, which should fit
24 GB. The benchmark decides. Checkpoints:

* `latest.pt` ≈ 6.7 GB (+ `.prev`);
* `best_infer.pt` ≈ 1.35 GB;
* snapshots ≈ 0.68 GB each.

The preflight requires 60 GiB free, and snapshots stop below 60 GiB.

---

## 13. Tests (`depthModelMax/v3/tests/`)

| File | Runs | Covers |
|---|---|---|
| test_config | anywhere | three configurations, only branch flags differ, identical zoom labels (camera) for all three, canonical only as ablation, shared settings = V2 validation |
| test_budget | anywhere | LR / stages / gradual unfreezing, plan fits the budget, layout choice, sharing gate, extension rule |
| test_scheduler | anywhere | queue decisions, failure → resume, OOM fallback, pilot, user stop, deadline, extension, evaluation time limit, budget authorisation, V2-compatible GPU claims, PID + cmdline liveness, locks, atomic state |
| test_launch | anywhere | repeated invocation (no duplicates / reset / extension), lock, macOS refusal, busy GPU → refuse without stopping |
| test_monitor | anywhere | panels, narrow terminals, ASCII, read-only, states, unmatched-step labelling |
| test_report | anywhere | all report sections and labels, atomic write (failed rename / failed render keep the old file), preflight-failure and run-failure reports, traceback / unit-test-log parsing, capped excerpts, throttle + lock, CLI regeneration |
| test_shell | anywhere | script location, `bash -n`, macOS refusal, read-only monitor script |
| test_camera_aug | pinhole part anywhere; dataset part Lambda | crop / flip / resize / zoom intrinsics; TrainDataset plane test (camera zoom keeps scene depth; canonical = depth / s) |
| test_geometry | Lambda (CPU) | rays, plane intersections, invalid-plane masking, gradients near grazing, back-projection, normals, convex upsampling |
| test_refine_normal | Lambda (CPU) | edge gate: off by default, state dict unchanged, enabling reproduces the baseline bit for bit (also with a "trained" residual), gradient path, bound kept, warm start / old checkpoints; normal loss: zero for the right surface, camera dependence, no gradient to GT, no supervision across a discontinuity, invalid / far / uncalibrated / grazing cases, weight 0 changes nothing |
| test_model | Lambda (CPU) | shapes, finite depth, log-depth reconstruction, scale identifiability, scale-loss gradients only reach g, focal prior, unknown camera, assignment / gate / fusion, token diversity, all-invalid fallback, geometry gradients, empty-mask losses, predict + intrinsics, checkpoint init / inference load, DINOv2-L compatibility (meta device), uncertainty detachment |
| test_train | Lambda (CPU) | all three train; interrupt + resume (steps continue, elapsed time not reset); refusal to overwrite; run budget and deadline stops; extension from a finished parent; global-batch guard |
| test_gpu | Lambda, each GPU | isolation and UUID, bf16 forward / backward of the three models, fused AdamW, SDPA kernels, a real single-GPU training run |

Locally (MacBook): `python -m unittest depthModelMax.v3.tests.test_config ...`. The heavy tests skip themselves unless
`V3_LAMBDA_TESTS=1` on Linux.

---

## 14. Literature influences vs. this implementation

* **ScaleDepth** (Zhu et al. 2024) and **UniDAC**: factor metric depth into relative depth and a predicted scale. In
  UniDAC the scale correction varies over space. V3's version: log-space factorisation with an exact
  identifiability constraint (zero-mean r and s, centred refinement ⇒ mean log z = g), a detached robust-median target
  for g, an r-only SILog term, and a low-frequency, bounded s.
* **UniDepth / UniDepthV2** (Piccinelli et al.): camera-aware metric depth with dense camera-ray embeddings and a camera
  module. V3's version: ray Fourier features as attention keys of the scale and surface transformers, an
  unknown-camera token with an image-only focal estimate, and camera dropout.
* **Metric3D** (Yin et al.): canonical-camera transform. It motivates the focal prior β·log f (learned β) and the
  optional `canonical_zoom_relabel` ablation.
* **GeoDepth / plane-based depth** (P3Depth, PlaneRCNN, PlaneTR-style mask transformers): planar geometry and
  query-based plane segmentation. V3's version: planes relative to the global scale, a validity-masked assignment
  softmax, a truncated *expected* plane-fit loss (no reward for blending), an oracle-supervised freeform/structured
  gate, and MoE load balancing.
* **DPT** (Ranftl et al.): reassemble / fusion. **RAFT** (Teed & Deng): convex upsampling. **Depth Pro** (Bochkovskii
  et al.): emphasis on high-resolution boundary detail. **MiDaS**: gradient matching. **Mask2Former / DETR**:
  learned-query decoders. **Switch Transformer**: load balancing.
* **Engineering of this repository** (not claimed as novel research): the combination and its constraints, the
  oracle gate target, the NYU guard band, the training-probe diagnosis, and
  the scheduler / benchmark / budget system. Whether the combination is novel has not been established.

---

## 15. Risks and limitations

* **Nothing has run.** Memory, throughput, numerical stability and convergence of every new module are unverified
  until `train_v3.sh` runs. Bugs that the static checks cannot catch are possible; the preflight is designed to catch
  them before the budget starts.
* **20 h is short.** At about 7–10 img/s (an estimate, not a measurement), each architecture sees ~0.25–0.35 M images.
  Results may be undertrained; the report flags this. GeometryFormer's surface tokens may need longer to organise than
  the dense branches.
* **Small NYU training set** (795 frames, ~100 repeats). Overfitting is likely to limit NYU. Raw NYU frames would help
  but need an explicit download decision.
* **Hypersim intrinsics are nominal**, and the train/validation focal lengths are still few. Zoom augmentation helps
  camera-aware models, but its range is limited by the 384-px caches (zoom-out ≥ 0.875).
* **The camera zoom is ambiguous for DirectDepth by design.** The same apparent sizes come with different physical
  depths, and DirectDepth cannot see the focal length that explains them. That handicap is the effect the comparison
  is meant to measure, not a training artefact. The `canonical_zoom_relabel` ablation (`--zoom-mode canonical`) is
  not scheduled by `train_v3.sh`; runs that use it are labelled in config.json, status.json, the dashboard and the
  report.
* **Single seed.** Small differences between the three may be within run-to-run noise (not measured).
* **Loss weights are reasoned, not ablated.** The surface / gate / balance weights in particular may need tuning.
* **Evaluation-job GPU claims** are known to V3's scheduler, but not to `scripts/max`. A V2 launch during a ~10-min
  official evaluation could share a GPU.
* **Sharing mode** is implemented and planned, but it is expected not to trigger (V2 ran near 100% utilisation).
* The extension continues one architecture only; matched comparisons use the initial plans.

Future work (not in this round): loss-weight and token-count ablations, the uncertainty head as a calibrated per-pixel
error estimate, raw NYU frames, per-scene Hypersim intrinsics, larger zoom-out via padded crops, multi-seed runs.

---

## 16. Files

```
scripts/train_v3.sh, scripts/monitor_v3.sh     the two entry points (repo-level scripts/)
depthModelMax/v3/
  config.py      ModelConfig / LossConfig, the three experiments, shared settings, zoom label policy
  geometry.py    rays, plane intersections, back-projection, normals, intrinsics updates (torch)
  layers.py      SDPA attention, transformer / query blocks, fusion, convex upsampling, float32 output layers
  backbone.py    DINOv2 pyramid + context transformer          scale.py    camera-aware metric-scale transformer
  surface.py     surface-token transformer + gated fusion      refine.py   refinement + uncertainty head
  model.py       SGTT assembly, predict(), parameter accounting, checkpoint loading / initialisation
  losses.py      all loss terms                                 data.py     V2 caches + guard band + probe + audit
  evaluation.py  validation and diagnostics                     evaluate.py official-split evaluation
  train.py       single-GPU trainer                             bench.py    GPU checks and benchmark
  budget.py      budget / plans / schedules / extension rule    scheduler.py persistent queue supervisor
  launch.py      train_v3.sh logic (preflight, plan, start)    monitor.py  dashboard        report.py   report
  procs.py       paths, atomic files (json + text), locks, liveness, nvidia-smi, GPU claims
  tests/         see §13
Runs: $MAX_HOME/runs/v3_direct_depth, v3_scale_depth, v3_geometry_former, <run>_ext; state: $MAX_HOME/runs/_v3/
```

---

## 17. Optional experiments (depth-only, default OFF, separately identified)

Both are small, switchable, and never part of the three baselines. They exist as registered experiments
(`config.ABLATIONS`) with their own run ids, so a modified model can never be labelled as the original DirectDepth.

| tag | run id | change | baseline |
|---|---|---|---|
| `direct_edgegate` | `v3_direct_edgegate` | `ModelConfig.refine_edge_gate = True` | `v3_direct_depth` |
| `direct_normal` | `v3_direct_normal` | `LossConfig.normal = 0.1` | `v3_direct_depth` |

### 17.1 What the existing code already had (inspected before changing anything)

* Refiner (`refine.py`): convex x2 upsampling guided by stride-2 features (picks a side of an edge), then ONE bounded
  residual from RGB + coarse depth + features, zero-initialised, centred for the factorised models only. It is
  edge-*aware* through its inputs, but nothing multiplies the residual by a learned, depth-edge-dependent factor, and
  the DirectDepth residual is not centred (it can move the global scale by up to +-30%).
* Losses (`losses.py`): `grad` (multi-scale L1 of log-depth-gradient residuals; camera-free), `edge` (L1 in a 2-px band
  around GT discontinuities), `silog`, `coarse`. Surface normals existed only as an evaluation metric
  (`evaluation.py`), never as a training signal.

### 17.2 Edge-adaptive residual gate (`direct_edgegate`)

* **Mechanism.** `rho = refine_max * tanh(g(x) * raw(x))`, `g = 2 * sigmoid(w . [h(x), e(x)] + b)`. `h` = the refiner's
  hidden features, `e(x)` = a DETACHED depth-edge cue (max-pooled `tanh(|grad log z_coarse| / 0.05)`, scale-free).
  `w = b = 0` at initialisation, so `g = 1` exactly and the model reproduces the ungated prediction bit for bit,
  including when warm-started from a trained DirectDepth checkpoint (`tests/test_refine_normal.py`). `g in (0, 2)`
  can switch the residual off in flat regions and double its slope at depth edges; the tanh bound is applied after
  the gate, so the residual range (and therefore its possible effect on metric scale) is the baseline's, never wider.
  It is not removed either: the residual stays un-centred, so scale drift is only *bounded*, and it is logged
  (`diag_refine_shift`, `diag_refine_abs`, `diag_refine_gate_mean`).
* **Hypothesis.** The single un-gated residual trades detail against flat-region noise (the `grad` loss penalises
  spurious gradients everywhere). Letting the network localise the residual to depth edges should raise boundary /
  thin-structure accuracy (edge AbsRel, edge F1) without hurting flat-region or global accuracy. Unproven.
* **Why existing methods do not already do this.** Guided / joint-bilateral upsampling and edge-aware refinement
  exist in the depth literature (and the convex upsampling used here is one), but they are not a learned multiplicative
  gate on a bounded metric-log-depth residual with a scale-free depth-edge cue, initialised to identity so it can be
  warm-started from an existing checkpoint. This is an engineering variant, not a claim of novelty; whether the
  combination helps is exactly what the ablation measures. A conv stack could in principle learn the same function,
  so the expected gain is small.
* **Cost.** 34 parameters (hidden 32 + cue channel + bias), one 1x1 convolution and a few element-wise ops at full
  resolution: < 0.1% of the refiner's FLOPs (about 5 MMACs vs about 5.7 GMACs per 336x448 image); activation memory
  of a few (B,1,H,W) float32 maps. Measured speed and memory: first Lambda run.
* **Gradient path (derived and tested).** `rho = R tanh(g raw)` so `d rho / d g = R sech^2(g raw) * raw` and the gate
  parameters receive `dL/drho * R sech^2(g raw) * raw * dg/dw`. The gate's gradient is therefore proportional to the
  *underlying residual* `raw`, not to the gate value. (a) **Fresh DirectDepth**: the correction layer is zero-initialised,
  `raw == 0` everywhere, so the gate gradient is exactly zero for the first optimiser step (the correction layer's is not,
  since `g = 1`); after that step `raw != 0` and the gate learns. (b) **Warm start from a trained checkpoint**: `raw != 0`
  already, so the gate receives a non-zero gradient at the very first step while the prediction is still bit-identical to
  the baseline's. Both cases are tested on CPU (`test_refine_normal.py`) and on the GPU (`test_gpu.py`). The edge cue is
  detached, so no gradient reaches the coarse depth through it.
* **Ablation that validates it.** Same plan, dataset mixture, crop, optimizer, augmentation, steps and evaluation,
  only `refine_edge_gate`: compare edge AbsRel / edge F1 / AbsRel / scale bias on internal validation AND the official
  splits against `v3_direct_depth`. A gate that is saturated (mean gate ~0 or ~2) or leaves edge metrics unchanged
  refutes the hypothesis (the report flags saturation).

### 17.3 Camera-ray-aware surface-normal loss (`direct_normal`)

* **Mechanism** (`losses.surface_normal_loss`). Normals from `Z * ray(u, v; K)` of the PREDICTED and GT depth with the
  sample's own (crop / flip / zoom-updated) intrinsics, central differences over +-2 px, loss `1 - cos`. GT normals are
  built under `no_grad` (no gradient into targets). Only pixels whose GT 4-neighbourhood is valid, within 4% (log
  depth) of the centre, outside the 2-px GT-discontinuity band, with GT depth in [0.05, 80] m and a non-grazing
  surface (|n . ray| >= 0.2) count, and an image needs >= 64 of them: nothing is smoothed across an object boundary
  and sparse or distant LiDAR does not dominate. Calibration-less samples are skipped. Weight 0 means the term is not
  computed at all, so every baseline loss value is unchanged.
* **Hypothesis.** Directly penalising surface *orientation*, with the focal-length-dependent mapping from depth
  gradients to angles, reduces normal error and median-aligned depth error (shape), especially on planar indoor
  structure and ground planes outdoors. Normals are invariant to global scale, so it carries **no metric-scale
  information** and must not be expected to fix scale bias.
* **Why it is not an existing term.** `grad` matches camera-free 1-px log-depth gradients with L1, including across depth
  jumps; the normal term is an angular, intrinsics-weighted error over a 2-px baseline restricted to smooth valid
  surfaces. They overlap (both are first-derivative constraints), so the expected gain is modest. Risk: outdoor GT
  normals are noisy; the ~55 degree outdoor normal error in earlier evaluations is partly label noise, and training on
  noisy normals may do nothing or hurt. It is therefore OFF by default and validated, not assumed.
* **Ablation that validates it.** Same everything, only `normal = 0.1` (`--ablation direct_normal`): compare normal
  error, median-aligned AbsRel (shape) and raw AbsRel / scale bias (must not regress) on internal validation and the
  official splits. A follow-up sweep of the weight (0.05 / 0.2) is only justified if the 0.1 run is not worse.

### 17.4 Running them (nothing here is started automatically; no long run was launched)

`train.py` reads the baseline's `config.json` and REFUSES to start an ablation unless it is a controlled comparison:
same shared settings, step plan, zoom convention and, importantly, the same datasets actually used (train / validation
row counts, so a Hypersim or Virtual KITTI 2 cache that became ready after the baseline cannot be silently enabled in
only one run), with only the declared model / loss keys different (`config.matched_mismatches`). A run whose model or
loss is modified cannot use a baseline run id (`config.identity_problem`).

From scratch (the clean comparison; same plan file as the baseline):

```bash
RUNS=$HOME/vo_max/runs
python -m depthModelMax.v3.train --run-dir $RUNS/v3_direct_edgegate --arch direct --ablation direct_edgegate \
  --plan "@$RUNS/v3_direct_depth/plan.json" --micro-batch 8 --accum 2 --workers 6 --budget-hours 6
```

(the scheduler's recorded micro-batch / accumulation of the baseline are in `_v3/state.json`; global batch 16 is
enforced).

**Warm start from the finished DirectDepth checkpoint** (the gate starts at the identity; the baseline checkpoint is only
read). A warm-started model must be compared with a **control extension of the very same checkpoint**, never with the
baseline itself (which received fewer steps) nor with an extension of a different length. `train.py` enforces this:
`--ablation` together with `--extend-from` is refused without `--control`, and the experiment is refused unless it matches
the control's recorded config in the parent checkpoint (path, step, size), step plan, LR peak and warmup, shared settings
(dataset mixture, crop, optimizer, LR, augmentation, **seed = data order**), datasets actually used, and in every model /
loss key except the declared one. Both runs resume the parent's EMA and AdamW state (for the experiment, matched by
parameter name; only the 34 gate parameters start fresh), restart the data stream at the same position with the same seed,
and use the same extension LR schedule. Not bit-identical afterwards: the gate's own gradient joins the global clipping
norm, and the gate learns. Steps:

```bash
RUNS=$HOME/vo_max/runs; CK=$RUNS/v3_direct_depth/checkpoints/final.pt
PLAN='{"total_steps":N,"stage2_steps":0,"stage3_steps":N,"val_every":V,"step_marks":[]}'    # one plan for BOTH runs
COMMON="--arch direct --plan $PLAN --extend-from $CK --micro-batch 8 --accum 2 --workers 6 --budget-hours 6"
python -m depthModelMax.v3.train --run-dir $RUNS/v3_direct_ext_control $COMMON
python -m depthModelMax.v3.train --run-dir $RUNS/v3_direct_edgegate --ablation direct_edgegate --control v3_direct_ext_control $COMMON
```

(run them one after the other, or on two GPUs. `v3_direct_depth_ext`, the scheduler's extension, was written by code that
did not record the parent checkpoint's size and has its own plan, so the matched check will report a mismatch: run a fresh control). New runs also record per-component gradient norms
(`gn`), the fraction of clipped steps (`clipped`), the git commit and the matched-protocol check in config.json, and
`evaluate.py` now records normal error and distance-band errors for the official splits.
