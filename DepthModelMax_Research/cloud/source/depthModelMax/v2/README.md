# DepthModelMax V2

A pretrained-backbone metric-depth **teacher**, kept separate from the original
206M-parameter `depthModelMax` (which is unchanged and still usable as a
baseline). V2 is meant to be distilled into a small student later. For now it
is optimized for depth accuracy.

## Architecture experiments (one command)

```bash
cd depthModelMax/v2
./train.sh       # checks everything, checkpoints and stops the old runs, starts RayQuery (GPU 0) and
                 # SpatialQuery (GPU 1), queues GeoSpatialQuery; safe to rerun; survives logout
./monitor.sh     # live read-only dashboard of the three experiments, queue, GPUs (q quits)
```

What the three architectures are, the audit that motivated them, the shared training changes, and the
limitations are in [README_EXPERIMENTS.md](README_EXPERIMENTS.md).

## Quick start (on the GPU workstation)

```bash
./scripts/max setup                       # private venv, pinned CUDA PyTorch stack, verified
./scripts/max data                        # prepare / verify NYU + DIODE caches
./scripts/max train --run query_teacher   # GPU checks, then detached training on both GPUs
./scripts/max status                      # state, step, metrics, GPUs, checkpoints, errors
```

`./scripts/max stop|resume|logs|export --run NAME` manage a run, and
`./scripts/max help` explains everything. `resume --gpus 1` continues a 2-GPU
run on one GPU (same global batch via gradient accumulation), `resume --hours H`
sets a new total time budget, and `bench` measures 1- vs 2-GPU throughput.
The query_teacher crash, its fix, the 1-GPU option, and the accuracy and
evaluation plans are in [QUERY_TEACHER_PLAN.md](QUERY_TEACHER_PLAN.md).

Two independent experiments, one per GPU, with a live dashboard:

```bash
./scripts/max resume --run query_teacher --gpus 1 --gpu-id 0
./scripts/max train  --run query_teacher_v2 --gpus 1 --gpu-id 1 --init-from teacher_v2 --preset improved
./scripts/max watch                       # read-only; q quits, training keeps running
```

`--gpu-id N` is physical GPU N as nvidia-smi numbers it. It is isolated per run
with `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES`, and the trainer
verifies it by UUID. A GPU that another live run uses is refused (section 5 of
the plan). `train` refuses CPU unless you pass
`--cpu` (tests only). It initializes from `teacher_v2/best_infer.pt` when that
file exists (`--init-from none` turns this off). `teacher_v2` itself is never
resumed or written.

The research question V2 is built around: **can learned, distance-conditioned
ratio queries recover accurate metric depth while sharing almost all of the
expensive computation across queries?** The primary model (`--ablation query`)
therefore *learns* a similarity function S(q, x) for any query distance q, and
metric depth is *recovered* from a set of predicted similarity maps by a
differentiable ratio-curve fit, then refined with RGB guidance. Nothing
query-dependent touches the transformer.

```text
RGB ──> DINOv2 (timm, pretrained, run ONCE per image)
     ──> 4 intermediate layers + class-token readout
     ──> DPT reassemble + fusion ──> half-res trunk (+ RGB skip)                        shared
     ──> query features F (stride 4), low-rank basis P(x), coarse image tokens          shared
q ──> distance encoder e(q) (Fourier features of log q + MLP)                            per query
     ──> cross-attention of e(q) over the image tokens (image-wide context)             per query
     ──> FiLM(F; e) ──> 2 × [depthwise 3×3 (dil. 1, 2) + FiLM(e) + pointwise MLP]        per query
     ──> logit + u(q)·P(x) ──> sigmoid ──> S(q, x) ≈ min(q/z, z/q)                       per query
{S(q_i)} ──> differentiable ratio-curve fit (stable softmin, log-depth average)
     ──> RGB-guided residual refiner (also sees the fit residual and posterior width)
     ──> metric depth in meters (0.05–300 m)
```

S is never computed from a predicted depth. The query distance enters the
learned computation in four places: the distance embedding, the attention
query, the FiLM scales/shifts of every per-query layer, and the coefficients
u(q) of the rank-16 bilinear term. The per-query decoder is small (about
1 GMAC per query at 392×518, against about 366 GMAC for the ViT-L backbone
alone; estimates from layer shapes), so 32 queries cost roughly a tenth of the
backbone and need no transformer pass.

### Depth recovery (`model.CurveFit`)

For candidate depths z_j (256 log-spaced, 0.05–300 m plus a 0.5 log-unit
margin) and queries q_i:

    E_j = mean_i (S(q_i) − min(q_i/z_j, z_j/q_i))²        (one batched matmul, chunked over pixels)

* **hard** (baseline): argmin_j E_j with parabolic sub-candidate refinement.
  The original linear-grid decoder (`depthModelMax.endpoints.probabilitiesToDepth`)
  also remains available as `evaluate.py --decode ratio_fit`.
* **soft** (trained): w_j = softmax(−(E_j − min E)/T), log ẑ = Σ_j w_j log z_j.
  The temperature is T = 2·a·σ², where a = mean_i T_ij*² is the Gauss–Newton
  curvature of E at the best candidate. For a response that is close to a ratio
  curve, the weights then form a Gaussian over log-depth with standard
  deviation σ, whatever the number and placement of the queries. σ is
  cosine-annealed from 0.3 to 0.1 over the first 30% of training
  (`--fit-sigma-start/--fit-sigma/--fit-anneal-frac`) and never goes below
  1.5 candidate steps, which prevents collapse onto a single candidate. The
  average is restricted to ±0.6 log units around the best candidate, so the
  weights cannot spread over the whole range or average two separate minima.
  The fit runs in fp32 even inside bf16 autocast.

The final depth loss backpropagates through this fit into the query decoder,
the distance encoder, and the shared layers.

### Responses: three representations, compared under `--ablation`

| ablation | response representation | depth used as output | losses |
|---|---|---|---|
| **`query`** (default) | learned, independent per query (above) | soft curve fit → refiner | depth¹ + ratio (2.0) |
| `query_consistency` | same | same | + curve-residual regularizer (0.5) |
| `query_aux` | same + auxiliary direct log-depth head (training signal only) | same (never the aux head) | + aux L1 (0.1) |
| `query_ratio_only` | same, no refiner | soft curve fit | ratio only (does depth supervision through the fit matter?) |
| `mixture` | structured: 16 learned per-pixel log-depth centres c_k and weights w_k; S(q) = Σ w_k·exp(−\|log q − c_k\|) | soft curve fit → refiner | depth¹ + ratio (2.0) |
| `direct` | one log-depth; S computed from it | refined direct depth | depth¹ (original V2 teacher) |
| `direct_ratio` | same | same | depth¹ + ratio (0.5) (original) |
| `bins_ratio` | 64 fixed bins (original) | exp(Σ w log z) | depth¹ + ratio (0.5) + bin CE (original) |

¹ depth = `l1log` + `silog` + 0.5·`grad` (multi-scale log-gradient matching) on
the refined depth, plus 0.2·`coarse` (l1log of the pre-refiner depth, i.e. the
curve-fit depth for the query heads).

The legacy `bins` head can collapse into ordinary depth prediction because its
depth is a weighted mean of fixed bins and only that mean is supervised. The
`query` head is instead trained on the responses themselves: at every training
query, the MSE-optimal S for an ambiguous pixel is the expected ratio curve,
which is generally *not* the curve of any single depth. The architecture can
therefore represent more than one scalar per pixel. Whether a trained model
uses that capacity has to be measured: `validate_query.py` reports the residual
between each learned curve and its best single-depth curve, where that residual
is concentrated (depth edges or elsewhere), and its correlation with depth
error. **Neither the mixture weights nor the response shape have been shown
to be calibrated uncertainty.**

### Training queries (`losses.sample_queries`, independent of any corner detector)

Per image (40 queries by default, all decoded from one backbone pass):

* 24 **recovery** queries, stratified log-uniform over the global 0.05–300 m
  range. They never look at the ground truth, so the depth recovered from them
  behaves like the depth at inference. Only these feed the fit.
* 16 **supervision** queries, which receive only the similarity loss:
  4 log-uniform over this image's own depth range (2nd–98th percentile, ×/÷2),
  4 near GT depths (log-normal σ = 0.1), 4 at either side of, or between, GT
  depth edges, and 2 ± pairs at log-offsets δ ∈ [0.05, 0.35] around a GT depth,
  which separate nearby depth hypotheses.

The similarity loss is MSE between S and min(q/z, z/q) at 4,096 valid pixels per
image, with pixels within 1 px of a depth edge drawn 4× as often. Every loss
term and diagnostic (fit residual, posterior width, effective number of
candidates, response spread across queries) is logged.

### Parameters (estimated from layer shapes; `validate_query.py` prints exact counts)

| backbone | V2 direct (measured) | query decoder | mixture head |
|---|---:|---:|---:|
| large | 328.2M | +0.70M (−577 for the removed direct head, +576 refiner input channels) | +0.55M |
| giant | 1,189.7M | +0.73M | +0.70M |

Weights of the per-query part are deliberately small; the decoder's width is
`--query-channels` (96) if the ablations show capacity is limiting.

### Initializing from `teacher_v2`

`--init-from RUN/checkpoints/best_infer.pt` (or `latest.pt`) copies every
tensor whose name and shape match: backbone, DPT decoder, trunk, `rgb_full`,
`feat_reduce`, and refiner. The refiner's first convolution gains two input
channels (fit residual and posterior width). They are appended last, so the old
weights are copied into the first 36 channels and the new ones start at zero:
the refiner initially computes exactly what it did before. `head_out` (the
direct head) is unused, and the query decoder starts fresh. The report lists
every reused, extended, new, and unused tensor and goes to
`RUN/init_report.json`. The source checkpoint is only read. Its optimizer state
is **not** used, because the parameters differ, so the new run starts its own
optimizer, schedule, and step counter. `--init-from` refuses a path inside the
new run directory, and a run directory with an existing `latest.pt` is never
reused.

## Data

Run `scripts/prepare_max_data.sh`. Everything lives under `$MAX_DATA`
(default `~/vo_max/data`), one directory per split, with `rgb.npy` (uint8),
`depth.npy` (float16 meters, 0 = invalid), `manifest.jsonl` (source file,
scene, split), `meta.json` (units, depth range, license, `official_eval`),
and a `COMPLETE` marker. Splits are written to a temporary directory and
renamed into place. A cache is reused only if its marker, header shapes,
counts, manifest, and sampled contents all check out. Invalid caches are moved
aside, never deleted.

| dataset | source / license | size | splits used |
|---|---|---|---|
| NYU Depth V2 (required) | Ultralytics PNG conversion, CC BY-NC-SA 3.0 | 441 MB zip | train 795 (scene-block holdout for val), **official test 654 = eval only** |
| DIODE | diode-dataset S3, MIT, MD5 verified | val 2.6 GB; train 81 GB (opt-in `--diode-train`) | val_indoor 325 / val_outdoor 446 = eval only; train for training |
| Hypersim (optional) | Apple ml-hypersim, CC BY-SA 3.0 | ~2–3 MB/frame via HTTP range reads; never whole scenes | scene-level train / val; **test = eval only** |
| Virtual KITTI 2 (optional) | Naver Labs, CC BY-NC-SA 3.0 | 15.7 GB tars | Scene20 = val, others train |

NYU recovery reuses, in order: PNGs already extracted under either
`train/data_nyu/` or `depthModelMax/data/nyu_depth_v2/`; any archive that
passes the size and full ZIP CRC checks (including a `.part` left by an old
trainer, which is continued); and finally a resumable download. Downloads
use HTTP `Range`: a `206` response continues the transfer, and a `200`
restarts it from zero, so two different responses are never spliced together.
`--repair-legacy` regenerates only the *invalid* 128×128 caches used by the
older trainers.

Every download is checked against `--max-download-gb` (default 20) and the
free space on the filesystem. NAS free space is not your quota; ask the
administrators for it (`quota -s` where available).

Training images are cached with the short side at 384 px (aspect ratio
preserved) and randomly cropped to 336×448. Flips and colour jitter are also
used. There is no random rescaling, because rescaling would change apparent
metric scale. Evaluation splits are stored at native resolution.

**Input scale (fixed in this revision).** Training crops are taken from the
384 px caches at 1:1, so a metric model learns object sizes at that pixel
scale. Validation and `predict()` used to resize to a 336 px short side, which
is a 0.875× change of the apparent focal length. A metric model that relies on
apparent size would read every scene about 1/0.875 ≈ 1.14× too far away, which
by itself adds about 0.13 AbsRel. Validation, evaluation, and `predict()` now
resize to the training scale (short side 384, `--short-side`) and *pad* to a
multiple of 14 instead of resizing. `evaluate.py --short-side 336` reproduces
the old behaviour, so `teacher_v2` can be re-scored both ways (a cheap check
of this explanation).

**DIODE (fixed in this revision).** The DIODE `train` cache merges indoor and
outdoor scans under one 0.1–300 m range. Rows now carry their domain from the
manifest scene path, which is used as follows:

* validation scenes are held out per domain, and `diode_indoor` /
  `diode_outdoor` are validated and reported separately (previously one hash
  draw over about 30 scenes decided whether the DIODE validation set was mostly
  indoor or mostly outdoor);
* each row's depth range for query sampling comes from its own domain
  (indoor 0.1–50 m, outdoor 0.1–300 m);
* domains are sampled equally within the dataset (`--no-domain-balance` turns
  this off), and the default weights are `nyu:1,diode:1.5,hypersim:1,vkitti2:0.5`.
  With NYU and DIODE only, that is 40% NYU, 30% DIODE indoor, and 30% DIODE outdoor.
  The trainer logs rows and draw shares per dataset and domain at start-up.

Depth losses are now averaged per image, so a fully valid NYU frame and a
DIODE outdoor frame with sky masked out weigh the same. All depth terms are in
log space and the ratio target is scale-invariant (S(cq, cz) = S(q, z)), so
1 m indoor and 100 m outdoor errors are balanced without per-dataset
normalization. GT outside the model's 0.05–300 m output range is masked. The
official splits (NYU test, DIODE val) are still refused by the training
loader.

A dataset whose cache is not ready is skipped, so training can start on NYU alone.

## Training stages

`depthModelMax.v2.train` runs under `torchrun`:

0. Checks the environment, GPUs, and BF16 support (it exits immediately if CUDA is unavailable unless `--allow-cpu` is given), downloads the backbone weights on rank 0 only, and validates the dataset caches. With `--init-from`, compatible weights are copied from the given checkpoint (see above).
1. Smoke test: forward, backward, and optimizer steps at **lr = 0** in both modes. These check that losses and gradients are finite and measure step time and peak VRAM. The measured step times (the slowest rank's) set the schedule on rank 0, which broadcasts it: `stage2_steps` and `stage3_steps` fill `--hours` (default 40), with 8% reserved for validation and checkpoints.
2. Decoder and refiner train with the backbone frozen (`--stage2-frac`, default 12% of the budget). The backbone runs without autograd during this stage.
3. The last `--unfreeze-blocks` backbone blocks fine-tune (default `-1`, all blocks) at `--lr-backbone 1e-5`, while new layers use `--lr 2e-4`. Both use warmup followed by cosine decay.
4. Training stops. `--final-eval` then evaluates `best_infer.pt` on the official held-out splits.

Validation runs about every 30 minutes on scene-disjoint held-out training
data. The model is selected on the **mean metric AbsRel across validation
groups** (NYU, DIODE indoor, DIODE outdoor, ...), never on ratio MSE. Query
heads also log the curve-fit AbsRel before the refiner and the ratio-map MSE at
the inference queries. Official eval splits are refused by the training loader.

Checkpoints are written to `RUN/checkpoints/`:

* `latest.pt` and `latest.prev.pt`: full resumable state. This covers model, optimizer, stage and step, sampler epoch and offset, elapsed time, schedule, RNG state, arguments, model/loss configuration, backbone ID with its Hugging Face snapshot hash, and history.
* `best_infer.pt`: weights and configuration only.

Saves are atomic (temporary file, `fsync`, then `os.replace`). A new run never
overwrites an existing `latest.pt`. A resume first hard-links the checkpoint
it starts from into `checkpoints/resume_points/stepNNNNNNN/`.

Multi-GPU runs make every decision that affects the order of collectives once
and share it. The schedule comes from rank 0. One all-reduce per step carries
the stop flag, rank 0's budget and checkpoint clocks, and an equality check of
step, stage, stage length and validate/stage-end. A disagreement raises
`RankDesync` on every rank instead of hanging until the NCCL timeout. On
resume with a different GPU count, `--accum` is recomputed to keep the global
batch, and the data stream continues at the same global position. See
[QUERY_TEACHER_PLAN.md](QUERY_TEACHER_PLAN.md) for details and limits.

Optional, off by default:
* `--canonical-focal F`: new runs only; needs the focal length at inference.
* `--scale-aug A`: metric-consistent zoom.
* `--llrd`, `--stage3-lr-scale`, `--stage3-warmup`: stage-3 fine-tuning
  stability.
* `--global-batch N`: sets `--accum`.

DDP is the default; each 3090 holds a full replica (the two cards are not a
48 GB pool). `--fsdp` switches to FSDP2 (`fully_shard` per backbone block +
root, BF16 params / FP32 reduce) for configurations whose full training state
will not fit on one card, e.g. Giant with all blocks trainable. The FSDP path
has **not** been run on GPUs yet; profile it before relying on it.
`--grad-ckpt` enables activation checkpointing; attention uses PyTorch SDPA
(flash attention under BF16).

## Choosing the backbone

`./scripts/max profile [--two-gpu]` is optional. Run it on the idle workstation. It tries Giant with 8,
16, or all blocks trainable, and Large with all or 12 blocks trainable, at
several batch sizes, each in its own subprocess on one GPU. For each it
records trainable parameters, peak VRAM, forward/backward and optimizer times,
and images per second. It then picks the largest backbone that fits under
22.5 GiB and still sees at least 1.5M images in the budget. Giant therefore
wins only if it trains fast enough to make real progress. The result is
written to `runs/profile_<ablation>/recommended.json`, which `./scripts/max train` picks up automatically for that ablation
(without a profile it uses batch 4 per GPU, 2 accumulation steps, and backbone activation checkpointing).
Pass `--two-gpu` to re-measure the winner under 2-GPU DDP.

**Expected outcome (estimate, not measured):** full-fine-tuned Large, batch
4–8 per GPU with checkpointing. Giant is likely to fit only with 8–16 blocks
unfrozen, at roughly a quarter of the throughput.

## Workstation tool (`./scripts/max`)

One command replaces the old `*_max.sh` scripts. `scripts/max` is a minimal
launcher for `depthModelMax/v2/cli.py`, which uses only the Python standard
library, so it works before the venv exists. Everything lives under
`$MAX_HOME` (default `~/vo_max`): `venv-cu128/`, `data/`, `runs/<name>/`, `exports/`,
and `evals/`. Directories are mode 700, nothing uses sudo, and nothing is
pushed anywhere.

| command | what it does |
|---|---|
| `setup [--check] [--relock] [--cuda cu126]` | Creates the venv and installs torch 2.9.1 + torchvision 0.24.1 together from the cu128 index. It pins that whole CUDA stack as constraints for everything else, verifies versions + `pip check` + GPUs, and freezes `~/vo_max/requirements-venv-cu128.lock`. Later setups install exactly the lock. `--check` only verifies, installing nothing. |
| `data [--check] [prepare args]` | Prepares or verifies caches (default `--datasets nyu,diode`); a lock prevents two runs at once. |
| `train --run NAME` | Checks GPUs first, then starts a detached supervisor that runs torchrun on both GPUs. Options: `--ablation`, `--hours`, `--init-from auto\|none\|RUN\|PATH`, `--gpus`, `--backbone`, `--foreground`, `-- trainer args`. |
| `status [--run NAME]` | All runs, then details: RUNNING / STOPPING / STOPPED / FAILED / FINISHED, step/total, progressing or not, losses, current and best validation, checkpoints (integrity-checked), recent errors, GPUs. |
| `stop --run NAME [--force]` | Writes `RUN/STOP`. The trainer saves after the current step (also mid-validation) and exits; this waits for it. |
| `resume --run NAME` | Exact resume (model, optimizer, schedule, data position, RNG) after checking that the checkpoint matches the current architecture. |
| `logs --run NAME [-f]`, `export --run NAME` | Prints or follows the log; writes fp16 weights to `~/vo_max/exports/NAME/` (never into the run). |
| `profile`, `eval --run NAME`, `validate`, `ablate [HEADS]` | Optional: measure batch/memory, evaluate on the official splits, run the unit + GPU validation suites, or run a fair equal-step head comparison. |

**Environment.** The tool uses `$MAX_VENV`, default `~/vo_max/venv-cu128`
(torch 2.9.1+cu128). The older `~/vo_max/venv`, which has an incompatible
CUDA 13 PyTorch, is never selected implicitly: the launcher and the CLI ignore
it, and if it is the only venv present, commands say so and stop. Set
`MAX_VENV` to choose another venv explicitly; lock and verification records
are kept per venv. On the workstation, verify the existing working
environment without installing anything:

```bash
./scripts/max setup --check
```

**Before anything expensive**, `train`/`resume` probe the venv's torch in a
subprocess. The probe checks that it is the pinned CUDA build
(2.9.1+cu128, or the version `setup` verified), that the driver's CUDA version is at least torch's, that both
GPUs are visible, that an exact allocation+matmul test passes on each, and that
each has enough free VRAM for the backbone (Large: 18 GiB). Any failure
refuses the start with the reason. The trainer repeats the allocation test on
every rank before loading data.

**Runs and checkpoints.** A run name is its directory
`runs/NAME/`, which holds the config, launch records, logs, and checkpoints.
`train` refuses a name that already has checkpoints and offers `resume`, or a
new name with `--init-from NAME`. `resume` loads the checkpoint lazily
(`mmap`) and compares every tensor with what the current code builds from the
saved config. If they differ, it explains that exact resume is impossible
and suggests `train --run NEW --init-from NAME` (compatible weights copied,
fresh optimizer). A truncated `latest.pt` falls back to `latest.prev.pt`.
`teacher_v2` (and any name in `MAX_PROTECTED_RUNS`) is never resumed,
trained into, or exported into; it is only read for `--init-from`.

**Reliable state.** The detached supervisor holds an exclusive `flock` on
`RUN/.lock` while the trainer runs. It records the outcome (and the error
lines of a failure) in `RUN/run_state.json` and removes `RUN/STOP` afterwards.
The kernel drops the lock if the supervisor dies, so `status` reports a killed
run as FAILED (and corrects the file) instead of RUNNING. Runs started by the
old tmux scripts are still found through their process command line. There is
no tmux; you can log out after `train`. If logind has `KillUserProcesses=yes`
and `Linger=no` (`setup` warns about this), ask an administrator about
lingering.

To download exported weights, run this on your Mac or PC:

```bash
rsync -avP <ssh-host-alias>:'~/vo_max/exports/query_teacher/' ./depthmax_v2/
```

To use the weights locally:

```python
from depthModelMax.v2.model import load_inference
model = load_inference('depthmax_v2_....pt', device='mps')  # 'cuda' or 'cpu'
depth_m = model.predict(rgb01)  # (B,3,H,W) in [0,1] -> (B,H,W) meters
```

Paths can be overridden with `MAX_HOME`, `MAX_DATA`, `MAX_RUNS`, `MAX_VENV`,
and `HF_HOME`.

## Evaluation

```bash
python -m depthModelMax.v2.evaluate --checkpoint RUN/checkpoints/best_infer.pt --out RUN/eval
python -m depthModelMax.v2.evaluate --checkpoint ... --query-counts 2,4,8,16,32,64 --out RUN/eval_sweep  # accuracy vs queries
python -m depthModelMax.v2.evaluate --checkpoint ... --decode hard --out RUN/eval_hard      # hard curve fit, no refiner
python -m depthModelMax.v2.evaluate --checkpoint ... --decode ratio_fit --out RUN/eval   # original linear-grid decoder
python -m depthModelMax.v2.evaluate --checkpoint teacher_v2/.../best_infer.pt --short-side 336 --out ...  # old input scale
python -m depthModelMax.v2.compare --out comparison.md RUN_A RUN_B ...                   # side-by-side table
python -m depthModelMax.v2.evaluate --baseline small-refined --out reports/v2-baseline-small-refined
python -m depthModelMax.v2.evaluate --baseline da2-metric --da2-weights depth_anything_v2_metric_hypersim_vits.pth --da2-max-depth 20 --out ...
```

Each split is reported separately: NYU test, DIODE indoor, and Hypersim test
are indoor; DIODE outdoor and VKITTI2 are outdoor. The report has three
blocks:

* **Raw metric**: AbsRel, SqRel, RMSE, MAE, log RMSE, SILog, and δ1/δ2/δ3, averaged per image. NYU uses the Eigen crop.
* **Boundary**: AbsRel and RMSE within 2 px of ground-truth depth edges, plus edge precision, recall, and F1.
* **Scale-aligned**: per-image median scaling. This block is kept separate and is not metric depth.

For query heads, every split is also reported per decode: `refined` (model
output), `soft` (differentiable fit before the refiner), and `hard` (argmin
fit). Each decode gets raw and boundary metrics, plus the ratio-map MSE against
min(q/z, z/q) at the inference queries. The boundary metrics show whether the
refiner sharpens real depth edges or only smooths. `--query-counts` adds
accuracy and latency as a function of the number of queries. The report also
includes parameters, median latency (primary output only), and peak inference
VRAM. Evaluation needs CUDA unless `--device cpu`/`mps` is given explicitly.
Four-panel PNGs (RGB, ground truth, prediction, error) go to `visuals/`.
Depth Anything V2 weights are never downloaded automatically. The Small
metric checkpoints are Apache-2.0; Base and Large are CC-BY-NC-4.0.

Baseline already measured on this PC (CPU): the existing small refined model
(`train/depthModelCPU-refined-nyu.pt`, 4.47M params, 128×128) on the full
654-image NYU official test with raw metric depth reaches **AbsRel 0.363,
RMSE 1.027 m, δ1 0.453**. See `reports/v2-baseline-small-refined/`.

## Tests and pre-production validation

```bash
python3 -m unittest depthModelMax.v2.tests.test_cli -v       # the workstation tool; standard library only
python3 -m unittest depthModelMax.v2.tests.test_schedule -v  # schedule/resume arithmetic; standard library only
python3 -m unittest depthModelMax.v2.tests.test_dashboard -v # the watch dashboard (read-only); standard library only
python -m unittest depthModelMax.v2.tests.test_v2 -v         # model/data/losses on CPU, no downloads (needs the venv)
MAX_RUN_DIST_TESTS=1 python -m unittest depthModelMax.v2.tests.test_distributed -v   # workstation: 2-process runs
MAX_RUN_DIST_TESTS=1 python -m unittest depthModelMax.v2.tests.test_gpu_isolation -v # workstation: 2 idle GPUs
./scripts/max validate                                       # all of the above + the GPU validation suite
```

`test_cli` runs the real CLI against a fake trainer in temporary directories.
It covers the GPU refusals (missing torch, one GPU, busy GPU, old driver, CPU
build, replaced torch), detached launch, status, duplicate-launch refusal, stop
within seconds, resume, an incompatible resume, a failing trainer, a killed
supervisor, the protected `teacher_v2` (file hashes unchanged), fallback from
a truncated `latest.pt`, partial state files, export location, setup's pinning
order, and the data lock.

Unit tests cover downloads, NYU recovery, cache validation and holdouts, and,
for the query heads: dependence on q (finite non-zero dS/dlog q), extra queries
never changing other queries' responses, the similarity loss reaching the
distance encoder and decoder, the depth loss alone reaching them through the
curve fit (with and without the refiner), recovery of ideal curves over
0.05–300 m, finite values and gradients for degenerate responses and every σ,
chunking invariance, GT-independence of the recovery queries, the input-scale
fix, domain-balanced resumable sampling, `--init-from` reuse and extension
(the source file is only read), save/reload/export equality, and the CPU guard.

`validate_query.py` (writes `report.md`, `report.json`, `plots/`) runs ten checks
on real data with the real backbone: query dependence (including a
permuted-query-label test), gradient flow for similarity-only and depth-only
losses, ideal-curve reconstruction for 4–64 queries (soft and hard), numerical
stability inside bf16 autocast, overfitting 8 NYU + 8 DIODE (indoor/outdoor)
training crops with the `query`, `mixture`, and `direct` heads, learned-curve
and similarity-map plots for pixels at different depths, refined vs fit
boundary accuracy, train-step memory/throughput and inference latency split into
shared vs per-query cost with FLOPs, and `teacher_v2` initialization plus
reload equality. It also reports the direct-shortcut diagnostics described
above. **None of this has been run yet**; see the status note below.

## Status

The learned query architecture, differentiable recovery, losses, data fixes,
and initialization were written and statically checked (syntax, names) on a
machine without PyTorch. No test, training run, or measurement has been run
with this code yet, apart from `test_cli`. Run `./scripts/max validate` on the workstation
before production training. No claim of novelty or superiority over the direct
baseline is made; the ablation script exists to measure it.
