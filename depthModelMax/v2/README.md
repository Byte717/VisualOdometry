# DepthModelMax V2

A pretrained-backbone metric-depth **teacher**, kept separate from the original
206M-parameter `depthModelMax` (which is unchanged and still usable as a
baseline). V2 is meant to be distilled into a small student later. For now it
is optimized for depth accuracy.

```text
RGB ──> DINOv2 (timm, pretrained, run ONCE per image)
     ──> 4 intermediate layers + class-token readout
     ──> DPT-style reassemble + fusion decoder (strides 4/8/16/32 of the patch grid)
     ──> half-res head (+ RGB skip) ──> depth representation
          • direct: one log-depth per pixel
          • bins:   K = 64 log-spaced candidates z_j with per-pixel weights w_j
     ──> full-res RGB-guided residual refiner (zero-initialised, bounded)
     ──> metric depth in meters (0.05–300 m)
```

Distance queries never re-run the transformer. Responses are computed from the
depth representation with vectorized tensor ops:

* direct head: `S(q) = min(q/ẑ, ẑ/q) = exp(-|log q − log ẑ|)`
* bins head: `S(q) = Σ_j w_j · min(q/z_j, z_j/q)`, with depth
  `exp(Σ_j w_j log z_j)` (differentiable, always inside the bin range). The
  refiner's residual shifts every `z_j` by the same factor, so the responses
  and the refined depth stay consistent.

`w_j` are mixture weights. They are **not** calibrated probabilities and have
not been tested for calibration.

The original ratio-curve fit (`depthModelMax.endpoints.probabilitiesToDepth`)
remains available as an alternative decoder: `evaluate.py --decode ratio_fit`.

| Backbone | timm id | total params | backbone | new layers |
|---|---|---:|---:|---:|
| small (tests) | `vit_small_patch14_dinov2.lvd142m` | 27.2M | 22.1M | 5.2M |
| large | `vit_large_patch14_dinov2.lvd142m` | 328.2M | 304.4M | 23.9M |
| giant | `vit_giant_patch14_dinov2.lvd142m` | 1,189.7M | 1,136.5M | 53.3M |

These counts were measured on CPU. DINOv2 weights are Apache-2.0.

## Ablations (`--ablation`)

| name | head | losses |
|---|---|---|
| `direct` (default teacher) | direct | L1(log) + SILog + gradient matching + coarse L1(log) |
| `direct_ratio` | direct | the above + ratio-response MSE (weight 0.5) |
| `bins_ratio` | bins (K=64) | the above + ratio MSE + bin cross-entropy (weight 0.1) |

The stable `direct` head is the default teacher. The ratio variants use the
same backbone, decoder, and refiner, so they compare directly. Run them as
separate runs, for example with `RUN=ablate_bins ... --ablation bins_ratio --hours 6`.

The losses are in [`losses.py`](losses.py). Every term is masked by valid ground truth and
returns a finite value for empty masks:

* `l1log`: direct metric supervision, `|log ẑ − log z|`.
* `silog`: per image, `sqrt(E[d²] − 0.85·E[d]²)`.
* `grad`: multi-scale log-depth gradient matching, applied only where both neighbours are valid. This is what keeps depth edges sharp.
* `ratio`: MSE between `S(q)` and `min(q/z, z/q)` on 2,048 sampled pixels × 16 queries. Half the queries are real depths from the image; half are log-uniform over the dataset range.
* `dist` (bins only): soft cross-entropy toward a Gaussian over log-bins.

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
free space on the filesystem. NAS free space is not your quota, so
`setup_max.sh` also prints the output of `quota -s`.

Training images are cached with the short side at 384 px (aspect ratio
preserved) and randomly cropped to 336×448. Flips and colour jitter are also
used. There is no random rescaling, because rescaling would change apparent
metric scale. Evaluation splits are stored at native resolution.

Sampling weights are set per dataset (`--datasets nyu:1,diode:1,hypersim:1,vkitti2:0.5`),
so NYU's 795 images are drawn about as often as a 25k-image dataset. A dataset
whose cache is not ready is skipped, so training can start on NYU alone.

## Training stages

`depthModelMax.v2.train` runs under `torchrun`:

0. Checks the environment, GPUs, and BF16 support, downloads the backbone weights on rank 0 only, and validates the dataset caches.
1. Smoke test: forward, backward, and optimizer steps at **lr = 0** in both modes. These check that losses and gradients are finite and measure step time and peak VRAM. The measured step times set the schedule: `stage2_steps` and `stage3_steps` fill `--hours` (default 40), with 8% reserved for validation and checkpoints.
2. Decoder and refiner train with the backbone frozen (`--stage2-frac`, default 12% of the budget). The backbone runs without autograd during this stage.
3. The last `--unfreeze-blocks` backbone blocks fine-tune (default `-1`, all blocks) at `--lr-backbone 1e-5`, while new layers use `--lr 2e-4`. Both use warmup followed by cosine decay.
4. Training stops. `--final-eval` then evaluates `best_infer.pt` on the official held-out splits.

Validation runs about every 30 minutes on scene-disjoint held-out training
data. The model is selected on the **mean metric AbsRel across datasets**,
never on ratio MSE. Official eval splits are refused by the training loader.

Checkpoints are written to `RUN/checkpoints/`:

* `latest.pt` and `latest.prev.pt`: full resumable state. This covers model, optimizer, stage and step, sampler epoch and offset, elapsed time, schedule, RNG state, arguments, model/loss configuration, backbone ID with its Hugging Face snapshot hash, and history.
* `best_infer.pt`: weights and configuration only.

Saves are atomic (temporary file, `fsync`, then `os.replace`). A new run never
overwrites an existing `latest.pt`.

DDP is the default; each 3090 holds a full replica (the two cards are not a
48 GB pool). `--fsdp` switches to FSDP2 (`fully_shard` per backbone block +
root, BF16 params / FP32 reduce) for configurations whose full training state
will not fit on one card, e.g. Giant with all blocks trainable. The FSDP path
has **not** been run on GPUs yet; profile it before relying on it.
`--grad-ckpt` enables activation checkpointing; attention uses PyTorch SDPA
(flash attention under BF16).

## Choosing the backbone

Run `scripts/profile_max.sh` on the idle workstation. It tries Giant with 8,
16, or all blocks trainable, and Large with all or 12 blocks trainable, at
several batch sizes, each in its own subprocess on one GPU. For each it
records trainable parameters, peak VRAM, forward/backward and optimizer times,
and images per second. It then picks the largest backbone that fits under
22.5 GiB and still sees at least 1.5M images in the budget. Giant therefore
wins only if it trains fast enough to make real progress. The result is
written to `recommended.json`, which `train_max.sh` picks up automatically.
Pass `--two-gpu` to re-measure the winner under 2-GPU DDP.

**Expected outcome (estimate, not measured):** full-fine-tuned Large, batch
4–8 per GPU with checkpointing. Giant is likely to fit only with 8–16 blocks
unfrozen, at roughly a quarter of the throughput.

## Remote workflow

The steps below run on the workstation. Replace `<ssh-host-alias>` with the
`Host` entry from your `~/.ssh/config` (none is configured on this PC).

```bash
ssh <ssh-host-alias>
git clone <your repo> ~/VisualOdometry && cd ~/VisualOdometry   # or rsync the checkout
scripts/setup_max.sh                          # private venv + privacy/quota/linger checks
scripts/prepare_max_data.sh                   # NYU + DIODE val (~3.2 GB)
scripts/prepare_max_data.sh --datasets diode --diode-train --max-download-gb 90   # optional, after checking quota
scripts/prepare_max_data.sh --datasets hypersim --hypersim-scenes 40               # optional, ~6 GB
nvidia-smi                                    # make sure both GPUs are idle
scripts/profile_max.sh --two-gpu              # writes ~/vo_max/runs/profile/recommended.json
RUN=teacher_v2 scripts/launch_max.sh --hours 40 --final-eval
```

After launching, press **Ctrl-b d** to detach from tmux, or close the
terminal. Training keeps running inside tmux after you log out. If
`setup_max.sh` reports `KillUserProcesses=yes` with `Linger=no`, ask an
administrator about lingering before you log out.

```bash
RUN=teacher_v2 scripts/status_max.sh          # process, step, losses, validation, checkpoints, GPUs
tmux attach -t vomax-teacher_v2               # live log (Ctrl-b d to leave)
RUN=teacher_v2 scripts/stop_max.sh            # STOP file -> save -> clean exit (only this run)
RUN=teacher_v2 scripts/resume_max.sh          # exact resume from latest valid checkpoint
RUN=teacher_v2 scripts/export_max.sh          # fp16 portable checkpoint + sha256
```

To download the exported weights, run this on your Mac or PC:

```bash
rsync -avP <ssh-host-alias>:'~/vo_max/runs/teacher_v2/export/' ./depthmax_v2/
```

To use the weights locally:

```python
from depthModelMax.v2.model import load_inference
model = load_inference('depthmax_v2_....pt', device='mps')  # 'cuda' or 'cpu'
depth_m = model.predict(rgb01)  # (B,3,H,W) in [0,1] -> (B,H,W) meters
```

All scripts resolve the repository from their own location. Paths come from
environment variables: `MAX_HOME` (default `~/vo_max`), `MAX_DATA`,
`MAX_RUNS`, `MAX_VENV`, `RUN`, `MAX_GPUS`, and `HF_HOME`. Scripts use
`umask 077` and create directories with mode 700. A `flock`, a tmux-session
check, and a `pgrep -u $USER` check on the run directory prevent duplicate
launches. Logs are kept in `RUN/logs/`. No script uses sudo or stores
tokens, and nothing is pushed anywhere.

## Evaluation

```bash
python -m depthModelMax.v2.evaluate --checkpoint RUN/checkpoints/best_infer.pt --out RUN/eval
python -m depthModelMax.v2.evaluate --checkpoint ... --decode ratio_fit --out RUN/eval   # ratio-curve baseline decoder
python -m depthModelMax.v2.evaluate --baseline small-refined --out reports/v2-baseline-small-refined
python -m depthModelMax.v2.evaluate --baseline da2-metric --da2-weights depth_anything_v2_metric_hypersim_vits.pth --da2-max-depth 20 --out ...
```

Each split is reported separately: NYU test, DIODE indoor, and Hypersim test
are indoor; DIODE outdoor and VKITTI2 are outdoor. The report has three
blocks:

* **Raw metric**: AbsRel, SqRel, RMSE, MAE, log RMSE, SILog, and δ1/δ2/δ3, averaged per image. NYU uses the Eigen crop.
* **Boundary**: AbsRel and RMSE within 2 px of ground-truth depth edges, plus edge precision, recall, and F1.
* **Scale-aligned**: per-image median scaling. This block is kept separate and is not metric depth.

The report also includes parameters, median latency, and peak inference VRAM.
Four-panel PNGs (RGB, ground truth, prediction, error) go to `visuals/`.
Depth Anything V2 weights are never downloaded automatically. The Small
metric checkpoints are Apache-2.0; Base and Large are CC-BY-NC-4.0.

Baseline already measured on this PC (CPU): the existing small refined model
(`train/depthModelCPU-refined-nyu.pt`, 4.47M params, 128×128) on the full
654-image NYU official test with raw metric depth reaches **AbsRel 0.363,
RMSE 1.027 m, δ1 0.453**. See `reports/v2-baseline-small-refined/`.

## Tests

```bash
python -m unittest depthModelMax.v2.tests.test_v2 -v
```

The tests run on CPU with no downloads. They cover:

* Range-resume and restart against a local HTTP server, plus rejection on MD5 mismatch.
* NYU recovery from another trainer's archive: units, aspect ratio, and invalid masks preserved; truncated caches detected and regenerated; caches without `COMPLETE` rejected; corrupt ZIPs rejected; the official test split kept out of training.
* Finite gradients from every active loss in all three ablations, empty masks, and extreme depths.
* The ratio-response definition, output range and shapes, the full-state round trip (model, optimizer, RNG), export and reload, and resumable sampling.
