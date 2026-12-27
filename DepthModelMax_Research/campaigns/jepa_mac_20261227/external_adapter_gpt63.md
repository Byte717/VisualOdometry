# DINOv2-B vs V-JEPA 2.1 B for single-photo metric depth

**Primary question:** which pretrained B encoder gives lower raw-metre AbsRel
after 3,000 supervised updates with a common, calibrated input to the decoder
and the same tuning budget? Also report the direct swap under the existing
recipe. Keep this a separate exploratory round under `PREREG.md`; freeze the
code, manifests, rows, seeds and decision rule before scoring. Leave the
original DINOv2-S screen and its test allocation intact.

## What the decoder should see

The measured 81–93% shared component, 0.3–0.6 vs 1.6–2.0 channel spread and
0.93 vs 0.08 cross-photo mean cosine suggest two problems: a large common
offset and weak spatial contrast. Neither measures depth information. The
first 1×1 projections can spend much of their range on an almost constant
map. Tokenwise LayerNorm operates across channels and can leave this intact.
Multiplying the learning rate by a spread ratio also leaves the offset intact;
AdamW, clipping and nonlinearities make that ratio a poor update rule.

Keep the native tap outputs. DINO uses its final LayerNorm at all four depths;
V-JEPA uses `norms_block` at each depth. Treat only its last norm as pretrained
with a learned affine per the observation. This is distinct from freezing:
`VJEPAEncoder` freezes video-only parameters, and `Arm.trainable()` includes
all other eligible parameters, including the intermediate norms.

Use `Adapter(enc, "balanced")` on **both**, independently at each tap and
channel. For image `b`, patch `p`, and native output `x`, use population moments:

```text
m[b]   = mean_p x[b,p]                   r[b,p] = x[b,p] - m[b]
mu     = mean_b m[b]                     (calibration photos only)
s_loc  = max(0.05, sqrt(mean_b mean_p r[b,p]^2))
s_img  = max(0.05, sqrt(mean_b (m[b] - mu)^2))
y[b,p] = (r[b,p] / s_loc + (m[b] - mu) / s_img) / sqrt(2)
```

Fit once in eval mode without gradients on all 1,838 `train_scarce` images,
once each in manifest order, deterministic trainer resize and ImageNet
normalisation, no labels, augmentation, pairs or held-out photos. Use the
initial pretrained weights; reuse the corresponding frozen statistics across
seeds and rates. Never update them during training, evaluation or resume.
There is no batch dependence at inference. The floor caps inverse scales at
20 to limit noise from nearly constant channels. Log how often it binds.

The branches are orthogonal over patches. Each contributes about half the
initial mean square where the floor is inactive. A fixed offset disappears;
scene-specific means, absolute contrast and spatial layout survive. In fact
`mean_p y` recovers the scaled global term and subtracting it recovers the
scaled residual, so the fixed transform is invertible. This also cancels
positive channelwise affine rescalings at initialisation up to the floor.
It cannot restore missing spatial information or remove all correlations.
Statistics can drift as the encoder learns.

`Decoder` consumes only `layers`. Broadcast the global term there so room
size and other scale cues remain available. Keep `cls` native (DINO class
token; V-JEPA mean of the **original** last tap). No extra decoder inputs,
learned adapter parameters, running averages or position-specific subtraction.

## Matched protocol

* `dinov2-base` and `vjepa21-base` (official distilled EMA weights, still-image
  path). Same 210×280 source, crops, masks for valid depth, ordering and
  augmentation. DINO uses /14; V-JEPA internally interpolates to 240×320 for
  /16 with one frame. Both give 15×20×768 at blocks 3, 6, 9, 12. Respect the
  returned grid and trainer `patch=14`. This matches source information and
  token count; record the unavoidable tokenizer and interpolation difference.
* Same `plain`/`DenseDepth`, protocol U, no K or auxiliary losses, 64-channel
  decoder, zero head weights and bias 0.7, log L1 + 0.5 multiscale gradient
  loss, same depth limits and evaluation. Use identical initial decoder/head
  tensors within a seed: reseed immediately **after** encoder construction and
  calibration, before constructing the arm. The two constructors can consume
  different numbers of random draws. Pair sampler order and step RNG across
  runs. Use fresh weights and optimizer for every row.
* Batch 16, 3,000 steps each, same device and precision. AdamW, decay 0.05,
  joint gradient clip 1.0, linear 200-step warmup then cosine to 10% via
  `lr_factor`. Peak rates below are (encoder, decoder **including head**).
  All trainable native norms use the encoder rate. The adapter has no LR.
  In frozen rows disable gradients on the entire backbone and keep it in
  eval mode even after `arm.train()`; train the same nonlinear decoder.

## Runs and selection

Run every row for both encoders with seed 0. Read the fixed-rate anchors first
in the report, even if tuning changes the ranking.

| Mode | Encoder peak LR | Decoder peak LR | Purpose |
|---|---|---|---|
| `raw`, `balanced` | 1e-5 | 2e-4 | Native swap and effect of conditioning at current rates |
| `raw`, `balanced` | 3e-6, 1e-5, 3e-5 | 1e-4, 2e-4, 4e-4 | Full Cartesian grid, includes anchors |
| `raw`, `balanced` | frozen | 1e-4, 2e-4, 4e-4 | Readout of fixed representations |
| `local`, `image` | 1e-5 | 2e-4 | Global cue and calibration controls |

`local` returns `r/s_loc`, keeping nominal total RMS near one while removing
the global path. `image` uses each photo's spatial RMS per channel for `r`
and divides its uncentred `m` by its RMS across channels, with the same floor
and `1/sqrt(2)` mix. This cheap alternative leaves shared directions and
loses some magnitude cues. Its contrast with `balanced` changes several
things together. All controls are symmetric. The full screen costs 52 runs
including 12 frozen ones, counting anchors once. If resources only permit the
four anchors, report only the fixed-recipe comparison.

For each encoder and mode separately, pick the lowest **final** dev AbsRel
(mean over visits, metres, no scale/shift alignment) within each grid, keeping
frozen and fine-tuned results separate. Break exact ties by proximity in
log LR to the anchor, then smaller encoder and decoder rates in order. Publish
the full grid, including failures and non-finites. A failed cell cannot win;
if a whole required grid fails, report instability and no head-to-head verdict.
Flag boundary optima. Show both encoders at each other's selected rates too.
No choices from intermediate scores, NYUv2, iBims-1 or test. Full-label and
camera-aware experiments would need separate tables.

Let `D` and `V` be visit-mean errors. Define `gap = D - V` (positive favours
V-JEPA). Only the **balanced, fine-tuned, equal-search** comparison can
nominate a winner. If `abs(gap) >= 0.005` on seed 0, lock the direction and
rates. Repeat both finalists and the fixed anchors, selected raw and frozen
controls and two ablations with fresh paired seeds 1, 2, 3, deduplicating
rows. Require mean gain in the locked direction ≥0.005 and positive gain on
at least two seeds; no replacing failed confirmations or reversing direction.
Otherwise stop at dev. Treat all secondary contrasts as descriptive.

Only if this comparison is included in the locked test plan, score the
finalists once with the other locked checkpoints. Average paired error gains
over confirmation seeds within each visit; bootstrap whole visits in pairs
(10,000 draws, seed 0, percentile 95% interval). Claim a test advantage only
if the lower bound in the locked direction exceeds zero. Show individual seed
effects too; this interval describes visit uncertainty conditional on those
seeds. If test is already spent, keep the conclusion dev-only.

## Diagnostics and interpretation

On a fixed training subset at initialisation and steps 200 and 3,000, log
per-tap within-photo RMS, across-photo spread and cosine of patch means,
and decoder projection RMS before/after conditioning. Check gradient norms
before clipping, clip frequency and relative parameter updates by group.
The zero-initialised head blocks the first supervised gradient upstream;
check subsequent steps. Record train loss, per-visit dev errors, signed
log-depth bias, trainable counts, seconds/step and MPS memory. These explain
failures and cost; none select a checkpoint.

* At identical rates, report `gap_balanced - gap_raw`, plus each model's
  absolute change. If V-JEPA improves more and closes a raw deficit while DINO
  holds steady, conditioning plausibly handicapped the native swap. A tie
  caused by hurting DINO gives no such evidence. If raw tuning alone closes
  the gap, the original rate choice was sufficient to explain the ranking.
* A `local` penalty suggests useful image-level context. Better frozen results
  indicate easier readout with this decoder. A reversal after fine-tuning
  points to adaptation within the budget. A reversal across rates or modes
  makes the ranking recipe-dependent.
* A confirmed advantage supports that checkpoint and training procedure for
  scarce-label indoor metric depth at this budget. A small, inconsistent or
  uncertain gap is inconclusive; equivalence would require a prespecified
  margin and an interval inside it. Neither result isolates the pretraining
  objective, video versus still data, or the value of poses.

## Wiring and checks

In a separate experiment driver, wrap before constructing the arm:

```python
enc = Adapter(make_encoder(name), mode).to(dev)
if mode in ("balanced", "local"):  # fresh run; on resume load the arm state instead
    enc.calibrate(batch["image"].to(dev) for batch in calibration_batches)
if frozen:
    enc.requires_grad_(False).eval()
torch.manual_seed(config.SEED + seed)
arm = DenseDepth(enc).to(dev)
```

Use `arm.trainable()` with the row's rates in place of `train.py`'s constants;
restore `enc.eval()` after every return to training in frozen runs. Add mode,
freeze flag, both rates, calibration manifest and weight digests to run names
or IDs **and** spec/resume checks. Rebuild the same wrapper for loading.
The supplied trainer does not expose these settings via CLI.

Before launching, check raw parity, four `(B,300,768)` outputs, native `cls`
and `grid`, single vs batched eval, finite constant/one-patch cases, balanced
reconstruction, checkpoint round-trip and gradients through all four taps.
`patch_mask` passes through unchanged, including V-JEPA's unsupported-mask
error. No masked or pose-pair arm participates in this comparison.
