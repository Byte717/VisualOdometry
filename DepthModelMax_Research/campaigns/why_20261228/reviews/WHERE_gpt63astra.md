# Keep the 12-layer S. Test whether more rendered views improve shape.

## 1. Fix B: credible scale correction; adopt only if 8b passes

`scores/` has seeds 0–1, no still seed 2 or margin verdict. From the uncentred last weights, old → `--still 0.5`:
- Raw .21037 → .19034 (−9.52%; seeds −5.62%, −12.98%). ARKit .22981 → .21012; Hypersim .19093 → .17056.
- Shape .10642 → .10738 (+0.90%); camera-given raw .19518 → .19108. Absolute log size .14549 → .13716, but seed 0 worsens .13687 → .14089.
- Δraw −.0200, approximate 95% interval [−.0366, −.0041] from CSV scores to six decimals (200k paired bootstrap draws: average seeds per photo, resample 30 rooms and 5 scenes separately, weight splits equally).
- Raw improves in 20/30 rooms and 3/5 scenes; `ai_008_003` supplies 71% of the Hypersim gain (split interval [−.051, +.009]). This omits seed uncertainty; repeat with all three. Keep the bad ARKit label; excluding it still gives −9.5%.

`gate_still.py:decide` matches 8b: three-seed raw ≥5% lower, both splits lower, mean shape and known ≤2% worse, each seed's absolute pooled margin shift <.02. Otherwise retain the old recipe.
- **Averaging:** seed 2 can score up to about .2134 raw, .1132 shape and .2159 known under the aggregate limits. They hide regressions: seed 0 Hypersim shape +3.45%, known +4.92%.
- **Cancellation:** `margin_change` paints a 3 px grey frame on every third photo and averages signed shifts before taking magnitude. Check all dev interiors by split/seed: signed mean, mean absolute and p95 absolute shift, focal and field separately.
- **Mechanism:** vary frame width, side, colour and blur; test a sharpness-matched 1.3× crop (ideal Δlog focal +.262). Training focal offset +.049 → −.002 supports a shortcut, but B changes crop, focal, resampling and valid area together.
- **Pairing:** `data.Stream.__call__` preserves other NumPy draws; flips, colour jitter and blur remain. IDs match, code digests differ: verify batches, configs and uninterrupted checkpoints. Guard `gate_still.follow_up` against duplicate insertions on retry.
- **Readout:** keep EMA and training-only centring separate. B gains only 2.2% over centred old seeds 0–1; centring B hurts seed 0. If B passes, finish the queued B copy seeds 0–2 before comparing.

**DIODE warns of scale transfer failure:** raw .279 → .314, size .335 → .393, shape .0818 → .0821 (325 images, three scenes). If depths were already too small, removing +.051 log bias predicts roughly `1−(1−.279)exp(−.051)=.315`.
Verify signed errors and changes in guessed focal vs field by scene; narrow-lens metadata is suspect (`train.score` skips K). NYU improves .150 → .130, iBims slips .140 → .148; all three are diagnostic only.

## 2. Where the gap lies (B, seeds 0–1; ARKit / Hypersim)

- Raw .210/.171 vs released S .237/.142 hides opposite gaps. Shape .0910/.1238 vs .074/.056: **80% of the mean shortfall is Hypersim**. Even omitting B's worst scene there leaves .1056. Check archived evaluation settings, tokens and possible training overlap before inferring parity.
- Size .161/.113 vs S .206/.112; ours with K .163/.111. In `candidates._MetricMixin._log_z`, log focal adds a scalar, so changing K cannot repair relative shape. Split signed log size into known-K residual + log focal error; report bias, spread and covariance by distance, lens and seed.
- For size I rank close-up/scene coverage first, camera shortcuts on unfamiliar lenses second, head design last. Old signed errors correlate .85 across models; extra rooms cut plain-loss ARKit raw under 1 m .444 → .332. Frozen-feature head swaps gave inconsistent gains (`ANALYSIS.md`, `SIZE_opus.md`).

**Shape causes, in order:**
1. **Data volume, variety and label quality.** MoGe5 shape .1175 → .1086 with more rooms at fixed steps. Only 6,780 renders/113 scenes; 2/8 photos get fine patches and sharp edges. LiDAR gets global and level 4 in `shape_terms`.
   [MoGe-2 §4, Tables A.1–2](https://arxiv.org/html/2507.02546v1) reports 24 datasets/8.9M frames and 120k steps for full ViT-L. The [public config](https://github.com/microsoft/MoGe/blob/main/configs/train/v2.json) uses completed ARKit depth (B); locally it's C. Released S training details remain uncertain.
2. **Losses.** Adding MoGe terms cut all-data shape .1208 → .1086. Both implementations use `moge_s.STRIDE=2`: on a frontoparallel plane with equal pixel focals, level 64 spans radius 400/128=3.125 loss pixels, just 29 lattice sites.
   `losses.py:affine_invariant_local_loss` requires 32 and divides by all 4,096 requested patches. The finest term may barely train. Measure survival and gradients before blaming it.
3. **Steps.** 8k × 8 gives only 48k real and 16k rendered draws, about two passes. Stage 7b tests more exposure plus a stretched cosine schedule.
4. **Resolution.** Both use 1,200 tokens (420×560 encoder); upstream ranges to 3,600. More tokens may resolve boundaries, though the source is VGA.
5. **Augmentation.** Blur moved shape .1086 → .1060; B barely moves it. Much stronger evidence for scale effects.
6. **Encoder.** Released B/L improve further, but released S already does much better with the same backbone class. Keep our size advantage.
7. **Decoder.** The copy (35.1M weights/351 GFLOP vs 22.9M/89) gains just .0008 shape (stage 6 interval for ours minus copy −.002 to +.003). Most of the pre-blur pair's gap lay off edges.

## 3. Next 24–48 GPU hours, serial, after the existing 8b/7b queue

**Move the paused study back.** Disable auto-resume now; preserve all 47 jobs behind this block and its matched copy. The 18 h study tests looping/JEPA on quarter data, eight layers and the old border cue.
- Register first. Use fresh DINOv2-S, `remote.train_more`, `detail12_moge5_blur`, `--sources arkit,hypersim`, batch 8/micro 2, 6:2, default learning rates, last uncentred weights, `--still 0.5` only on 8b adoption. Change one factor per arm.
- Use 16k only if queued seeds 0–1 beat their 8k controls by ≥8% shape on **each** split (seed means) with mean raw no higher. Then add ours seed 2 and `moge_s_blur` seeds 0–2 at 16k, both readouts (~15.5 h). Else reuse matched 8k runs. **t = chosen steps / 8k.**
- Allow 2 h for checks above, 100-step timing/peak memory and logging patch survival before/after scale rejection and gradient norms in `variants_moge.shape_terms`. Add flags in `train.main`, record pools/shares in `data.Stream.manifest`; use new run IDs.
- `variants_twelve.soften` uses global Torch draws that differ across architectures. Record/replay blur per seed, step and batch slot for new pairs; save and restore CPU/CUDA RNG in `train.main`. Flag unmatched legacy blur.

| Order; paired seeds 0,1 vs chosen recipe unless specified | Proposed change | Est. hours |
|---|---|---:|
| 1. Increase rendered exposure | `data.py:Stream.__init__` set 4:4; tests dose and loss weighting at fixed image count | 2.6t |
| 2. If <25% of level-64 patches survive, test support threshold | Parameterize minimum in `losses.py:affine_invariant_local_loss`; pass 8 (=32/stride²) only via `moge_s.PATCHES['patch_64']`; keep loss weights fixed | 2.4t |
| 3. Separate scene variety from frame count; diagnostic, 8k | `data.Stream.__init__` hash-order 112 training scenes. Compare 56×60 vs 112×30 renders at 6:2, all ARKit; use complementary halves across seeds. Four runs | 4 |
| 4. Test resolution | `candidates.DetailDepth.forward` pass 1,728 to `_grid` (36×48), train and score at VGA; register subclass in `variants_moge.BUILDERS`. Measure GFLOP/latency | 3.2t |

- **Select:** among arms clearing the 7b bar against the same-length control, maximize the smaller of the two relative shape gains. Run only that leader's seed 2 (≤1.6t h); require the same bar over all three. On failure retain control.
- **If none clears the two-seed bar:** in `data.Stream.__init__/__call__` draw 3 ARKit with median valid depth <1 m, 3 other ARKit, 2 renders; seeds 0–2 (~3.2t h). Require mean raw and size each ≥5% lower, raw lower on both splits, mean shape and known within +2%.
- **Budget:** allow 17.4 h (8k) or 44.3 h (16k) through selection. Give the copy the winner's exact settings, seeds 0–2 (`MoGeS.num_tokens` also on `ReferenceFit`). At 8k add ~7–10.5 h, finishing by hour 28; at 16k reserve ~14–21 h first next block. Defer resolution first on overrun.
- **Verdict:** report three paired raw/size deltas, ranges and scene intervals as above. Use lower copy readout per seed; also show both fixed. Match requires the upper 95% bound on Δraw (ours minus copy) and each seed <+.011; beat requires upper <0. Stage 6 upper +.023 remains inconclusive. Keep confirmation sealed; no truth at inference.

## 4. Owner request
If 112×30 beats 56×60 by ≥3% Hypersim shape in both seeds, request approval for 112 more training scenes ×60 frames, excluding dev/confirmation buildings (6,720 frames, ~10.3 GB decoded VGA RGB+16-bit depth; quote transfer first).
I'd budget for 2–5% lower Hypersim shape (~.003–.006), discounting the earlier expansion because ARKit grew too. Otherwise request nothing. No paid compute or new weights.
