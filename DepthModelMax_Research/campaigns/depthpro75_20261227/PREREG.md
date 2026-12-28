# Which design is worth training at full scale?  Rules fixed on 2026-12-27, before the first training run

## Models (all start from the same public DINOv2 ViT-S/14 weights)
| name | design | parameters |
|---|---|---:|
| moge_s | MoGe-2, settings of its released ViT-S model (loads those weights strictly) | 35.10 M |
| depthpro_s | Depth Pro: three ViT-S, 35 views of 128 px, 512 px input | 67.66 M |
| depthpro_s_nofov | the same without the third (field-of-view) ViT: the owner's "75 % of the size" idea at small scale | 46.04 M |
| depthpro_s_one | the same with one shared ViT | 24.41 M |
| detail_depth, ray_range, tile_depth | smaller challengers on the first 8 blocks of ViT-S | 15.8-16.0 M |

## Same for every model
- Training photos at 640 x 480: ARKit iPad frames (LiDAR depth; 6,649 frames, 47 rooms' visits) and, if the fetch completes,
  40 Hypersim scenes (rendered, exact depth; 2,400 frames).  Batch 8 = 6 ARKit + 2 Hypersim.  2,000 steps = 16,000 photos.
- Same stream and augmentation (a pure function of seed and step).  AdamW, encoder 1e-5, new layers 2e-4, warm-up 200 steps,
  cosine to 0.1.  Seed 0 first.  No per-model tuning in this first pass.
- Each model keeps its own loss: what is compared is design plus recipe.

## Known departures from the originals (they could hurt the copy that has them)
- moge_s: MoGe's exact alignment solver is unusable on this GPU (76 s per photo, then out of memory); an iterative stand-in
  matches its objective within 1 % on test problems.  Losses computed at 240 x 320.  One random draw runs on the CPU.
- depthpro_s*: Apple publishes no training code, so the losses are a reconstruction; 512 px input and 8 x 8 tokens per crop
  (release: 1536 px, 24 x 24).

## Scores and choice
- **Ranking: mean of raw metric AbsRel, camera unknown (U), over the two development sets** (ARKit dev, 300 frames from 30
  other visits; Hypersim dev, 300 frames from 5 scenes never trained on).  Without Hypersim: ARKit dev alone.
- NYUv2, iBims-1 and DIODE-indoor are reported next to the released MoGe-2 (ViT-S, ViT-B, ViT-L) and Depth Pro.  They are
  exposed benchmarks: they never rank or choose.  The ARKit laser test is read once, at the end, for the finalists.
- A smaller challenger is worth funding if it is within 2 % (relative) of the better of moge_s / depthpro_s with at least
  25 % fewer parameters, or 5 % better than both.  Otherwise the better copy's design is.
- Before deciding, the leaders (and any model within 5 % of the best) are repeated with seeds 1 and 2.
- Small-encoder results may not keep their order at ViT-L with far more data: this is a screen, not proof.

## Addition, 2026-12-28 00:45, before any trained model was scored
Every table also gives the per-photo MEDIAN AbsRel beside the mean.  Reason: the released Depth Pro's mean on ARKit dev
(2112) is set by pixels it places at its 10,000 m ceiling.  The ranking rule above (mean raw AbsRel) is unchanged.

## Second pass, added 2026-12-28 02:30, after seeing only the first model (depthpro_s__s0)
2,000 steps do not let a design settle: that run's loss was still falling steeply at the end, and it scores mean AbsRel
.25 (ARKit) and .37 (rendered) on 150 of its own TRAINING frames each.  Not a build fault: the same code fits 8 photos from
.95 to .07 in 400 steps.  So all seven designs get a second run of 8,000 steps (64,000 photos, about 7 passes), names
<model>__long, manifests/jobs_long.json, everything else unchanged.  The ranking rule applies to the second pass; the first
is reported as a short-budget screen.  No other setting is tuned.

## Correction, 2026-12-28: moge_s__s0 is void
The first MoGe copy collapsed (every depth near zero, AbsRel 1.000 everywhere): my stand-in alignment solver was detached,
so the point losses pushed the map's size each step until it reached 1e-23 and underflowed.  Fixed in fast_align.py (the
last step carries gradients; tests added that the old code fails).  Its record stays in experiments/moge_s__s0.  Replaced
by moge_s__s0b (same settings), first in the second queue; moge_s__long uses the fixed code.  Only the MoGe copy uses this
solver: the other six models are unaffected.

## Amendment 2026-12-28 16:18 (before any 8,000-step result exists on either machine)
The 8,000-step pass is also run on the RTX 4080: the same seven runs, code, data (same manifest hash), settings and
seed 0, recorded in `rtx4080/`.  That set has all seven on one machine and should finish first, so it is the one that
ranks.  The Mac's runs continue and are reported beside it as a repeat: the gap between machines at the same seed shows
how small a difference is noise.  Numbers from the two machines are never mixed in one ranking.
