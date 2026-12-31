# Why our model trails the MoGe-2 copy, and what to do about it

Labels: [M] measured from the supplied CSVs (scripts an1-an4.py here); [E] estimate from a model of the errors; [L] literature;
[H] my hypothesis.  All development photos, camera unknown, raw unless said, one seed per run.  "Shape" = AbsRel after the
per-photo median scale (a diagnostic).  "Size error" = |median log(pred/true)|.
[E] works like this: only per-photo summaries are available, so I treat each photo's log error as its size error plus Laplace
noise matched to its shape error.  It tracks the true per-photo raw error (r 0.98-0.996) but reads 1-6 % high (base .277 against
the real .269, MoGe copy .233 against .227).  Use its differences, not its levels.

## 1. Diagnosis

**There are two separate problems, and the gap to MoGe is not the same thing as our total error.**

*What the gap is made of* [E]: give ours MoGe's shape and dev goes .277 -> .248; give ours MoGe's size, .277 -> .264; both, .233.
So about two thirds of the raw gap is shape and one third size.  By set: ARKit is more size than shape, Hypersim all shape.

*Shape: the loss or the decoder's width, not encoder depth* [M for the numbers, H for the cause]
- All seven non-MoGe runs have nearly the same shape error: ARKit .126-.135, Hypersim .178-.202.  MoGe: .092 / .133.
- Three of the seven are the Depth Pro copies (none better than our base).  Their sizes (24-68 M) imply full ViT-S encoders, but
  their code was not supplied, so I did not verify it.  If so, four more blocks are not what is missing.
- `ray_range` already has MoGe's `ConvStack` neck with pixel coordinates at every level and an RGB skip (candidates.py:264-279),
  at width 128-32 and under our loss.  Shape .130 / .188: no gain.  So "a pyramid" by itself is not what is missing either.
- Two things separate MoGe from all of our own designs: a loss that ignores size, and a far bigger decoder (about 13 M parameters
  outside the encoder, three heads included, against 0.9 M in detail_depth).  Finished runs cannot tell these apart;
  `reference_simple` can, and is the most informative of the seven.

*A concrete weakness in our loss* [mechanism follows from the code; its size in training is H]
- candidates.py:200-203: both pixel terms are close to L1 on log(pred) - log(true), size included.  When a photo's size is wrong by
  more than its shape error, nearly every pixel's gradient has the same sign.  The field is centred (line 174), so a same-sign
  gradient cancels for the shape.  Photos with a wrong size therefore teach little shape.
- At dev-level errors the surviving shape gradient would average 56 % of the size-aligned one on ARKit, 80 % on Hypersim [E].
  Training-photo errors are smaller, so the real loss is smaller; how much is unknown (I had no training logs).
- The only size-free term, `edge`, is masked to rendered photos (lines 204-205).  Six of every eight photos (ARKit) get none.
- [L] MoGe-2 Table 4 (ViT-B, 10 datasets), affine-aligned depth error: entangled SI-log 7.97, entangled shift-invariant 6.75,
  decoupled CLS scale head 6.53.  MoGe-1's ablation: affine- instead of scale-invariant loss 6.73 -> 6.29; local loss 6.30 -> 6.20.
  Right direction, but at most about 20 %, and our gap is 41 % (.130/.092).  I expect the loss to explain part, not all.

*Size: limited mainly by information and data, for every design* [M]
- Size errors of all eight runs share one component: 87 % of the variance on ARKit, 80 % on Hypersim.  Correlation among our own
  four designs is .89-.97.  Redesigning the network has barely moved it.
- About 55-60 % of its variance is between photos of the same room, not between rooms.
- 47 ARKit scenes supply 75 % of every batch, each photo seen about 7 times.  [H] Too few rooms to learn object sizes.

**Where I disagree with ANALYSIS.md**
1. "Both pull towards a typical distance" (slopes -.33 / -.23) is not a defect.  Any uncertain estimator shows it.  The test is
   true size regressed on predicted size: slope .98 ours and .90 MoGe on ARKit, 1.14 and .94 on Hypersim.  Near 1 means calibrated.
   Stretching predictions would hurt; only better evidence helps.  (Mild exception: ours is a little compressed on Hypersim.)
2. "The gap is mostly shape": true on the average of the two sets, not on ARKit (see above).
3. The raw gap on Hypersim is not established: scene bootstrap 95 % interval [-.008, +.072], and MoGe is worse on 2 of 5 scenes.
   The shape gap is solid: better in every scene of both sets (ARKit [.033, .044], Hypersim [.032, .069]).
4. "The camera guess is not the problem" holds for ours, but the copy is handicapped: it is trained on off-centre crops
   (data.py:60) while its readout assumes a centred camera (moge_s.py:146-149).  Its ARKit size error correlates .42 with its focal
   error.  A repaired copy might score better than .227, so the bar may be higher than it looks.  Effect size unknown.
5. ARKit raw error is lopsided: .403 when we guess too large, .205 when too small.  The nearest third of photos (median < 1.04 m)
   scores .484 against MoGe's .387; the other two thirds .23 / .22 against .21 / .19.  Ten percent of photos carry 94 % of the raw gap.

**The screen can reject a good fix.**  Shape alone must improve about 12 % to move raw dev by 5 % [E: x.90 -> .266, x.85 -> .260,
from .277].  Four of the seven runs target shape.  Judge them on shape too, or real gains will be filed as "not distinguished".

## 2. Fixes, ranked

**F1. Train on many more rooms** (size; the largest ceiling)
- Change: data.py:19 `SOURCES` accepts a list of roots; add the 396 new ARKit scenes and the new Hypersim scenes when finished.
  In `Stream.__call__` (line 103) draw a scene first, then a photo.  Same steps and batch mix.
- Evidence: shared size error above.  Ceiling [E]: size error x.75 gives .234 with our shape, .201 with MoGe's shape.  Whether more
  rooms buy x.75 is unknown; I found no paper that isolates rooms against photos per room.
- Experiment: detail_depth on (a) old data [done], (b) 6,649 ARKit photos drawn evenly from old + new scenes, (c) all photos.
  (b) against (a) isolates room count.  Hypersim unchanged in both.  Then moge_s on the winner, since the bar will move too.
- Refuted if ARKit size error (.235) falls less than 10 % in (b) and (c).  Time: 2 x 23 min, then 2 h.  Risk: low; 8,000 steps may
  be too few for 26,000 photos, so repeat at 16,000 before rejecting.

**F2. Separate shape and size supervision completely** (shape)
- Change: queue the existing `DetailSplit` (variants_loss.py:190): it drops both metric pixel terms and trains the scene output only
  on a detached, aligned size target.  `detail_patches`, now running, ADDS size-free terms but keeps the entangled ones.
- Then one repair: `_align` (lines 54-77) fits size by matching RMS spread, which LiDAR outliers can pull.  Replace it by the
  reweighted L1 fit in fast_align.py, keeping gradients through the last step as that file explains.
- Evidence: the cancelling gradient; seven designs stuck at one shape error; MoGe-2 Table 4 [L].
- Experiment: detail_split against detail_patches and detail_depth, 23-30 min.  Refuted if shape is not 5 % better than
  detail_patches on both sets, or size error is over 5 % worse.  Risk: medium; size loses the dense signal and may get worse.

**F3. Spend parameters on a wide, low-resolution decoder** (shape; run only if reference_simple stays near the copy)
- Change: new class beside `DetailPyramid`: keep each encoder tap at 384 channels and sum them (ours squeezes 1,536 to 128, then 64:
  candidates.py:222-225); two residual blocks at 30x40 and two at 60x80, widths 384 / 256, then our cheap convex upsampler.
  One output head.  Roughly 6-8 M added, total 21-23 M with 8 blocks, against 35 M.
- Evidence: 0.9 M against about 13 M decoder parameters; ray_range shows a narrow pyramid does not help.  Width itself is untested.
- Experiment: against detail_depth with the better loss of F2.  Refuted if shape improves less than 8 %.  About 35-45 min (guess).
  Risk: medium; 256 channels at 60x80 is the main cost.

**F4. Stop unlabelled border pixels from setting the size** (a handicap in our code)
- candidates.py:174 subtracts the mean over the WHOLE canvas.  Half of training photos are zoomed below 1 and carry a grey border,
  19 % of the canvas on average [computed from data.py:48].  It has no labels, so the network's arbitrary output there shifts the
  size of every labelled pixel, and the scene head must compensate.  No border exists at test time.  Our other designs inherit
  this; the MoGe copy does not, because its size target comes from aligned labelled pixels.
- Experiment: detail_depth with the existing flag `--zoom-min 1.0`; no code, 23 min.  It also removes zoom-out augmentation and a
  focal cue, so if it changes anything follow with the clean version: pass the photo-area mask to `_field` and average inside it.
- Refuted if size error changes by less than 5 % on both sets.  Expected gain small (0-3 % raw).  Risk: low.

**F5. Predict a distribution over size, then output the value with the lowest expected error** (size, near photos)
- Change: replace the first scene output by about 48 bins over log size (cross-entropy on the aligned size target of F2); at
  inference choose s minimising sum_i p_i |s / t_i - 1|.  This is a true probability distribution, not a compatibility score.
- Evidence: overshoot costs about twice undershoot on ARKit, and a log loss does not know that.  Simulated with a correction by
  predicted size, fitted on other scenes [E]: ours .277 -> .269 (ARKit .324 -> .302, Hypersim .231 -> .237); MoGe .233 -> .239.
- So expect about 3 %, not a breakthrough, and part of it is fitting the metric rather than seeing better: report size error and
  delta1 beside it.  Experiment: against F2's winner, 25 min.  Refuted if raw gains under 3 % or size error worsens.  Risk: medium.

**F6. Make the decisions reliable** (free; do it before reading the seven results)
- Report shape and size error beside raw dev, with a scene-paired bootstrap.  Suggested reading: a shape fix passes at 8 % better
  shape on both sets with raw not worse.  Register it as an amendment now, before results.
- Evidence [M]: scene-paired standard error of the dev raw difference is .004-.007 between our similar designs and .014 against
  MoGe; for shape .002-.005.  Shape is the sharper instrument.  Seed-to-seed noise is unknown: no design has two seeds here.
- Hypersim dev has 5 scenes.  Hold out 15-20 of the new Hypersim scenes as extra development scenes before training on the rest.

Combined target [E]: shape x.85 and size x.75 gives .215 on the model's scale, against .233 for the copy, at about 16-23 M
parameters.  Neither factor has been demonstrated.  With the same new data the copy improves too, so shape must also be closed.

## 3. Predictions (written without seeing any result)

"Beats" = raw dev at least 5 % better than its control.

| run | control | beats by 5 %? | expected dev | confidence, and what I expect underneath |
|---|---|---|---:|---|
| detail12 | detail_depth .269 | no | .262 | 75 %; size slightly better, shape within 4 % |
| detail_pyramid | detail12 | no | .258 | 75 %; shape 3-6 % better (ray_range is the precedent) |
| detail_patches | detail_depth .269 | no, narrowly | .257 | 55 %; shape 10-13 % better, so a real gain the raw screen may miss |
| detail12_affine | detail12 | no | .254 | 65 %; shape 6-9 % better |
| reference_fit | moge_s .227 (same weights) | no | .229 | 85 %; only the readout differs |
| reference_simple | reference_fit | no: worse | .250 | 65 % that it is over 5 % worse; shape about .11 / .155 |
| detail_vitb | detail12 | yes, barely | .247 | 55 %; mostly size; few rooms may cancel it |

How to read reference_simple: shape near .092 / .133 means the decoder matters and F3 goes first.  Shape near .13 / .18 means the
loss matters and F2 goes first.  In between, which I expect, means both.

## 4. The one thing I would do first

Train detail_depth on the new rooms with everything else fixed (F1, arms b and c, about 46 min).
Size is the largest error on real rooms, all eight runs share it, and no design change so far has moved it.
While it runs, register shape and size error as co-measures (F6), so the seven running results are not misread.

Sources [L]: MoGe-2, arXiv 2507.02546, Table 4; MoGe, arXiv 2410.19115, ablation table (both read through a page-summarising
tool, so check the figures before quoting them).  Everything else is measured here or my own reasoning, as labelled.
