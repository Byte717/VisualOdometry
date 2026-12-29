# Where the finished models lose accuracy (2026-12-28, development photos, camera unknown)

Data: `rtx4080/analysis/` (per photo), made by `research_reset/match/remote/diagnose.py`.  Its raw errors equal the
official scores for all eight runs.  One seed each.  ARKit = real rooms, Hypersim = rendered; 300 photos each.

| | ARKit ours (base) | ARKit MoGe-2 copy | Hypersim ours | Hypersim MoGe-2 |
|---|---:|---:|---:|---:|
| raw error | 0.312 | 0.261 | 0.225 | 0.193 |
| after fixing overall size | 0.130 | 0.092 | 0.184 | 0.133 |
| after best scale and shift | 0.106 | 0.076 | 0.151 | 0.107 |
| size-fixed, depth edges | 0.218 | 0.173 | 0.251 | 0.198 |
| size-fixed, flat surfaces | 0.128 | 0.090 | 0.177 | 0.126 |
| focal length, mean abs log error | 0.047 | 0.139 | 0.025 | 0.034 |

1. **On real rooms most of the error is the overall size, for every model.**  Fixing it takes ours from 0.312 to 0.130
   and MoGe-2 from 0.261 to 0.092.  The two models' size errors move together (correlation 0.71), and both pull towards a
   typical distance (size error against true distance: slope -0.33 ours, -0.23 MoGe-2).
2. **The gap to MoGe-2 is mostly shape, and it is broad.**  With size fixed, MoGe-2 is better on 85 % (ARKit) and 89 %
   (Hypersim) of photos.  The raw gap, by contrast, comes mostly from a tenth of the photos (size failures).
3. **The shape gap is as large on flat surfaces as at edges** (Hypersim +0.051 flat, +0.053 edges).  So missing fine
   detail is not the main cause.  *Prediction, before its result:* the pyramid decoder alone will not close the gap.
4. **The camera guess is not the problem:** ours is closer to the true focal length than the copy's.
5. The Depth Pro copies flatten the depth range on Hypersim (predicted spread 0.72 of true, against 0.88).

## Training two jobs at once (measured)

`detail12` alone 0.196 s/step; with a study job beside it 0.462, the study job 0.375.  Each ran at under half speed, so
the total was lower than one at a time.  The study was paused again.  Free memory is not free computing power here.

## First result, and corrections (about 23:00)

- `detail12`: dev AbsRel 0.234 against 0.269 for the 8-block base (better on both sets; seed 0).  The missing encoder
  blocks were a large part of the gap to the MoGe-2 copy (0.227).  The study's designs all build on the 8-block base.
- Item 2 above ("the gap is mostly shape") holds for the average of the two sets, not for ARKit's raw error; the rendered
  set has only 5 scenes.  The "pull towards a typical distance" is expected of any uncertain estimator, not a defect.
- See `reviews/COMPARISON.md`.

## W2: the pyramid decoder (23:19, seed 0)

`detail_pyramid` 0.235 against `detail12` 0.234: scene-paired difference +0.001 (95 % -0.005 to +0.006).  Shape +0.002
(-0.001 to +0.004), and no gain at depth edges (+0.002).  The new decoder does not help on the development photos, at
24.3 M weights against 22.9 M.  As predicted here and by all three reviewers (their expected errors, 0.241-0.258, were
all too high).  Report-only: NYU 0.197 against 0.228.

## W4: MoGe-like losses on the 8-block base (23:44, seed 0)

`detail_patches` 0.258 against `detail_depth` 0.269 (4.0 % better; scene-paired -0.011, 95 % -0.020 to -0.002).  Shape
0.121 / 0.172 against 0.130 / 0.184 (-7 % and -6 %; -0.011, -0.018 to -0.004), edges and flat areas alike.  Better on
both sets, but under both bars (5 % raw, 8 % shape).  NYU 0.295 against 0.274 (report-only).  Predictions: Opus .257 and
sol .257 "no pass" (right); astra .251 "pass" (wrong).

## W3: an affine-invariant shape loss on 12 blocks (00:13, seed 0)

`detail12_affine` 0.2344 against `detail12` 0.2341: raw unchanged (+0.000, 95 % -0.009 to +0.010).  Shape 0.100 / 0.145
against 0.107 / 0.149 (-6 % and -3 %; overall -0.005, -0.010 to +0.000), edges better (-0.007, -0.010 to -0.003).  Under the
8 % shape bar: not adopted.  The reviewers' rules for carrying it forward do not trigger (under 5 % overall).

## The MoGe-2 copy read a second way (00:15): the bar is 0.217, not 0.227

`reference_fit` (same weights as `moge_s`, camera and shift fitted by least squares): 0.217 against 0.227 (-0.010, 95 %
-0.022 to -0.002), from ARKit raw 0.261 -> 0.242; shape unchanged.  Against it `detail12` (0.234) is 8 % behind (+0.017,
95 % -0.004 to +0.038 raw; shape +0.016, +0.010 to +0.021).  Earlier statements that `detail12` was within 3 % of the copy
compared it with the copy's weaker readout.

## W5: MoGe-2's own network with our simple loss (01:20, seed 0) - the main finding

`reference_simple` 0.239 against `reference_fit` 0.217 (same network and readout, MoGe-2's loss): +0.022 (95 % +0.002 to
+0.042) raw; shape 0.111 / 0.157 against 0.092 / 0.132 (+0.022, +0.015 to +0.027).  All three reviewers expected the
simple loss to cost something (.250-.251 predicted).  Under the SAME simple loss, `detail12` (0.234) is at least as good
as MoGe-2's network: raw -0.005 (-0.012 to +0.002), shape -0.006 (-0.009 to -0.003), with 22.9 M weights against 35.1 M.
So MoGe-2's lead over our design comes from its supervision, not its architecture (one seed; our design's numbers).
Next: `detail12_moge`, our design plus MoGe-2's shape terms.

## W6: a ViT-B encoder (02:31, seed 0) - and the diagnosis set is complete

`detail_vitb` 0.209 against `detail12` 0.234 (-0.025, 95 % -0.049 to +0.002; ARKit 0.272 -> 0.222, Hypersim unchanged);
shape 0.089 / 0.124 against 0.107 / 0.149 (-0.022, -0.031 to -0.012).  Passes the screen.  Against the MoGe-2 copy (0.217)
it is level: -0.009 (-0.038 to +0.026), with our simple loss.  87.8 M weights, 2.5 x the copy's 35.1 M: it shows encoder
size is worth full-scale training, not that we have a smaller model.  All three reviewers expected a pass (.231-.247);
it did better than each expected.

| question | answer at seed 0 |
|---|---|
| W1 all 12 encoder blocks | yes: 0.269 -> 0.234 |
| W2 pyramid decoder | no gain |
| W3 affine shape loss | raw unchanged, shape -4 % (under the bar) |
| W4 MoGe-like patch losses (8 blocks) | -4 % raw, -7 % shape (under the bar) |
| W5 our simple loss on MoGe-2's network | 0.217 -> 0.239: its lead is mostly its loss |
| W6 ViT-B encoder | 0.234 -> 0.209, at 4 x the weights |
